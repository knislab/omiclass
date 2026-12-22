"""Execution-only caching, checkpoints and telemetry; no fitting decisions.

Caches are bounded in memory and optionally persistent. Every fitting key includes the ordered
population, its permitted labels, estimator/configuration, seed and source identity.
Operational paths and CPU allocations never participate in model selection.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import hashlib
import json
import os
import pickle
from pathlib import Path
import time
import traceback
import threading
from uuid import uuid4

import joblib
from omiclass.train.measurements import measured, record

_context = ContextVar('omiclass_progress', default={})
_inside_parallel = ContextVar('omiclass_inside_parallel', default=None)
_identity = None
_identity_context = None
_last_event = {}
_resource_hashes = {}


def current_context():
    return dict(_context.get())


def inside_parallel():
    return _inside_parallel.get() is not None


def source_identity():
    global _identity, _identity_context
    compatibility = os.environ.get('OMICLASS_EXECUTION_COMPATIBILITY')
    if _identity is None or compatibility != _identity_context:
        root = Path(__file__).resolve().parents[1]
        digest = hashlib.sha256()
        paths = sorted([*root.rglob('*.py'), *root.rglob('*.R')])
        if compatibility:
            manifest = json.loads(Path(compatibility).read_text())
            observed = {str(p.relative_to(root.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
            repaired = {k: v for k, v in manifest['repaired_implementation'].items() if k.startswith('omiclass/')}
            if observed != repaired:
                raise ValueError('Execution compatibility source verification failed; old caches were preserved')
            for relative in sorted(k for k in manifest['original_implementation'] if k.startswith('omiclass/')):
                original = manifest['original_source_overrides'].get(relative)
                content = original.encode() if original is not None else (root.parent / relative).read_bytes()
                if hashlib.sha256(content).hexdigest() != manifest['original_implementation'][relative]:
                    raise ValueError('Execution compatibility baseline verification failed: ' + relative)
                digest.update(str(Path(relative).relative_to('omiclass')).encode())
                digest.update(content)
        else:
            for path in paths:
                digest.update(str(path.relative_to(root)).encode())
                digest.update(path.read_bytes())
        import importlib.metadata
        for name in ('numpy', 'pandas', 'scikit-learn', 'scikit-optimize',
                     'imbalanced-learn', 'scipy', 'xgboost', 'lightgbm', 'rpy2', 'torch', 'jax', 'jaxlib'):
            try:
                digest.update((name + importlib.metadata.version(name)).encode())
            except importlib.metadata.PackageNotFoundError:
                pass
        libraries = [Path(p) for variable in ('R_LIBS', 'R_LIBS_USER', 'R_LIBS_SITE')
                     for p in os.environ.get(variable, '').split(os.pathsep) if p]
        if os.environ.get('R_HOME'):
            libraries.append(Path(os.environ['R_HOME']) / 'library')
        for library in sorted(set(libraries)):
            for package in ('limma', 'edgeR', 'sva', 'preprocessCore'):
                description = library / package / 'DESCRIPTION'
                if description.is_file():
                    digest.update(description.read_bytes())
        _identity = digest.hexdigest()
        _identity_context = compatibility
    return _identity


def scientific(value, fit_ids=None):
    """Canonical estimator parameters, excluding only execution resources/paths."""
    if hasattr(value, 'model_dump'):
        return scientific(value.model_dump(mode='json'), fit_ids)
    if hasattr(value, 'get_params') and not isinstance(value, type):
        params = value.get_params(deep=False).copy()
        # These constructor inputs may contain rows outside the current fit.
        if type(value).__name__ == 'TrainingPreprocessor':
            raw, meta = params.get('raw_expression'), params.get('metadata')
            from omiclass.train.data_identity import identity
            params['raw_expression'] = identity(raw, columns=fit_ids) if params.get('de') and raw is not None and fit_ids is not None else None
            params['metadata'] = meta.loc[fit_ids] if (params.get('de') or params.get('reference')) and meta is not None and fit_ids is not None else None
            config = params['cfg'].model_dump(mode='json')
            params['cfg'] = {k: config[k] for k in ('project', 'de', 'de_gene_selection',
                'surface_markers', 'batch_correction', 'normalization', 'cptac_ms_preprocessing') if k in config}
            params['cfg']['runtime'] = {k: config['runtime'][k] for k in ('log_transform', 'min_features', 'random_state')}
        return (type(value).__module__, type(value).__qualname__, scientific(params, fit_ids))
    if isinstance(value, dict):
        if isinstance(value.get('project'), dict) and 'runtime' in value:
            value = dict(value)
            value['project'] = {k: v for k, v in value['project'].items()
                                if k not in {'name', 'out_dir', 'split_data_dir'}}
            if isinstance(value.get('batch_correction'), dict):
                value['batch_correction'] = {k: v for k, v in value['batch_correction'].items()
                                             if k != 'training_samples_path'}
        resources = {'annotation_path', 'gene_lengths_path', 'control_genes_path', 'rscript_path',
                     'gene_mapping_path', 'vocabulary_path', 'checkpoint_path', 'graph_path',
                     'graph_weights_path', 'gene_embedding_path', 'interested_gene_path'}
        def item(k, v):
            if k in resources and v and Path(v).is_file():
                path = Path(v).resolve()
                stat = path.stat()
                signature = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
                if signature not in _resource_hashes:
                    _resource_hashes[signature] = digest(path)
                return dict(path=str(path), sha256=_resource_hashes[signature])
            return scientific(v, fit_ids)
        return {k: item(k, v) for k, v in value.items()
                if k not in {'n_jobs', 'nthread', 'num_threads', 'work_dir', 'out_dir',
                             'split_data_dir', 'verbose', 'verbosity', 'progress_context'}}
    if isinstance(value, (tuple, list)):
        return [scientific(v, fit_ids) for v in value]
    return value


def key_for(*values):
    from omiclass.train.data_identity import identities
    with measured('key_hash'):
        return joblib.hash((source_identity(), identities(values)), hash_name='sha1')


def emit(event, **fields):
    global _last_event
    path = os.environ.get('OMICLASS_PROGRESS_FILE')
    if not path:
        return
    record = dict(time=time.time(), monotonic=time.monotonic(), pid=os.getpid())
    record.update(_context.get())
    record.update(event=event, **fields)
    if event != 'heartbeat':
        _last_event = record
    payload = (json.dumps(record, default=str, sort_keys=True) + '\n').encode()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, payload)
    finally:
        os.close(fd)


@contextmanager
def heartbeat(interval=15):
    stop = threading.Event()
    def report():
        while not stop.wait(interval):
            times = os.times()
            fields = {k: v for k, v in _last_event.items() if k not in
                      {'time', 'monotonic', 'pid', 'event', 'elapsed', 'traceback'}}
            emit('heartbeat', **fields, cpu_seconds=times.user + times.system)
    thread = threading.Thread(target=report, name='omiclass-heartbeat', daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


@contextmanager
def scope(**fields):
    token = _context.set(dict(_context.get(), **fields))
    started = time.perf_counter()
    emit('stage_start')
    succeeded = False
    try:
        yield
        succeeded = True
    except Exception:
        emit('exception', traceback=traceback.format_exc(), elapsed=time.perf_counter() - started)
        raise
    finally:
        emit('stage_end', elapsed=time.perf_counter() - started, succeeded=succeeded)
        _context.reset(token)


def jobs(requested):
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    if os.environ.get('SLURM_CPUS_PER_TASK'):
        available = min(available, max(1, int(os.environ['SLURM_CPUS_PER_TASK'])))
    limit = available if int(requested) == -1 else max(1, int(requested))
    allocation = os.environ.get('OMICLASS_ALLOCATION_FILE')
    if allocation:
        try:
            limit = min(limit, max(1, int(json.loads(Path(allocation).read_text())['jobs'])))
        except (OSError, ValueError, KeyError):
            # Never oversubscribe if the coordinator disappears or is mid-update.
            limit = 1
    local = _inside_parallel.get()
    return min(available, limit, local if local is not None else available)


@contextmanager
def serial_region():
    with worker_region(1):
        yield


@contextmanager
def worker_region(allocation):
    token = _inside_parallel.set(max(1, int(allocation)))
    try:
        yield
    finally:
        _inside_parallel.reset(token)


def serial_estimator(estimator):
    """CV owns its allocation; its estimator clones cannot spawn nested pools."""
    return allocate_estimator(estimator, 1)


def allocate_estimator(estimator, allocation):
    """Divide a CV allocation between folds and existing estimator n_jobs knobs."""
    params = estimator.get_params(deep=True)
    settings = {k: int(allocation) for k in params if k.split('__')[-1] in {'n_jobs', 'nthread', 'num_threads'}}
    return estimator.set_params(**settings) if settings else estimator


def cap_cached_resources(value):
    """A model cached with a larger allocation must obey its current worker.

    Visit fitted children too: setting a wrapper's constructor parameters does
    not update its already fitted calibration/classifier children.
    """
    ceiling, seen = jobs(-1), set()
    def visit(item):
        if id(item) in seen:
            return
        seen.add(id(item))
        if isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            if hasattr(item, 'get_params') and not isinstance(item, type):
                params = item.get_params(deep=False)
                settings = {k: ceiling for k, v in params.items()
                            if k in {'n_jobs', 'nthread', 'num_threads'} and
                            isinstance(v, int) and (v == -1 or v > ceiling)}
                if settings:
                    item.set_params(**settings)
            for attribute in ('estimator', 'estimator_', 'estimators', 'estimators_',
                              'steps', 'calibrated_classifiers_', 'final_estimator_'):
                child = getattr(item, attribute, None)
                if child is not None:
                    visit(child)
    visit(value)
    return value


class Store:
    def __init__(self, namespace, checkpoint=False):
        variable = 'OMICLASS_CHECKPOINT_ROOT' if checkpoint else 'OMICLASS_CACHE_ROOT'
        root = os.environ.get(variable)
        self.namespace = namespace
        self.root = Path(root) / namespace if root else None

    @property
    def enabled(self):
        from omiclass.utils.memory_cache import memory_cache
        return self.root is not None or memory_cache.limit > 0

    def compute(self, payload, calculate, *, legacy=None):
        if not self.enabled:
            return calculate()
        try:
            key = key_for(payload)
        except (pickle.PicklingError, TypeError):
            if self.root is not None:
                raise  # Preserve explicit persistent-cache error behavior.
            emit('cache_bypass', cache=self.namespace, reason='unhashable_input')
            return calculate()
        if (self.root is not None and os.environ.get('OMICLASS_RECOVERY_MANIFEST')
                and not (self.root/key/'complete.json').is_file()):
            from omiclass_runtime.recovery import lookup
            recovered=lookup(self.namespace,legacy if legacy is not None else (payload,),key,self.root)
            if recovered is not None:return recovered
        return self.obtain(key, calculate)

    def obtain(self, key, calculate):
        # Resolve process-local state here. Read-through adapters serialize this
        # method by value; capturing the singleton would also capture its RLock.
        from omiclass.utils.memory_cache import memory_cache, file_generation
        from omiclass_runtime.signals import boundary
        boundary()
        memory_key = ('execution', str(self.root.resolve()) if self.root else None, self.namespace, key)
        directory = self.root / key if self.root else None
        manifest = directory / 'complete.json' if directory else None
        payload = directory / 'value.joblib' if directory else None
        generation = (file_generation(manifest), file_generation(payload)) if directory else None
        # Aliases retain their explicit checksum verification on every use.
        allow_memory = not os.environ.get('OMICLASS_VERIFIED_CACHE_ALIASES')
        if allow_memory:
            with measured('memory_lookup'):
                found, value = memory_cache.get(memory_key, generation)
            if found:
                record('cache_hit:' + self.namespace + ':memory')
                emit('cache_hit', cache=self.namespace, tier='memory', key=key)
                return cap_cached_resources(value)
        if self.root is None:
            emit('cache_miss', cache=self.namespace, tier='memory', key=key)
            record('cache_miss:' + self.namespace)
            with measured('calculate:' + self.namespace):
                value = calculate()
            memory_cache.put(memory_key, value)
            boundary()
            return value
        # Optional exact, checksum-pinned aliases. No source guard is weakened
        # and legacy directories/locks are never opened for writing.
        alias = verified_alias(self.root.name, key)
        if alias is not None and not (self.root/key/'complete.json').exists():
            emit('verified_legacy_cache_hit',cache=self.root.name,key=key)
            return cap_cached_resources(joblib.load(alias))
        directory = self.root / key
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'lock').open('a+b') as lock:
            with measured('cache_lock_wait'):
                fcntl.flock(lock, fcntl.LOCK_EX)
            manifest, payload = directory / 'complete.json', directory / 'value.joblib'
            if manifest.is_file():
                metadata = json.loads(manifest.read_text())
                before = (file_generation(manifest), file_generation(payload))
                if not payload.is_file() or digest(payload) != metadata['sha256']:
                    raise ValueError('Execution cache checksum mismatch: ' + str(directory))
                with measured('payload_load'):
                    value = joblib.load(payload)
                if before != (file_generation(manifest), file_generation(payload)):
                    raise ValueError('Execution cache changed while reading: ' + str(directory))
                if allow_memory:
                    memory_cache.put(memory_key, value, before)
                record('cache_hit:' + self.namespace + ':disk')
                emit('cache_hit', cache=self.namespace, tier='disk', key=key)
                return cap_cached_resources(value)
            emit('cache_miss', cache=self.namespace, tier='disk', key=key)
            record('cache_miss:' + self.namespace)
            with measured('calculate:' + self.namespace):
                value = calculate()  # A failure never publishes a completed entry.
            temporary = directory / ('value.' + uuid4().hex + '.tmp')
            try:
                from omiclass.utils.artifacts import durable_dump
                with measured('payload_write'):
                    durable_dump(value, temporary)
                checksum = digest(temporary)
                os.replace(temporary, payload)
                from omiclass.utils.storage_events import notice
                notice(payload)
                atomic_json(manifest, dict(sha256=checksum, source=source_identity()))
                if self.namespace == 'searches':
                    from omiclass.train.search_journal import cleanup
                    cleanup(directory)
            finally:
                if temporary.exists():
                    temporary.unlink()
            if allow_memory:
                memory_cache.put(memory_key, value, (file_generation(manifest), file_generation(payload)))
            boundary()
            return value


def verified_alias(namespace, key):
    path=os.environ.get('OMICLASS_VERIFIED_CACHE_ALIASES')
    if not path:
        return None
    expected=os.environ.get('OMICLASS_VERIFIED_CACHE_ALIASES_SHA256')
    if not expected or digest(path)!=expected:
        raise ValueError('Verified cache alias manifest checksum differs or is missing')
    manifest=json.loads(Path(path).read_text())
    if manifest.get('format_version')!=1 or manifest['new_source_identity']!=source_identity():
        raise ValueError('Verified cache aliases do not match this implementation/library identity')
    matches=[e for e in manifest['entries'] if e['namespace']==namespace and e['new_key']==key]
    if len(matches)>1:
        raise ValueError('Ambiguous verified cache aliases')
    if not matches:
        return None
    entry=matches[0]
    if not entry.get('scientific_payload_verified'):
        raise ValueError('Legacy alias lacks complete scientific-payload verification')
    payload=Path(entry['path']);metadata=json.loads((payload.parent/'complete.json').read_text())
    if (metadata['source']!=entry['old_source_identity'] or metadata['sha256']!=entry['sha256']
            or digest(payload)!=entry['sha256']):
        raise ValueError('Verified legacy payload changed')
    return payload


def digest(path):
    h = hashlib.sha256()
    with measured('file_checksum'):
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    from omiclass.utils.storage_events import notice
    notice(path)


def fit_transform_state(estimator, X, y, namespace, calculate):
    """Reuse an identical transformer fit, retaining only learned attributes."""
    store = Store(namespace)
    if not store.enabled:
        return calculate(X, y)
    # Do not suppress state transitions of a global or mutable RNG.
    from numbers import Integral
    if any(not isinstance(v, Integral) for k, v in estimator.get_params(deep=True).items()
           if k.split('__')[-1] in {'random_state', 'random_seed'}):
        return calculate(X, y)
    def fit():
        calculate(X, y)
        return {k: v for k, v in vars(estimator).items() if k.endswith('_')}
    with scope(stage='representation_preprocessing', transformer=type(estimator).__name__, samples=len(X)):
        state = store.compute((scientific(estimator), X, y), fit)
    estimator.__dict__.update(state)
    return estimator


def fit_search(search, X, y, **kwargs):
    return _fit_search(search, X, y, kwargs)


def fit_preliminary_search(search, X, y, **kwargs):
    """Reuse only the proven ranking-search equivalence, never a main search."""
    from omiclass.train.search_identity import preliminary_identity
    canonical = preliminary_identity(search)
    return _fit_search(search, X, y, kwargs, canonical=canonical, kind='preliminary')


from omiclass.utils.resource_phase import phased


@phased
def _fit_search(search, X, y, kwargs, canonical=None, kind='main'):
    """Resume completed searches without changing adaptive proposal ordering."""
    from omiclass.train.data_identity import snapshot
    from omiclass.train.scoped import PartitionClassifier
    from omiclass.train.preprocessing import TrainingPreprocessor
    record('search_requests:' + kind)
    # Only this internal estimator guarantees a private mutable preprocessing
    # copy before fitting. Arbitrary public estimators keep ordinary input data.
    if (Store('searches', checkpoint=True).enabled and type(search.estimator) is PartitionClassifier
            and type(search.estimator.preprocessor) is TrainingPreprocessor
            and isinstance(search.scoring, str)):
        X = snapshot(X)
    splits = search.cv if isinstance(search.cv, list) else list(search.cv.split(X, y))
    from omiclass.utils.resource_phase import owner
    capacity = jobs(int(os.environ['OMICLASS_POOL_MAX_CPUS']) if owner() and not inside_parallel()
                    else search.n_jobs or 1)
    budget = min(capacity, len(splits))
    search.n_jobs = budget
    if budget > 1 or inside_parallel():
        search.estimator = allocate_estimator(search.estimator, max(1, capacity // budget))
    def calculate():
        record('search_started')
        emit('search_started', kind=kind,
             iterations=search.n_iter, folds=len(splits))
        iteration = [0]
        total_iterations = [0]
        optimizer_rng = [None]
        progress_path = None
        if os.environ.get('OMICLASS_PROGRESS_FILE') and 'progress_context' in search.estimator.get_params(deep=False):
            root = Path(os.environ.get('OMICLASS_SCRATCH_ROOT', str(Path(os.environ['OMICLASS_PROGRESS_FILE']).parent)))
            progress_path = root / ('search-progress-' + uuid4().hex + '.json')
            atomic_json(progress_path, dict(iteration=1, total=search.n_iter))
            search.estimator.set_params(progress_context=dict(context=current_context(), path=str(progress_path),
                folds=[X.index[tr].tolist() for tr, _ in splits]))
        def callback(result):
            completed = len(result.x_iters) - iteration[0]
            rng = getattr(result, 'random_state', None)
            if optimizer_rng[0] is not rng or completed <= 0:
                completed = len(result.x_iters)
            completed = getattr(search, '_omiclass_trial_batch', completed)
            optimizer_rng[0] = rng
            total_iterations[0] += completed
            record('bayesian_trials_completed', count=completed)
            record('bayesian_fold_evaluations_completed', count=completed * len(splits))
            iteration[0] = len(result.x_iters)
            emit('bayesian_iteration', iteration=iteration[0], completed_trials=completed,total=getattr(search, 'n_iter', None),
                 objective=result.func_vals[-1], parameters=result.x_iters[-1])
            if progress_path is not None:
                atomic_json(progress_path, dict(iteration=min(iteration[0] + 1, search.n_iter), total=search.n_iter))
        from joblib import parallel_config
        from omiclass.train.search_journal import resumable
        progress_root = Store('searches', checkpoint=True).root if reusable else None
        progress_key = key_for(payload) if progress_root is not None else None
        with resumable(search, progress_root / progress_key if progress_root is not None else None,
                       progress_key, splits), parallel_config(backend='loky', inner_max_num_threads=1):
            search.fit(X, y, callback=callback, **kwargs)
        # cv_results_ retains the ordered proposals, parameters, fold scores,
        # timings and ranks. The completed optimizer's GP models have no reader
        # in resume/model fitting. Legacy states with optimizer_results_ still load.
        state = {k: getattr(search, k) for k in ('best_params_', 'best_score_', 'best_index_',
                                               'cv_results_') if hasattr(search, k)}
        state['search_provenance_'] = dict(random_state=search.random_state,
            search_spaces=search.search_spaces, scoring=search.scoring, n_iter=search.n_iter,
            splits=splits, training_ids=X.index.tolist(), source=source_identity())
        record('search_completed')
        emit('search_completed', kind=kind,
             trials=total_iterations[0], fold_evaluations=len(splits) * len(state['cv_results_']['params']))
        return state
    estimator_identity = scientific(canonical if canonical is not None else search.estimator, X.index)
    if canonical is not None:
        estimator_identity = ('preliminary-overwritten-leaves-v1', estimator_identity)
    payload = (estimator_identity, X, y, search.search_spaces,
               search.n_iter, search.scoring, splits, kwargs, search.random_state,
               {k: v for k, v in search.get_params(deep=False).items()
                if k not in {'estimator', 'cv', 'n_jobs', 'search_spaces', 'scoring', 'random_state'}})
    from numbers import Integral
    from omiclass.train.cv_engine import _seeded_ranking
    reusable = (isinstance(search.random_state, Integral) and _seeded_ranking(search.estimator)
                and search.refit is False and (search.scoring is None or isinstance(search.scoring, str))
                and not (type(search.estimator) is PartitionClassifier
                         and search.estimator.preprocessor is not None
                         and type(search.estimator.preprocessor) is not TrainingPreprocessor))
    with scope(stage='bayesian_search', iterations=search.n_iter, inner_folds=len(splits)):
        def historical():
            from omiclass_runtime.recovery import scientific as old_scientific
            return ((old_scientific(search.estimator,X.index),*payload[1:]),)
        state = Store('searches', checkpoint=True).compute(payload, calculate,legacy=historical) if reusable else calculate()
    for name, value in state.items():
        setattr(search, '_optim_results' if name == 'optimizer_results_' else name, value)
    return search


@phased
def fit_grid(search, X, y, **kwargs):
    """Use sklearn's existing grid parallelism under the same task allocation."""
    from sklearn.model_selection import check_cv
    cv = check_cv(search.cv, y, classifier=True)
    count = cv.get_n_splits(X, y)
    capacity = jobs(search.n_jobs or 1)
    budget = min(capacity, count)
    search.n_jobs = budget
    if budget > 1 or inside_parallel():
        search.estimator = allocate_estimator(search.estimator, max(1, capacity // budget))
    from joblib import parallel_config
    record('grid_search_started')
    emit('search_started', kind='grid', folds=count)
    with measured('grid_search'), parallel_config(backend='loky', inner_max_num_threads=1):
        result = search.fit(X, y, **kwargs)
    evaluations = count * len(search.cv_results_['params']) if hasattr(search, 'cv_results_') else None
    if evaluations is not None:
        record('grid_fold_evaluations_completed', count=evaluations)
    record('grid_search_completed')
    emit('search_completed', kind='grid', fold_evaluations=evaluations,
         refit=bool(getattr(search, 'refit', False)))
    return result
