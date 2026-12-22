"""Versioned incremental Bayes recovery around the pinned native CV evaluator.

Store's existing per-search flock owns this journal. Two atomic optimizer slots
and a tiny framed fold log replace per-trial directories. Native sklearn fits,
scoring/formatting and skopt ask/tell are retained. No global monkeypatches.
"""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import pickle
import struct
from types import MethodType
import zlib

import joblib

FORMAT = 'omiclass-bayes-progress-v1'
FRAME = struct.Struct('!Q32s')


class Journal:
    def __init__(self, directory, key):
        self.root, self.key = Path(directory), key
        self.generation = 0
        self.state = None

    def load(self):
        from omiclass.train.execution import digest, emit
        present = False
        for name in ('optimizer-progress.json', 'optimizer-previous.json'):
            marker = self.root / name
            if not marker.exists():
                continue
            present = True
            try:
                import json
                meta = json.loads(marker.read_text())
                if meta['format'] != FORMAT or meta['key'] != self.key:
                    raise ValueError('Optimizer checkpoint identity/version differs')
                if meta['file'] not in {'optimizer-0.joblib', 'optimizer-1.joblib'}:
                    raise ValueError('Invalid optimizer checkpoint filename')
                path = self.root / meta['file']
                if digest(path) != meta['sha256']:
                    raise ValueError('Optimizer checkpoint checksum differs')
                self.state = joblib.load(path)
                self.generation = meta['generation']
                if name != 'optimizer-progress.json':
                    emit('optimizer_corruption_rollback', generation=self.generation)
                return self.state
            except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError):
                continue
        if present:
            raise ValueError('No valid optimizer checkpoint generation; preserved for inspection')
        return None

    def save(self, state):
        from omiclass.train.execution import atomic_json, digest
        import random
        import numpy as np
        state['process_rng_observation'] = dict(python=random.getstate(), numpy=np.random.get_state())
        self.root.mkdir(parents=True, exist_ok=True)
        generation = self.generation + 1
        name = 'optimizer-' + str(generation % 2) + '.joblib'
        temporary = self.root / (name + '.tmp')
        try:
            # Compression is local to the new versioned in-progress format.
            joblib.dump(state, temporary, compress=3, protocol=5)
            with temporary.open('rb') as stream:
                os.fsync(stream.fileno())
            checksum = digest(temporary)
            os.replace(temporary, self.root / name)
            from omiclass.utils.storage_events import notice
            notice(self.root/name)
            current = self.root / 'optimizer-progress.json'
            if current.exists():
                import json
                atomic_json(self.root / 'optimizer-previous.json', json.loads(current.read_text()))
            atomic_json(current, dict(format=FORMAT, key=self.key, generation=generation,
                                     file=name, sha256=checksum))
            fd = os.open(self.root, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            self.generation, self.state = generation, state
        finally:
            temporary.unlink(missing_ok=True)

    def folds(self, batch):
        path = self.root / 'optimizer-folds.log'
        result = {}
        if not path.exists():
            return result
        with path.open('r+b') as stream:
            while True:
                offset = stream.tell()
                header = stream.read(FRAME.size)
                if len(header) != FRAME.size:
                    if header:
                        stream.truncate(offset)
                    break  # Uncommitted, interrupted append, not a published fold.
                size, checksum = FRAME.unpack(header)
                if size > 16 * 1024 ** 2:
                    raise ValueError('Invalid optimizer fold frame length')
                data = stream.read(size)
                if len(data) != size:
                    stream.truncate(offset)
                    break
                if hashlib.sha256(data).digest() != checksum:
                    raise ValueError('Optimizer fold checksum differs')
                value = pickle.loads(zlib.decompress(data))
                if value['batch'] == batch:
                    result[value['index']] = value['value']
        return result

    def append(self, batch, index, value):
        data = zlib.compress(pickle.dumps(dict(batch=batch, index=index, value=value), protocol=5), 3)
        with (self.root / 'optimizer-folds.log').open('ab') as stream:
            stream.write(FRAME.pack(len(data), hashlib.sha256(data).digest()))
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

    def reset_folds(self):
        # Call only after publishing an ask state whose previous generation is
        # already a complete tell state (or before the first evaluation).
        with (self.root / 'optimizer-folds.log').open('wb') as stream:
            stream.flush()
            os.fsync(stream.fileno())


def cleanup(directory):
    """Completed Store payload remains the sole durable completed-search format."""
    for name in ('optimizer-progress.json', 'optimizer-previous.json', 'optimizer-0.joblib',
                 'optimizer-1.joblib', 'optimizer-folds.log', 'optimizer-0.joblib.tmp', 'optimizer-1.joblib.tmp'):
        (Path(directory) / name).unlink(missing_ok=True)


def _evaluate(search, evaluate, state, journal):
    """Restore the native BaseSearchCV accumulator, then stream native fold fits.

    The explicit adapter is gated to sklearn 1.5; unsupported versions retain
    completed-only caching. No assumptions about a different private API leak.
    """
    from sklearn.base import clone
    from sklearn.model_selection._search import _warn_or_raise_about_fit_failures
    from sklearn.utils.parallel import Parallel, delayed
    from omiclass_runtime.signals import boundary
    from omiclass.train.execution import emit
    from omiclass.train.measurements import record
    cells = dict(zip(evaluate.__code__.co_freevars, evaluate.__closure__))
    needed = {'all_candidate_params', 'all_out', 'all_more_results', 'base_estimator',
              'fit_and_score_kwargs', 'n_splits', 'X', 'y', 'results', 'parallel'}
    if not needed <= cells.keys():
        raise RuntimeError('Unsupported native CV accumulator; optimizer journal preserved')
    get = lambda key: cells[key].cell_contents
    get('all_candidate_params').extend(state['parameters'])
    get('all_out').extend(state['folds'])
    if state['parameters']:
        cells['results'].cell_contents = search._format_results(state['parameters'], get('n_splits'),
                                                                state['folds'], get('all_more_results'))

    def candidates(parameters, **kwargs):
        if kwargs:
            raise ValueError('Incremental Bayes adapter does not accept alternate CV/results')
        pending = state['pending']
        splits = state['splits']
        outputs = journal.folds(pending['id'])
        count = len(parameters) * len(splits)
        if any(not isinstance(i, int) or i < 0 or i >= count for i in outputs):
            raise ValueError('Optimizer fold index is outside its CV boundary')
        calls = []
        for candidate, params in enumerate(parameters):
            for fold, (train, test) in enumerate(splits):
                index = candidate * len(splits) + fold
                if index in outputs:
                    record('optimizer_fold_evaluations_reused')
                    emit('optimizer_fold_reused', candidate=candidate, fold=fold)
                    continue
                calls.append(delayed(_scored)(index, clone(get('base_estimator')), get('X'), get('y'),
                    train=train, test=test, parameters=params,
                    split_progress=(fold, len(splits)), candidate_progress=(candidate, len(parameters)),
                    **get('fit_and_score_kwargs')))
        with Parallel(n_jobs=get('parallel').n_jobs, pre_dispatch=search.pre_dispatch,
                      return_as='generator_unordered') as parallel:
            for index, value in parallel(calls):
                journal.append(pending['id'], index, value)
                outputs[index] = value
                record('optimizer_fold_evaluations_completed')
                emit('optimizer_fold_committed', index=index)
                boundary()
        ordered = [outputs[i] for i in range(count)]
        _warn_or_raise_about_fit_failures(ordered, search.error_score)
        get('all_candidate_params').extend(parameters)
        get('all_out').extend(ordered)
        state['parameters'].extend(parameters)
        state['folds'].extend(ordered)
        results = search._format_results(get('all_candidate_params'), get('n_splits'), get('all_out'),
                                         get('all_more_results'))
        cells['results'].cell_contents = results
        return results
    return candidates


def _scored(index, *args, **kwargs):
    from sklearn.model_selection._search import _fit_and_score
    return index, _fit_and_score(*args, **kwargs)


@contextmanager
def resumable(search, directory, key, splits):
    import sklearn
    import skopt
    estimators = [search.estimator, *search.estimator.get_params(deep=True).values()]
    known = all(type(value).__module__.startswith(('omiclass.', 'sklearn.', 'imblearn.', 'lightgbm.', 'xgboost.'))
                for value in estimators if hasattr(value, 'get_params') and not isinstance(value, type))
    pure_parameters = not any(callable(v) and not hasattr(v, 'get_params') for v in estimators)
    if (directory is None or not known or not pure_parameters or search.refit is not False
            or search.scoring is not None and not isinstance(search.scoring, str)
            or os.environ.get('OMICLASS_OPTIMIZER_CHECKPOINTS', '1') == '0'):
        yield
        return
    if not sklearn.__version__.startswith('1.5.') or skopt.__version__ != '0.10.2':
        if (Path(directory) / 'optimizer-progress.json').exists():
            raise ValueError('Optimizer recovery requires the checkpointed sklearn/skopt versions')
        yield
        return
    journal = Journal(directory, key)
    state = journal.load()
    original = search._run_search
    from skopt.utils import point_asdict, eval_callbacks
    from sklearn.utils import check_random_state
    from omiclass.train.execution import emit
    import numpy as np

    def run(self, evaluate):
        nonlocal state
        spaces = self.search_spaces if isinstance(self.search_spaces, list) else [self.search_spaces]
        if state is None:
            rng = check_random_state(self.random_state)
            self.optimizer_kwargs_['random_state'] = rng
            optimizers = [self._make_optimizer(space[0] if isinstance(space, tuple) else space) for space in spaces]
            state = dict(version=1, optimizers=optimizers, space=0, remaining=None,
                         parameters=[], folds=[], pending=None, results=[], splits=splits)
        else:
            if state.get('version')!=1:raise ValueError('Unsupported optimizer state version')
            emit('optimizer_resumed', completed_trials=len(state['parameters']),
                 completed_fold_evaluations=len(state['folds']))
        self.optimizers_ = state['optimizers']
        self._optim_results = state['results']
        evaluate = _evaluate(self, evaluate, state, journal)
        while state['space'] < len(spaces):
            space = spaces[state['space']]
            space, iterations = space if isinstance(space, tuple) else (space, self.n_iter)
            optimizer = self.optimizers_[state['space']]
            if state['remaining'] is None:
                state['remaining'] = iterations
            result = optimizer.get_result() if optimizer.yi else None
            while state['remaining'] > 0:
                if state['pending'] is None:
                    points = optimizer.ask(n_points=min(state['remaining'], self.n_points))
                    points = [[np.array(value).item() for value in point] for point in points]
                    state['pending'] = dict(points=points, id=str(len(state['parameters'])) + ':' + str(state['space']))
                    journal.save(state)
                    journal.reset_folds()
                points = state['pending']['points']
                params = [point_asdict(space, point) for point in points]
                results = evaluate(params)
                result = optimizer.tell(points, [-v for v in results['mean_test_score'][-len(points):]])
                state['remaining'] -= self.n_points
                state['pending'] = None
                journal.save(state)
                self._omiclass_trial_batch = len(points)
                if eval_callbacks(self._callbacks, result):
                    break
            state['results'].append(result)
            state['space'] += 1
            state['remaining'] = None
            journal.save(state)

    search._run_search = MethodType(run, search)
    try:
        yield
    finally:
        search._run_search = original
        search.__dict__.pop('_omiclass_trial_batch', None)
