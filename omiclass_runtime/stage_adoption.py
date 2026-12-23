"""Verified, read-only adoption of stages from another execution lineage.

Historical records are never rewritten or presented as current producer output.
A checksum-bound certificate links a new graph to the original graph, scientific
catalogue, inputs, receipts and transitive files. Invalid adoption is an error,
never permission to retrain a previously completed stage.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import csv
import importlib.metadata
import os
from pathlib import Path

from .io import atomic, identity, read, sha256

FORMAT = 'omiclass-stage-adoption-v1'
_sessions = {}
_stage = ContextVar('omiclass_adopted_stage',default=None)


def generation(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


class Verifier:
    """Resolve relocation explicitly, then hash each actual file version once."""
    def __init__(self, roots, bindings=None):
        self.roots = {str(Path(k)): str(Path(v).absolute()) for k, v in roots.items()}
        self.bindings = bindings or {}
        self.files = {}
        self.used = set()
        self.versions = {}
        self.hashed_bytes = 0
        self.input_targets = {}

    def mapped(self, value):
        """Apply explicit naming relocation without following filesystem links."""
        path = Path(value)
        bound = self.bindings.get(str(path))
        if bound:
            return Path(bound['path']).absolute()
        # A relocated source has precedence over a coincidentally existing old
        # filename on the validation host. Never fall back after a mapping fails.
        for old in sorted(self.roots, key=len, reverse=True):
            if path.is_relative_to(old):
                path = Path(self.roots[old]) / path.relative_to(old)
                break
        return path

    def resolve(self, value):
        path = self.mapped(value)
        seen = set()
        for _ in range(20):
            if not path.is_symlink():
                return path
            if str(path) in seen:
                raise ValueError('Recovery symlink cycle: ' + str(path))
            seen.add(str(path))
            target = Path(os.readlink(path))
            path = self.mapped(target if target.is_absolute() else path.parent / target)
        raise ValueError('Recovery symlink chain is too deep')

    def pin(self, value, expected=None, *, _target=False):
        path = self.resolve(value)
        before = generation(path)
        key = str(path)
        self.used.add(key)
        row = self.files.get(key)
        if row is None or row['generation'] != before:
            row = dict(path=key, sha256=sha256(path), generation=before)
            self.hashed_bytes += before[2]
            if generation(path) != before:
                raise ValueError('Recovery file changed while verifying: ' + key)
            self.files[key] = row
        binding = self.bindings.get(str(value))
        if binding and row['sha256'] != binding['sha256']:
            raise ValueError('Recovery binding checksum differs: ' + str(value))
        if expected is not None and row['sha256'] != expected:
            raise ValueError('Recovery checksum differs: ' + key)
        if self.mapped(value) != path:
            aliases=row.setdefault('aliases',[])
            if str(value) not in aliases:aliases.append(str(value))
        # A relocated input name is equivalent only after checking the actual
        # target file too. A binding to a preserved file alone is insufficient.
        for original, target in (() if _target else self.input_targets.items()):
            if Path(value).is_relative_to(original):
                destination = Path(target) / Path(value).relative_to(original)
                if destination != Path(value):
                    self.pin(destination, row['sha256'], _target=True)
                break
        return key

    def json(self, value, expected=None):
        return read(self.pin(value, expected))

    def handles(self, value):
        if isinstance(value, dict):
            if isinstance(value.get('path'), str) and isinstance(value.get('sha256'), str):
                self.pin(value['path'], value['sha256'])
            for child in value.values():
                self.handles(child)
        elif isinstance(value, list):
            for child in value:
                self.handles(child)


def _safe_child(parent, name):
    name = Path(name)
    if name.is_absolute() or '..' in name.parts:
        raise ValueError('Recovery artifact escapes its producer: ' + str(name))
    return Path(parent) / name


def _locator(node):
    # Extraction keys contain operational filenames. The representative job
    # identifies their scientific configuration independently of those roots.
    key = (node.get('job', {}).get('id') if node['stage'] in {'normalize', 'extract'}
           else 'ordinary-api' if node['stage']=='core' else node.get('key', ''))
    return node['stage'], node['task'], node['seed'], key


def _canonical(value, target, source):
    """Remove only documented execution settings and output-root differences.

    Input-root aliases describe names, not equivalence: every input is checked
    against its original digest independently before any adoption is published.
    """
    if isinstance(value, dict):
        return {_canonical(k,target,source): _canonical(v, target, source) for k, v in value.items()
                if k not in {'n_jobs', 'nthread', 'num_threads', 'python_executable',
                             'rscript_path', 'r_library_path', 'progress_context'}}
    if isinstance(value, (list, tuple)):
        return [_canonical(v, target, source) for v in value]
    if isinstance(value, str) and value.startswith('/'):
        path = Path(value)
        for key, root in sorted(target['roots'].items(), key=lambda r: len(r[1]), reverse=True):
            if path.is_relative_to(root):
                relative = path.relative_to(root)
                if key in {'results', 'intermediates', 'artifacts', 'cache', 'checkpoints', 'logs', 'scratch'}:
                    relative = Path(*(source['run_tag'] if p == target['run_tag'] else p for p in relative.parts))
                return str(Path(source['roots'][key]) / relative)
    return value


def _binding(config):
    return {k: config.get(k) for k in ('roots', 'source_root', 'run_tag', 'producer_ids',
                                      'runtime','commands','bert_python','rscript','r_library')}


def _contract(node):
    return {k: v for k, v in node.items() if k not in {'seed_root', 'consume_only'}}


def _job(plan, node):
    from .graph import job_identity
    job = next(j for j in plan['jobs'] if j['id'] == node['job']['id'])
    if job_identity(job) != node['job']['signature']:
        raise ValueError('Scientific job signature differs: ' + node['id'])
    return job


def _preserved_states(project, verifier):
    """A successful transfer inventory distinguishes missing from never started.

    Only the small stage-state subset is retained in memory. Actual scientific
    payloads still receive their own full checksum/dependency verification.
    """
    inventories=list((Path(project).parent/'preservation').glob('*/source_sha256_inventory.json'))
    if len(inventories)!=1:return {}
    path=inventories[0]
    verification=path.with_name('destination_verification.json')
    if not verification.exists() or read(verification).get('ok') is not True:return {}
    snapshot=verifier.json(path)
    return {str(Path(project)/r['relative']):r['sha256'] for r in snapshot['rows']
            if r.get('type')=='file' and '/.execution/' in r['relative'] and r['relative'].endswith('/state.json')}


def _dependencies(verifier, attempt, artifacts):
    for relative in artifacts:
        name = Path(relative).name
        if name in {'artifact_dependencies.json', 'final_artifact_dependencies.json', 'shared_cache.json'} or name.endswith('.shared_artifacts.json'):
            doc = verifier.json(_safe_child(attempt, relative))
            verifier.handles(doc)
            canonical = doc.get('canonical_manifest')
            if canonical:
                manifest = verifier.json(canonical['path'], canonical['sha256'])
                verifier.pin(manifest['payload'], manifest['payload_sha256'])
                for key, digest in manifest.get('files', {}).items():
                    dependency = _safe_child(Path(manifest['payload']).parent / 'extraction', key)
                    verifier.pin(dependency, digest)
                    if dependency.name.endswith('.shared_artifacts.json'):
                        verifier.handles(verifier.json(dependency, digest))


def _producer(verifier, producer, config):
    import sys
    if producer.get('python') and producer['python']!=sys.version:
        raise ValueError('Historical producer Python version differs')
    for name,expected in producer.get('packages',{}).items():
        if name not in verifier.versions:
            try:verifier.versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:verifier.versions[name]=None
        if verifier.versions[name]!=expected:raise ValueError('Historical producer package differs: '+name)
    library=Path(config.get('r_library') or Path(sys.prefix)/'lib/R/library')
    for name,digest in producer.get('r_packages',{}).items():
        verifier.pin(library/Path(name).parent.name/'DESCRIPTION',digest)


def _classify(verifier, result, node, context, expected_job, source_config):
    receipt_path = result['receipt']
    receipt = verifier.json(receipt_path, result['sha256'])
    if receipt.get('status') != 'complete' or len(receipt.get('artifacts', {})) < 5:
        raise ValueError('Incomplete historical classifier receipt')
    attempt = Path(receipt['attempt'])
    for name, digest in receipt['artifacts'].items():
        verifier.pin(_safe_child(attempt, name), digest)
    request = verifier.json(attempt / 'request.json')
    if request['fingerprint'] != receipt['fingerprint'] or request['job']['id'] != node['key']:
        raise ValueError('Historical request/receipt binding differs')
    from full_runs._shared.catalogue import remap
    expected_attempt=Path(node['seed_root'])/node['lane']/node['key']/'ATTEMPT'
    recorded_job=remap(request['job'],{str(attempt):str(expected_attempt)})
    if _canonical(recorded_job,source_config,source_config)!=_canonical(expected_job,source_config,source_config):
        raise ValueError('Historical fitted job differs from scientific plan')
    worker = verifier.json(attempt / 'worker_result.json', receipt['worker_result_sha256'])
    if worker.get('status') != 'complete' or worker['verification'] != receipt['verification']:
        raise ValueError('Historical worker verification differs')
    for name, digest in worker.get('certified_artifacts', {}).items():
        verifier.pin(_safe_child(attempt, name), digest)
    for name, version in worker.get('versions', {}).items():
        import platform
        if name not in verifier.versions:
            verifier.versions[name]=platform.python_version() if name == 'python' else importlib.metadata.version(name)
        actual = verifier.versions[name]
        if actual != version:
            raise ValueError('Historical worker package differs: ' + name)
    _dependencies(verifier, attempt, receipt['artifacts'])
    output = Path(worker['out_dir'])
    split = verifier.json(output / 'split.json')
    if split != context['split']:
        # Some serializers include other harmless fields; partition order is not
        # harmless, so compare the two scientific axes explicitly.
        if any(split[k] != context['split'][k] for k in ('train_index', 'test_index')):
            raise ValueError('Historical classifier train/test assignments differ')
    exports = verifier.json(output / 'export_verification.json')
    if set(exports) != set(receipt['verification']['models']):
        raise ValueError('Historical model/export inventory differs')
    models = {}
    for name, row in exports.items():
        if not (row.get('loaded') and row.get('predicted') and row.get('refitted') is False
                and row.get('sample_ids') and row.get('max_probability_difference', 1) <= 1e-12):
            raise ValueError('Historical model replay was not certified: ' + name)
        models[name] = dict(original_path=row['path'], path=verifier.pin(row['path'], row['sha256']), sha256=row['sha256'])
    foundation = output / 'foundation.json'
    if verifier.resolve(foundation).is_file():
        bundle = verifier.json(foundation)
        verifier.handles(bundle.get('encoder_assets', {}))
    return dict(receipt=verifier.resolve(receipt_path).as_posix(),
                original_receipt=receipt_path, attempt=str(verifier.resolve(attempt)),
                original_output=str(output), output=str(verifier.resolve(output)), models=models)


def inspect(graph, source_graph, source_project, *, bindings=None, approved_changes=(), progress=None,
            source_commit=None, _continuing=False):
    """Full offline verification. No writes, training, model loads or scheduler."""
    from .provenance import source_inventory
    from .stages import node_directory
    from .catalogue import training_plan, bootstrap
    from .config import activate
    source_path = Path(source_graph).resolve()
    old = read(source_path)
    if old['config'].get('recovery') and not _continuing:
        raise ValueError('Recover from the original producer graph; chained adoption requires a separate provenance review')
    if old.get('identity') != identity({k: v for k, v in old.items() if k != 'identity'}):
        raise ValueError('Historical execution graph identity differs')
    if graph.get('identity') != identity({k: v for k, v in graph.items() if k != 'identity'}):
        raise ValueError('Target execution graph identity differs')
    if graph.get('scientific_method') != old.get('scientific_method'):
        raise ValueError('Scientific execution method differs')
    prior=None
    if _continuing:
        if (not old['config'].get('recovery') or not source_commit or graph['nodes']!=old['nodes'] or
                _binding(graph['config'])!=_binding(old['config'])):
            raise ValueError('Continuation requires the same recovered graph, roots and runtime')
        with activate(old['config']):prior=session()
        from .provenance import runtime_identity
        if (prior['source_manifest']!=old.get('source_manifest') or prior['runtime']!=runtime_identity(old['config']) or
                any(prior['_data']['target_nodes'].get(n['id'])!=n for n in old['nodes'])):
            raise ValueError('Continuation producer source/runtime differs')
    original_project = str(Path(old['config']['source_root']).parent)
    roots = {original_project: str(Path(source_project).resolve())}
    if prior:roots.update(prior['_data']['roots'])
    verifier = Verifier(roots, bindings)
    from .config import WRITABLE
    for name in WRITABLE:
        actual=verifier.resolve(old['config']['roots'][name])
        roots[old['config']['roots'][name]]=str(actual)
    verifier=Verifier(roots,bindings)
    verifier.input_targets = {old['config']['roots'][name]: graph['config']['roots'][name]
                              for name in ('inputs','metadata','annotations','models')
                              if old['config']['roots'][name] != graph['config']['roots'][name]}
    for name in WRITABLE:
        target=Path(graph['config']['roots'][name]).resolve()
        if prior and target==verifier.resolve(old['config']['roots'][name]).resolve():continue
        if any(target==Path(p).resolve() or target.is_relative_to(Path(p).resolve()) or
               Path(p).resolve().is_relative_to(target) for p in roots.values()):
            raise ValueError('Recovery target overlaps original read-only storage: '+name)
    old_source = verifier.resolve(old['config']['source_root'])
    before = old.get('source_manifest', {})
    historical=None
    if source_commit:
        from .recovery import GitSource
        if not before:raise ValueError('Git recovery requires recorded historical source checksums')
        historical=GitSource(graph['config']['source_root'],source_commit)
        historical.verify(before)
    after = source_inventory(graph['config']['source_root']) if before else {}
    changes = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    if changes - set(approved_changes):
        raise ValueError('Unreviewed stage-recovery source changes: ' + ', '.join(sorted(changes-set(approved_changes))))
    if historical is None:
        for name, digest in before.items():verifier.pin(old_source / name, digest)
    for name in ('registry.json', 'profiles.json', 'assets.json'):
        key = 'full_runs/config/' + name
        if before and before.get(key) != after.get(key):
            raise ValueError('Scientific catalogue changed: ' + name)
    for name in ('conda-explicit.txt', 'pip-requirements.txt', 'manifest.json'):
        relative = Path('installation/locks/linux-64') / name
        if historical is not None:
            if __import__('hashlib').sha256(historical.read(relative.as_posix())).hexdigest()!=sha256(Path(graph['config']['source_root'])/relative):
                raise ValueError('Recovery requires unchanged historical dependency locks')
        elif (old_source / relative).is_file():
            verifier.pin(old_source / relative, sha256(Path(graph['config']['source_root']) / relative))
    verifier.pin(source_path)
    if prior:
        verifier.pin(old['config']['recovery']['manifest'],old['config']['recovery']['sha256'])
        for name in ('index','models'):verifier.pin(prior[name]['path'],prior[name]['sha256'])
        for row in prior['_data']['files'].values():
            _verify_aliases(prior,row)
            for name in [row['path'],*row.get('aliases',[])]:verifier.pin(name,row['sha256'])
    expected_states=_preserved_states(source_project,verifier)
    old_nodes = {_locator(n): n for n in old['nodes']}
    if len(old_nodes)!=len(old['nodes']):raise ValueError('Ambiguous historical stage locators')
    mapped = {}
    for node in graph['nodes']:
        original = old_nodes.get(_locator(node))
        if original is not None:
            mapped[node['id']] = original
    source_to_target = {n['id']: key for key, n in mapped.items()}
    adopted, unfinished, errors = {}, {}, []
    contexts, plans = {}, {}
    if prior:
        adopted=copy.deepcopy(prior['_data']['adopted'])
        target_nodes={n['id']:n for n in graph['nodes']}
        for key,entry in adopted.items():
            if 'context' in entry:
                node=target_nodes[key];contexts[(node['task'],node['seed'])]=entry['context']
    with activate(graph['config']):
        bootstrap(graph['config'])
        # Store's historical implementation/library identity includes the actual
        # native R DESCRIPTION bytes, not just the lock-file text.
        from .recovery import legacy_functions
        for kind in ('cache','checkpoints'):
            marker=next(verifier.resolve(old['config']['roots'][kind]).rglob('complete.json'),None)
            if marker is not None:
                metadata=verifier.json(marker)
                if metadata.get('source')!=legacy_functions(historical or old_source)['source_identity']():
                    raise ValueError('Historical computation/library identity is incompatible')
                break
        for number,node in enumerate(graph['nodes']):
            if progress and number%10==0:
                progress(dict(checked=number,adopted=len(adopted),files=len(verifier.files),
                              hashed_bytes=verifier.hashed_bytes,errors=len(errors)))
            if node['id'] in adopted:continue
            original = mapped.get(node['id'])
            if original is None:
                continue
            try:
                neutral = copy.deepcopy(original)
                neutral['id'] = node['id']
                neutral['dependencies'] = [source_to_target.get(d, d) for d in original['dependencies']]
                if node['stage'] in {'normalize', 'extract', 'core'}:
                    neutral['key'] = node['key']
                for field in ('job', 'source_job'):
                    if field in neutral:
                        neutral[field]['signature'] = node[field]['signature']
                if _contract(neutral) != _canonical(_contract(node),graph['config'],old['config']):
                    raise ValueError('Scientific stage configuration differs')
                pair = (node['task'], node['seed'])
                if 'job' in node:
                    if pair not in plans:
                        current = training_plan(*pair, graph['config'])
                        logical = copy.deepcopy(old['config']);logical['source_root'] = graph['config']['source_root']
                        with activate(logical):previous = training_plan(*pair, logical)
                        plans[pair] = current, previous
                    current, previous = plans[pair]
                    a, b = _job(current, node), _job(previous, original)
                    if _canonical(a, graph['config'], old['config']) != _canonical(b, old['config'], old['config']):
                        raise ValueError('Scientific estimator/feature/search configuration differs')
                state_path = node_directory(old['config'], original) / 'state.json'
                expected=expected_states.get(str(verifier.resolve(state_path)))
                if not verifier.resolve(state_path).is_file() and expected is None:
                    unfinished[node['id']] = dict(status='pending', history=None)
                    continue
                state = verifier.json(state_path,expected)
                if (state.get('node_identity') != identity(original) or
                        before and state.get('source_identity') != identity(before)):
                    raise ValueError('Historical stage/source identity differs')
                if state.get('status') != 'complete':
                    unfinished[node['id']] = dict(status='interrupted' if state['status'] in {'running', 'interrupted'} else 'pending',
                        history=dict(path=str(verifier.resolve(state_path)),sha256=sha256(verifier.resolve(state_path)),
                                     status=state['status'],attempts=state.get('attempt_number',0)), failures=0)
                    if prior:
                        # Same-root retry state is mutable. Preserve its exact
                        # history in the NEW index, not as an immutable input.
                        unfinished[node['id']]['history']['record']=copy.deepcopy(state)
                        verifier.files.pop(str(verifier.resolve(state_path)),None)
                    continue
                verifier.used = {str(verifier.resolve(state_path))}
                result = state.get('result', {})
                entry = dict(source_node=original['id'], state=str(verifier.resolve(state_path)),
                             state_sha256=sha256(verifier.resolve(state_path)), result=result)
                if node['stage'] == 'prepare':
                    context = verifier.json(result['context'], result['sha256'])
                    for name, digest in context['prepared_hashes'].items():verifier.pin(name, digest)
                    for name, record in context['source_identities'].items():
                        if record.get('absent'):raise ValueError('Historical source input was absent')
                        verifier.pin(name, record['sha256'])
                    # Current input names must bind to exactly these source files.
                    if pair not in plans:
                        current = training_plan(*pair, graph['config'])
                        logical=dict(old['config'],source_root=graph['config']['source_root'])
                        with activate(logical):previous = training_plan(*pair, logical)
                        plans[pair] = current, previous
                    from full_runs._shared.inputs import dependency_paths
                    old_inputs = context['source_identities']
                    for name in dependency_paths(plans[pair][0]):
                        logical_name = _canonical(name, graph['config'], old['config'])
                        if logical_name not in old_inputs:raise ValueError('Input contract changed: ' + name)
                        verifier.pin(name, old_inputs[logical_name]['sha256'])
                    contexts[pair] = context
                    entry['context'] = context
                elif node['stage'] in {'normalize', 'extract', 'predict-normalize', 'predict-extract'}:
                    for product in result['products']:
                        path = Path(product['manifest']);doc = verifier.json(path, product['sha256'])
                        if (doc.get('status') != 'complete' or not doc.get('request_id') or
                                'request' in doc and doc['request_id'] != identity(doc['request']) or
                                node['stage'] in {'extract','predict-extract'} and 'request' not in doc):
                            raise ValueError('Historical extraction contract differs')
                        _producer(verifier,doc.get('producer',{}),graph['config'])
                        for name, digest in doc['files'].items():verifier.pin(_safe_child(path.parent,name),digest)
                        verifier.handles(doc.get('dependencies',[]))
                    entry['products'] = copy.deepcopy(result['products'])
                elif node['stage'] == 'classify':
                    if prior:b=rebind_job(previous,b)
                    entry['classification'] = _classify(verifier,result,original,contexts[pair],b,old['config'])
                elif node['stage'] == 'compare':
                    directory = Path(original['seed_root']) / 'comparisons' / original['lane'] / original['key']
                    if verifier.json(directory/'selection.json') != result:
                        raise ValueError('Historical comparison selection differs')
                    rows = list(csv.DictReader(open(verifier.pin(directory/'leaderboard.csv'),newline='')))
                    expected = [{k: str(v or '') for k,v in row.items()} for row in result['candidates']]
                    if rows != expected:raise ValueError('Historical comparison rows differ')
                elif node['stage'] == 'core':
                    receipt=verifier.json(result['receipt'],result['sha256'])
                    for name,digest in receipt['files'].items():verifier.pin(name,digest)
                    for name,digest in node['inputs'].items():verifier.pin(name,digest)
                else:
                    raise ValueError('Unsupported historical stage adapter: ' + node['stage'])
                # Shared files already verified by a predecessor still belong to
                # that predecessor's dependency closure, checked on every guard.
                entry['files'] = sorted(verifier.used | {entry['state']})
                adopted[node['id']] = entry
            except (OSError, ValueError, KeyError, TypeError, StopIteration,importlib.metadata.PackageNotFoundError) as exc:
                errors.append(dict(node=node['id'],reason=str(exc)))
        for node in graph['nodes']:
            if node['id'] in adopted and any(d not in adopted for d in node['dependencies']):
                errors.append(dict(node=node['id'],reason='Historical prerequisite did not qualify'))
    report = dict(valid=not errors,total_stages=len(graph['nodes']),verified_historical_completions=len(adopted),
        remaining_stages=len(graph['nodes'])-len(adopted),
        completed_by_stage=dict(Counter(n['stage'] for n in graph['nodes'] if n['id'] in adopted)),
        exported_models=sum(len(e.get('classification',{}).get('models',{})) for e in adopted.values()),
        extraction_products=sum(len(e.get('products',[])) for key,e in adopted.items()
                                if next(n for n in graph['nodes'] if n['id']==key)['stage']=='extract'),
        interrupted_priority=sum(e['status']=='interrupted' for e in unfinished.values()),
        fresh_retry_stages=sum((e.get('history') or {}).get('status')=='failed' for e in unfinished.values()),
        verified_files=len(verifier.files),hashed_bytes=verifier.hashed_bytes,errors=errors)
    payload=dict(adopted=adopted,unfinished=unfinished,files=verifier.files,roots=roots,
                 bindings=bindings or {},source_graph=str(source_path),source_project=str(Path(source_project).resolve()))
    if historical is not None:
        payload['historical_git']=dict(source=historical.descriptor(),checksums=before)
        report['historical_source']=dict(historical.descriptor(),verified_files=len(before),mode='git-objects')
    if prior:
        payload['inherited_source_proofs']=[*prior['_data'].get('inherited_source_proofs',[])]
        if prior['_data'].get('historical_git'):
            payload['inherited_source_proofs'].append(prior['_data']['historical_git'])
        from .recovery import source_inventory as cache_sources
        cache_binding=prior['cache']
        if sha256(cache_binding['manifest'])!=cache_binding['sha256']:raise ValueError('Previous cache certificate differs')
        cache=read(cache_binding['manifest'])
        old_cache_source=(prior.get('continuation') or {}).get('cache_source_after',cache['current_source'])
        if old_cache_source!=cache_sources(historical):raise ValueError('Continuation cache producer source differs')
        verifier.pin(cache_binding['manifest'],cache_binding['sha256'])
        from omiclass.train.execution import source_identity
        with activate(graph['config']):
            if source_identity()!=cache['new_source_identity']:
                raise ValueError('Continuation checkpoint implementation/library identity differs')
        payload['continuation']=dict(plan=dict(path=str(source_path),sha256=sha256(source_path)),
            recovery=old['config']['recovery'],cache=cache_binding,
            cache_source_before=cache['current_source'],cache_source_after=cache_sources(graph['config']['source_root']))
        report.update(inherited_completions=len(prior['_data']['adopted']),
            new_completions=len(adopted)-len(prior['_data']['adopted']),checkpoint_roots_unchanged=True)
    return report,payload


def prepare(graph, source_graph, source_project, destination, *, execute=False,
            bindings=None, approved_changes=(), expected_completed=None, expected_total=None,progress=None,
            source_commit=None, _continuing=False):
    """Audit first; atomically publish only a completely valid adoption set."""
    report, payload = inspect(graph,source_graph,source_project,bindings=bindings,
                              approved_changes=approved_changes,progress=progress,source_commit=source_commit,_continuing=_continuing)
    for field,expected in [('total_stages',expected_total),('verified_historical_completions',expected_completed)]:
        if expected is not None and report[field]!=expected:
            report['valid']=False
            report['errors'].append(dict(node='recovery',reason='Expected '+field+'='+str(expected)+', observed '+str(report[field])))
    if not execute or not report['valid']:return report
    destination=Path(destination).resolve();source_project=Path(source_project).resolve()
    protected=source_project.parent if (source_project.parent/'preservation').is_dir() else source_project
    if destination==protected or protected in destination.parents:
        raise ValueError('Recovery writes must be outside the original project')
    for root in graph['config']['roots'].values():
        if Path(root).resolve()==destination:raise ValueError('Use a child directory for recovery publication')
    destination.mkdir(parents=True,exist_ok=False)
    # Typed, checksum-proven file aliases also let the existing exact-key cache
    # bridge reconstruct old constructor paths after input preparation relocates.
    cache_bindings=copy.deepcopy(bindings or {})
    verify=Verifier(payload['roots'],payload['bindings'])
    for entry in payload['adopted'].values():
        if 'context' in entry:
            for name,digest in entry['context']['prepared_hashes'].items():
                cache_bindings[name]=dict(path=verify.pin(name,digest),sha256=digest)
    from .recovery import prepare as prepare_cache
    from .config import activate
    original=read(source_graph)
    # The cache library identity includes the selected R DESCRIPTION bytes.
    # Publish under the same context workers use, never the login shell's R.
    if payload.get('continuation'):
        cache_binding=payload['continuation']['cache']
    else:
        with activate(graph['config']):
            legacy=prepare_cache(source_project.parent,destination/'cache',bindings=cache_bindings,
                approved_changes=approved_changes,source_root=verify.resolve(original['config']['source_root']),
                run_root=verify.resolve(Path(original['config']['roots']['intermediates']).parent),
                graph_path=source_graph,read_only_root=protected,source_roots=payload['roots'],
                historical_git=(payload.get('historical_git') or {}).get('source'))
        legacy['operational_interpreters']={str(Path(graph['config'].get('bert_python') or __import__('sys').executable).absolute()):
                                          original['config'].get('bert_python') or original['config']['commands']['python']}
        atomic(destination/'cache/recovery.json',legacy)
        cache_binding=dict(manifest=str(destination/'cache/recovery.json'),sha256=sha256(destination/'cache/recovery.json'))
    payload['target_nodes']={n['id']:n for n in graph['nodes']}
    atomic(destination/'adoptions.json',payload)
    models=[dict(stage=key,model=name,**row) for key,e in payload['adopted'].items()
            for name,row in e.get('classification',{}).get('models',{}).items()]
    atomic(destination/'models.json',models)
    from .provenance import runtime_identity
    doc=dict(format=FORMAT,target_binding=_binding(graph['config']),
        source_manifest=graph.get('source_manifest',{}),runtime=runtime_identity(graph['config']),
        index=dict(path=str(destination/'adoptions.json'),sha256=sha256(destination/'adoptions.json')),
        cache=cache_binding,
        models=dict(path=str(destination/'models.json'),sha256=sha256(destination/'models.json')),
        report=report)
    if payload.get('continuation'):doc['continuation']=payload['continuation']
    atomic(destination/'recovery.json',doc)
    recovered=copy.deepcopy(graph)
    recovered['config']['recovery']=dict(manifest=str(destination/'recovery.json'),sha256=sha256(destination/'recovery.json'))
    recovered['identity']=identity({k:v for k,v in recovered.items() if k!='identity'})
    atomic(destination/'recovered.plan.json',recovered)
    return dict(report,manifest=str(destination/'recovered.plan.json'),recovery=recovered['config']['recovery'])


def continue_recovery(source_graph,destination,*,source_commit,execute=False,progress=None):
    """Reverify inherited AND new completions after a runtime-only repair.

    Never update a live plan/certificate, copy a payload, or change run roots.
    The unchanged cache certificate keeps completed-unit witnesses valid.
    """
    from contextlib import ExitStack
    from itertools import chain
    import fcntl
    from .provenance import source_inventory
    from .pool_queue import directory
    old=read(source_graph)
    if old.get('identity')!=identity({k:v for k,v in old.items() if k!='identity'}):
        raise ValueError('Continuation plan identity differs')
    binding=old['config'].get('recovery')
    if not binding or sha256(binding['manifest'])!=binding['sha256']:
        raise ValueError('Continuation needs a checksum-bound recovered plan')
    previous=read(binding['manifest']);index=previous['index']
    if sha256(index['path'])!=index['sha256']:raise ValueError('Previous adoption index differs')
    data=read(index['path'])
    target=copy.deepcopy(old);target['source_manifest']=source_inventory(target['config']['source_root'])
    target['identity']=identity({k:v for k,v in target.items() if k!='identity'})
    allowed={'omiclass_runtime/recovery.py','omiclass_runtime/stage_adoption.py','omiclass_runtime/cli.py',
             'full_runs/_shared/catalogue.py','full_runs/_shared/runner.py','full_runs/model_runner.py',
             'omiclass_runtime/graph.py','omiclass_runtime/stages.py','omiclass_runtime/status.py',
             'omiclass_runtime/pool_dispatch.py','omiclass_runtime/profiles.py'}
    allowed.update('omiclass_runtime/'+name+'.py' for name in (
        'pool_index','pool_verify','pool_continuation','pool_queue','pool_policy','pool_slurm',
        'pool_supervisor','pool_report','config','assets','io','shared_fs','storage_ledger','pool_capacity'))
    with ExitStack() as stack:
        # Existing stage locks are authoritative even if a dispatcher crashed.
        paths=[Path(old['config']['roots']['results'])/'.lifecycle.lock',directory(old)/'admission.lock']
        # Discover claims only AFTER holding the admission lock.
        for path in chain(paths,(directory(old)/'claims').glob('*.lock')):
            if not path.exists():continue
            stream=stack.enter_context(path.open('rb'))
            try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise ValueError('Recovery is active; wait for all workers/allocations to finish') from exc
        for path in (directory(old)/'allocations').glob('*/status.json'):
            if read(path).get('status') in {'running','draining'}:
                raise ValueError('An allocation is still active; do not refresh a live deployment')
        return prepare(target,source_graph,data['source_project'],destination,execute=execute,
            bindings=data['bindings'],approved_changes=allowed,source_commit=source_commit,
            progress=progress,_continuing=True)


def session(graph=None):
    binding=(graph or {}).get('config',{}).get('recovery')
    if binding is None and os.environ.get('OMICLASS_STAGE_RECOVERY_MANIFEST'):
        binding=dict(manifest=os.environ['OMICLASS_STAGE_RECOVERY_MANIFEST'],sha256=os.environ.get('OMICLASS_STAGE_RECOVERY_SHA256'))
    if not binding:return None
    path=binding['manifest']
    from omiclass.utils.artifacts import cached_checksum
    if cached_checksum(path)!=binding['sha256']:raise ValueError('Stage adoption manifest checksum differs')
    key=(path,binding['sha256'])
    if key not in _sessions:
        doc=read(path)
        if doc.get('format')!=FORMAT:raise ValueError('Unsupported stage adoption version')
        if cached_checksum(doc['index']['path'])!=doc['index']['sha256']:
            raise ValueError('Stage adoption index checksum differs')
        doc['_data']=read(doc['index']['path'])
        _verify_historical_git(doc)
        _sessions.clear();_sessions[key]=doc
    doc=_sessions[key]
    if cached_checksum(doc['index']['path'])!=doc['index']['sha256']:raise ValueError('Stage adoption index checksum differs')
    if cached_checksum(doc['models']['path'])!=doc['models']['sha256']:raise ValueError('Adopted model inventory checksum differs')
    if graph:
        if not doc.get('_runtime_checked'):
            from .provenance import source_inventory,runtime_identity
            if doc['source_manifest'] and source_inventory(graph['config']['source_root'])!=doc['source_manifest']:
                raise ValueError('Stage adoption implementation changed')
            if runtime_identity(graph['config'])!=doc['runtime']:raise ValueError('Stage adoption runtime differs')
            doc['_runtime_checked']=True
        if _binding(graph['config'])!=doc['target_binding']:raise ValueError('Stage adoption target paths differ')
        if any(doc['_data']['target_nodes'].get(n['id'])!=n for n in graph['nodes']):
            raise ValueError('Stage adoption scientific graph differs')
    return doc


def guard(graph, *, fresh=False, inputs_only=False):
    doc=session(graph)
    if doc is None:return
    if fresh:_verify_historical_git(doc)
    from omiclass.utils.artifacts import cached_checksum
    paths=doc['_data']['files']
    if inputs_only:
        names=set()
        for key,entry in doc['_data']['adopted'].items():
            if 'context' in entry:names.update(entry['files'])
        paths={key:paths[key] for key in names}
    for row in paths.values():
        _verify_aliases(doc,row)
        if fresh or generation(row['path'])!=row['generation']:
            before=generation(row['path'])
            digest=sha256(row['path']) if fresh else cached_checksum(row['path'])
            if generation(row['path'])!=before:
                raise ValueError('Adopted dependency changed while verifying: '+row['path'])
            if digest!=row['sha256']:raise ValueError('Adopted dependency changed: '+row['path'])


def _verify_historical_git(doc):
    proofs=list(doc['_data'].get('inherited_source_proofs',[]))
    if doc['_data'].get('historical_git'):proofs.append(doc['_data']['historical_git'])
    for proof in proofs:
        from .recovery import GitSource
        GitSource(**proof['source']).verify(proof['checksums'])


def _verify_aliases(doc, row):
    aliases=row.get('aliases',[])
    if aliases:
        reader=Verifier(doc['_data']['roots'],doc['_data']['bindings'])
        if any(reader.resolve(name)!=Path(row['path']) for name in aliases):
            raise ValueError('Adopted dependency alias changed: '+row['path'])


def record(graph,node):
    doc=session(graph)
    if doc is None:return None
    entry=doc['_data']['adopted'].get(node['id'])
    if entry is None:return None
    from omiclass.utils.artifacts import cached_checksum
    needed=set(entry['files']);todo=list(node['dependencies']);seen=set()
    while todo:
        key=todo.pop()
        if key in seen:continue
        seen.add(key)
        parent=doc['_data']['adopted'].get(key)
        if parent:needed.update(parent['files'])
        todo.extend(doc['_data']['target_nodes'][key]['dependencies'])
    for name in needed:
        row=doc['_data']['files'][name]
        _verify_aliases(doc,row)
        if generation(name)!=row['generation'] and cached_checksum(name)!=row['sha256']:
            raise ValueError('Adopted stage dependency changed: '+name)
    original=read(entry['state'])
    if original.get('status')!='complete':raise ValueError('Adopted stage lost completion')
    return dict(original,adoption=dict(format=FORMAT,original_state=entry['state'],
                original_state_sha256=entry['state_sha256']),result=copy.deepcopy(entry['result']))


def history(graph,node):
    doc=session(graph)
    return doc['_data']['unfinished'].get(node['id'],{}) if doc else {}


def resolver():
    doc=session()
    return Verifier(doc['_data']['roots'],doc['_data']['bindings']) if doc else None


def verified_path(value, expected):
    """Reuse a pinned file version; still detect ordinary mutation on each read."""
    from omiclass.utils.artifacts import cached_checksum
    path=resolver().resolve(value)
    doc=session();row=doc['_data']['files'].get(str(path))
    if (row is None or row['sha256']!=expected or generation(path)!=row['generation']):
        if cached_checksum(path)!=expected:
            raise ValueError('Adopted input changed: '+str(path))
    return str(path)


def _preparation(plan):
    doc=session()
    if not doc:return None
    for key,e in doc['_data']['adopted'].items():
        if 'context' not in e:continue
        node=doc['_data']['target_nodes'][key]
        if node['seed']!=plan['seed']:continue
        if node.get('seed_root')!=str(plan['seed_root']):continue
        return e
    return None


def _prepared_bindings(plan,entry):
    # Preserve logical names before resolving source symlinks: expression.csv
    # and bert_tpm.csv can both point at distinct artifacts named matrix.csv.
    return {str(Path(plan['shared'])/Path(p).name):verified_path(p,h)
            for p,h in entry['context']['prepared_hashes'].items()}


def prepared(plan, *, materialize=False):
    entry=_preparation(plan)
    if entry is None:return None
    context=copy.deepcopy(entry['context']);bindings=_prepared_bindings(plan,entry)
    context['prepared_hashes']={bindings[str(Path(plan['shared'])/Path(p).name)]:h
                                for p,h in context['prepared_hashes'].items()}
    if materialize:
        from .config import owned
        from .io import lock
        from uuid import uuid4
        shared=owned(plan['shared'])
        with lock(shared.parent/'.adopted-inputs.lock'):
            expected={Path(p).name:value for p,value in bindings.items()}
            expected['context.json']=str(resolver().resolve(entry['result']['context']))
            if not shared.exists():
                pending=shared.with_name('.adopted-'+uuid4().hex);pending.mkdir(parents=True)
                for name,path in expected.items():(pending/name).symlink_to(path)
                os.replace(pending,shared)
            for name,path in expected.items():
                alias=shared/name
                # A failed older worker may have created only matrix.csv.
                # Add missing logical aliases in the NEW root; never replace one.
                if not alias.exists() and not alias.is_symlink():alias.symlink_to(path)
                if alias.resolve()!=Path(path).resolve():
                    raise ValueError('Adopted preparation alias changed: '+name)
    return context


def rebind_job(plan, job):
    entry=_preparation(plan)
    if entry is None:return job
    from full_runs._shared.catalogue import remap
    return remap(job,_prepared_bindings(plan,entry))


def classification(plan, job):
    doc=session()
    if doc is None:return None
    for key,entry in doc['_data']['adopted'].items():
        node=doc['_data']['target_nodes'][key]
        if (node['stage']=='classify' and node['seed']==plan['seed'] and node['key']==job['id']
                and node.get('seed_root')==str(plan['seed_root'])):
            return entry['classification']
    return None


@contextmanager
def executing(node):
    token=_stage.set(dict(node=node,index=0))
    try:yield
    finally:_stage.reset(token)


def normalization():
    """Read an adopted normalization tied to this exact executing DAG node.

    Older normalized-products-v2 manifests store only a request digest. Their
    validated source stage/input contract supplies the missing request witness;
    no new request/producer identity is stamped onto the original manifest.
    """
    doc=session();active=_stage.get()
    if doc is None or active is None:return None
    node=active['node']
    for key in node['dependencies']:
        parent=doc['_data']['adopted'].get(key)
        if parent and doc['_data']['target_nodes'][key]['stage'] in {'normalize','predict-normalize'}:
            index=active['index'];products=parent['products']
            if index>=len(products):raise ValueError('Adopted normalization count differs')
            active['index']+=1
            return resolver().resolve(products[index]['manifest'])
    return None


def preview(graph, *, fresh=False, models=False):
    """Use the same completion predicate that actual dispatch/submission uses."""
    guard(graph,fresh=fresh)
    doc=session(graph)
    if doc is None:raise ValueError('This plan has no stage recovery certificate')
    from .pool_queue import complete
    from .config import activate
    from .provenance import runtime_identity
    with activate(graph['config']):
        runtime=runtime_identity(graph['config'])
        remaining=[n for n in graph['nodes'] if not complete(graph,n,runtime)]
    result=dict(doc['report'],remaining_stages=len(remaining),
        current_completed=len(graph['nodes'])-len(remaining),
        remaining_by_stage=dict(Counter(n['stage'] for n in remaining)),
        cpu_stages=sum(not n.get('requires_gpu') for n in remaining),
        gpu_stages=sum(bool(n.get('requires_gpu')) for n in remaining),
        model_inventory=doc['models'],
        scientific_work_executed=False)
    if models:result['models']=read(doc['models']['path'])
    return result
