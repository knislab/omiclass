#!/usr/bin/env python3
"""Prepare or execute one isolated CPU migration; never resume the old launcher.

Without --execute this only reads the source request and prints the proposed
action. All outputs and cache misses go under a NEW directory outside full_runs.
The original attempts, receipts, caches and seed locks remain untouched.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from contextlib import contextmanager

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
HOME = REPO / 'full_runs'


@contextmanager
def isolated_worker_paths(output):
    """Redirect native worker ownership checks to this isolated output only.

    Production helpers normally restrict output to full_runs. Patch their
    in-memory aliases, never their source or HOME; shared inputs stay read-only.
    """
    from _shared import common
    original = common.owned
    root = Path(output).resolve()

    def owned(path):
        path = Path(path).resolve()
        if root not in path.parents:
            raise ValueError('Migration write must stay below isolated output: ' + str(path))
        return path

    def modules():
        return [m for name, m in list(sys.modules.items()) if m is not None and
                (name == '_shared' or name.startswith('_shared.') or
                 name in ('model_runner', 'model_worker'))]

    for module in modules():
        if getattr(module, 'owned', None) is original:
            module.owned = owned
    try:
        yield
    finally:
        # Also restore aliases imported for the first time inside the scope.
        for module in modules():
            if getattr(module, 'owned', None) is owned:
                module.owned = original


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def remap(value, old, new):
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [remap(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: remap(v, old, new) for k, v in value.items()}
    return value


def check_paused(attempt):
    from tools import pause_old_cpu as proc
    procs = proc.snapshot()
    roots = []
    for p in procs.values():
        match = proc.script_argument(p, 'model_worker.py')
        if match and match[0] + 1 < len(p['argv']):
            request = (Path(p['cwd']) / p['argv'][match[0] + 1]).resolve()
            if request == attempt / 'request.json':
                roots.append(p)
    if not roots:
        raise ValueError('Cannot confirm the old source worker remains paused on this host')
    for root in roots:
        tree = [procs[pid] for pid in proc.descendants(procs, root['pid']) if pid in procs]
        if any(p['state'] not in ('T', 't', 'Z') for p in tree):
            raise ValueError('An old source worker is still active; no migration started')
        parent = procs.get(root['ppid'])
        if not parent or parent['state'] not in ('T', 't'):
            raise ValueError('The old CPU launcher is not confirmed paused')
    return [p['pid'] for p in roots]


def configure_r_environment():
    r_home = Path(sys.base_prefix) / 'lib/R'
    if r_home.is_dir():
        os.environ.setdefault('R_HOME', str(r_home))
        for variable in ('R_LIBS', 'R_LIBS_USER', 'R_LIBS_SITE'):
            os.environ.setdefault(variable, str(r_home / 'library'))
        os.environ.setdefault('R_ENVIRON_USER', '/dev/null')
        os.environ.setdefault('R_PROFILE_USER', '/dev/null')


def verify_saved_work(manifest):
    """Deserialize every accepted payload with a fitting tripwire; write nothing."""
    import joblib
    from full_runs.tools.verified_stacking_manifest import load_entry
    from omiclass.train import execution as ex
    counts = dict(candidates=0, probability_blocks=0, searches=0, fit_calls=0)
    if ex.source_identity() != manifest['source_identity']:
        raise ValueError('Saved-work source/library/R identity differs')

    def forbid_fit(frame, event, arg):
        if event == 'call' and frame.f_code.co_name in {'fit', 'fit_transform', 'fit_resample'}:
            obj = frame.f_locals.get('self')
            module = type(obj).__module__ if obj is not None else frame.f_globals.get('__name__', '')
            if module.startswith(('sklearn', 'skopt', 'omiclass', 'xgboost', 'lightgbm')):
                counts['fit_calls'] += 1
                raise AssertionError('Fitting is forbidden in saved-work preflight')

    previous = sys.getprofile()
    sys.setprofile(forbid_fit)
    try:
        for binding in manifest['bindings']:
            path = Path(binding['path'])
            if path.parent.parent.name != 'candidates':
                continue
            value = joblib.load(path)
            if (list(value['cv'].classes) != manifest['class_order'] or
                    list(value['model'].classes_) != manifest['class_order'] or
                    len(value['cv'].oof_true) != len(manifest['full_training_ids'])):
                raise ValueError('Saved candidate population/class order differs')
            counts['candidates'] += 1
            del value
        for (namespace, key), entry in manifest['_aliases'].items():
            value = load_entry(entry)
            counts['probability_blocks' if namespace == 'outer-folds' else 'searches'] += 1
            del value
    finally:
        sys.setprofile(previous)
    if counts['candidates'] != 6 or counts['probability_blocks'] != manifest['counts']['verified']:
        raise ValueError('Saved-work inventory is incomplete')
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-attempt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--scratch-root', type=Path, default=Path('/tmp'))
    parser.add_argument('--min-scratch-free-gib', type=float, default=16)
    parser.add_argument('--verify-saved-work', action='store_true',
                        help='Preflight only: deserialize verified saved work with fitting forbidden')
    args = parser.parse_args()
    if args.verify_saved_work and args.execute:
        parser.error('--verify-saved-work is a preflight-only option')
    source, output = args.source_attempt.resolve(), args.output.resolve()
    if HOME in output.parents or output == HOME or output.exists():
        raise ValueError('Output must be a NEW directory outside production full_runs')
    if args.jobs < 1:
        raise ValueError('--jobs must be positive')
    if args.min_scratch_free_gib <= 0:
        raise ValueError('--min-scratch-free-gib must be positive')
    sys.path.insert(0, str(REPO))
    from full_runs.tools import cpu_job_runtime as operational
    scratch = operational.scratch_info(args.scratch_root,
        int(args.min_scratch_free_gib * operational.GIB))
    request = json.loads((source / 'request.json').read_text())
    job = request['job']
    seed_root = Path(request['plan']['shared']).parent
    expected_source = seed_root / 'cpu' / job['id'] / source.name
    if source != expected_source or job.get('lane') != 'cpu' or job.get('classifier') != 'omiclass':
        raise ValueError('Source must be a native CPU Omiclass production attempt')
    task = str(seed_root.parent.parent.relative_to(HOME))
    expected_host = {'aml/internal': 'knislab03', 'als/internal': 'knislab04'}.get(task)
    if expected_host is None:
        raise ValueError('This reviewed migration is restricted to ALS/AML internal CPU')
    provenance = json.loads((seed_root / 'cpu_provenance.json').read_text())
    for relative, digest in provenance['implementation'].items():
        if sha(REPO / relative) != digest:
            raise ValueError('Production implementation differs from saved work: ' + relative)
    protocol = dict(protocol='fixed-six-honest-native-v1',
        method_change='Six prespecified variants replace per-partition family-wise variant selection',
        implementation_sha256=sha(HOME / 'tools/fixed_six_stacking.py'),
        runner_sha256=sha(__file__), source_attempt=str(source),
        source_request_sha256=sha(source / 'request.json'),
        source_fingerprint=request['fingerprint'], seed=request['plan']['seed'],
        task=task, required_host=expected_host, jobs=args.jobs,
        split_sha256=sha(seed_root / 'shared/split.json'),
        class_names=job['kwargs']['project']['classes_names'],
        output=str(output), production_seed_lock=str(seed_root / '.cpu.lock'))
    protocol['operational_policy'] = dict(
        sha256=sha(operational.__file__), log_cap_bytes=operational.LOG_CAP_BYTES,
        scratch=scratch, scratch_checked_host=socket.gethostname().split('.')[0],
        scratch_check_is_target_host=socket.gethostname().split('.')[0] == expected_host)
    verified_manifest = None
    if args.manifest:
        sys.path.insert(0, str(REPO))
        from full_runs.tools.verified_stacking_manifest import load_manifest
        verified_manifest = load_manifest(args.manifest, source)
        protocol['verified_manifest'] = dict(path=verified_manifest['_manifest_path'],
            sha256=verified_manifest['_manifest_sha256'], counts=verified_manifest['counts'],
            probability_aliases=sum(k[0] == 'outer-folds' for k in verified_manifest['_aliases']),
            search_aliases=sum(k[0] == 'searches' for k in verified_manifest['_aliases']))
    if args.verify_saved_work:
        if verified_manifest is None:
            raise ValueError('--verify-saved-work requires --manifest')
        configure_r_environment()
        # Unpickling imports plotting libraries. Isolate their incidental cache
        # too; the preflight creates no persistent output or production files.
        import tempfile
        previous_mpl = os.environ.get('MPLCONFIGDIR')
        with tempfile.TemporaryDirectory(prefix='omiclass-preflight-', dir=scratch['root']) as temporary:
            os.environ['MPLCONFIGDIR'] = temporary
            try:
                protocol['saved_work_preflight'] = verify_saved_work(verified_manifest)
            finally:
                if previous_mpl is None:
                    os.environ.pop('MPLCONFIGDIR', None)
                else:
                    os.environ['MPLCONFIGDIR'] = previous_mpl
    print(json.dumps(protocol, indent=2), flush=True)
    if not args.execute:
        print('PREPARED ONLY: no fits, no production writes, no lock acquired, no signals sent.')
        return 0
    if socket.gethostname().split('.')[0] != expected_host:
        raise ValueError('Execution requires ' + expected_host + '; this host is ' + socket.gethostname())
    sys.path.insert(0, str(HOME))
    sys.path.insert(0, str(REPO))
    protocol['confirmed_paused_worker_pids'] = check_paused(source)
    if verified_manifest is None:
        raise ValueError('Execution requires the reviewed configuration-specific --manifest')
    output.mkdir(parents=True, exist_ok=False)
    attempt = output / 'attempt_0001'
    attempt.mkdir()
    local = remap(copy.deepcopy(request), str(source), str(attempt))
    local['job'].pop('_allocation_file', None)
    local['job']['kwargs']['runtime']['n_jobs'] = args.jobs
    local['plan']['jobs'] = [local['job']]
    local['fingerprint'] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    (attempt / 'request.json').write_text(json.dumps(local, indent=2))
    (attempt / 'fixed_six_protocol.json').write_text(json.dumps(protocol, indent=2))
    import fcntl
    lock = (output / 'execution.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(OMICLASS_CHECKPOINT_ROOT=str(output / 'checkpoints_v2'),
        OMICLASS_CACHE_ROOT=str(output / 'execution_cache_v2'),
        CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
        MPLBACKEND='Agg')
    os.environ.pop('OMICLASS_ALLOCATION_FILE', None)
    # Resource caps must also reach fitted models restored from the old cache.
    allocation = output / 'allocation.json'
    allocation.write_text(json.dumps(dict(jobs=args.jobs)))
    os.environ['OMICLASS_ALLOCATION_FILE'] = str(allocation)
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS',
                     'VECLIB_MAXIMUM_THREADS'):
        os.environ[variable] = '1'
    configure_r_environment()
    from tools import fixed_six_stacking as fast
    from omiclass.train.execution import heartbeat, source_identity
    import model_worker
    # A library/R-context change alters every native content key. Refuse it
    # explicitly instead of silently treating all completed work as a miss.
    committed = next((source.parent / 'checkpoints_v2/candidates').glob('*/complete.json'), None)
    if committed is None:
        raise ValueError('No committed source candidate is available for this migration')
    expected_identity = json.loads(committed.read_text())['source']
    actual_identity = source_identity()
    if actual_identity != expected_identity:
        raise ValueError('Source/library/R identity differs; no fitting started: expected ' +
                         expected_identity + ', actual ' + actual_identity)
    print('Starting ISOLATED fixed-six output:', attempt,
          '\nProduction attempts and seed locks stay unchanged; old processes stay paused.', flush=True)
    with operational.job_runtime(output, scratch_root=args.scratch_root,
            minimum_free_bytes=scratch['minimum_free_bytes']):
        with heartbeat(), fast.installed(), isolated_worker_paths(output):
            with fast.read_through(checkpoint_sources=[source.parent / 'checkpoints_v2'],
                    cache_sources=[seed_root / 'shared/execution_cache_v2_cpu'],
                    require_saved_candidates=True, verified_manifest=verified_manifest) as hits:
                model_worker.execute(local)
    result = json.loads((attempt / 'worker_result.json').read_text())
    result['stacking_protocol'] = protocol
    # Cumulative worker summaries survive the log cap; never retain millions of
    # repeated preprocessing hits in the migration receipt or progress stream.
    summary = json.loads((attempt / 'progress_summary.json').read_text())
    result['saved_work_loaded'] = summary['saved_work_loaded']
    result['operational_summary'] = summary
    (output / 'migration_result.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE:', output / 'migration_result.json', '; saved entries loaded:',
          sum(result['saved_work_loaded'].values()), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
