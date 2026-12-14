#!/usr/bin/env python3
"""Pinned original-code ALS fixed-six recovery; default is a zero-fit preflight.

Execution is only a later approved launch, after exact old-tree retirement.
No production source, attempt, checkpoint, cache or stable lock is modified.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class PinnedSourcePath(list):
    """Old runner data HOME must not become a mutable source import location."""
    def __init__(self, values, replacements):
        self.replacements = replacements
        super().__init__([self.pin(v) for v in values])

    def pin(self, value):
        if not value:
            return value
        return self.replacements.get(str(Path(value).resolve()), value)

    def insert(self, index, value):
        super().insert(index, self.pin(value))

    def append(self, value):
        super().append(self.pin(value))

    def extend(self, values):
        super().extend(self.pin(v) for v in values)


def verify_retired(certificate, original, guard):
    certificate = Path(certificate)
    sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if sha(certificate) != certificate.with_suffix('.sha256').read_text().strip():
        raise ValueError('Retirement certificate checksum differs')
    record = json.loads(certificate.read_text())
    plan_path = original/'docs/source_dependency_audit/cpu_retirement_plan.json'
    plan, plan_sha = guard.load_plan(plan_path)
    if (record.get('status') != 'retired' or record['host'] != 'knislab04'
            or record['root'] != str(original) or record['retirement_plan_sha256'] != plan_sha
            or not record.get('all_target_processes_exited')):
        raise ValueError('ALS retirement certificate does not match reviewed plan')
    expected = plan['hosts']['knislab04']
    if record['processes'] != expected['processes']:
        raise ValueError('Retirement certificate target coverage differs')
    for old in expected['processes']:
        current = guard.process(old['pid'])
        if current and current['start_ticks'] == old['start_ticks'] and current['state'] != 'Z':
            raise ValueError('Old ALS process still exists')
    requests = set(expected['requests'])
    launcher = str(original/'full_runs/als/internal/run_cpu.py')
    for p in guard.processes().values():
        if p['state'] == 'Z':
            continue
        if launcher in p['argv'] or any(r in p['argv'] for r in requests):
            raise ValueError('An old/untagged ALS launcher or worker was restarted')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', choices=['expression','de'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--retirement-certificate', type=Path)
    parser.add_argument('--scratch-root', type=Path, default=Path('/tmp'))
    args = parser.parse_args()
    if args.execute and socket.gethostname().split('.')[0] != 'knislab04':
        raise ValueError('Actual ALS recovery runs only on knislab04')
    if args.execute and not args.retirement_certificate:
        parser.error('Execution requires the ALS retirement certificate')
    preserver = load_module('preserved_source_guard', ROOT/'tools/preserve_legacy_source.py')
    guard = load_module('preserved_retirement_guard', ROOT/'tools/retire_paused_cpu.py')
    snapshot = args.snapshot or Path(json.loads((ROOT/'docs/source_dependency_audit/source_snapshot.json').read_text())['snapshot'])
    manifest = preserver.check_snapshot(snapshot)
    source = snapshot/'source'
    original = Path(manifest['source_root'])
    spec = next(j for j in manifest['configurations']
                if j['task']=='als/internal' and j['configuration']==args.configuration+'__none__omiclass')
    # Preserve data paths while pinning every code import and child PYTHONPATH.
    replacements = {str(original):str(source), str(original/'full_runs'):str(source/'full_runs')}
    remaining = [p for p in sys.path if p and Path(p).resolve() != original/'tools']
    sys.path = PinnedSourcePath([str(source),str(source/'full_runs')]+remaining, replacements)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=os.pathsep.join([str(source),str(source/'full_runs')]))
    # Pin namespace packages as well as sys.path: a later import must not
    # discover a new scientific module from the maintained mutable root.
    import importlib
    for name in ('omiclass','_shared','full_runs','tools'):
        package = importlib.import_module(name)
        paths = [p for p in package.__path__ if Path(p).resolve().is_relative_to(source)]
        if not paths:
            raise ValueError('Preserved package namespace unavailable: '+name)
        package.__path__ = paths
    for name, module in list(sys.modules.items()):
        if name == 'api' or name.startswith(('omiclass.','_shared.')):
            file = getattr(module,'__file__',None)
            if file and not Path(file).resolve().is_relative_to(source):
                raise ValueError('Scientific code was imported before pinning: '+name)
    runner = load_module('preserved_als_runner', source/'full_runs/tools/run_fixed_six_cpu.py')
    runner.HOME = original/'full_runs'
    saved_sha = runner.sha
    def code_or_data_sha(path):
        path = Path(path)
        try:
            relative = str(path.relative_to(original))
        except ValueError:
            return saved_sha(path)
        return saved_sha(source/relative) if relative in manifest['source_files'] else saved_sha(path)
    runner.sha = code_or_data_sha
    if args.execute:
        retirement = verify_retired(args.retirement_certificate, original, guard)
        def require_retirement(attempt):
            verify_retired(args.retirement_certificate, original, guard)
            if Path(attempt).resolve() != Path(spec['attempt']).resolve():
                raise ValueError('Retirement guard belongs to another source configuration')
            return []  # The old paused trees have exited; nothing is continued.
        runner.check_paused = require_retirement
        print(json.dumps(dict(source_snapshot=str(snapshot), retirement_certificate=str(args.retirement_certificate),
            old_tree_retired=True, scientific_source='immutable original source',
            resource_reductions_from_new_package=False),indent=2),flush=True)
    jobs = 12 if args.configuration == 'expression' else 38
    sys.argv = [str(source/'full_runs/tools/run_fixed_six_cpu.py'),
        '--source-attempt',spec['attempt'],'--manifest',spec['manifest'],
        '--output',str(args.output),'--jobs',str(jobs),'--scratch-root',str(args.scratch_root),
        '--execute' if args.execute else '--verify-saved-work']
    result = runner.main()
    origins = {}
    for name, module in list(sys.modules.items()):
        if name == 'api' or name.startswith(('omiclass.','_shared.','full_runs.','tools.')) or name in {'model_runner','model_worker'}:
            file = getattr(module,'__file__',None)
            if file:
                path = Path(file).resolve()
                if not path.is_relative_to(source):
                    raise AssertionError('Imported scientific/worker code escaped preserved source: '+name+' '+str(path))
                origins[name] = str(path.relative_to(source))
    print(json.dumps(dict(configuration=args.configuration,source_snapshot=str(snapshot),
        code_imports_pinned=True,scientific_modules=origins,executed=args.execute,
        expected_retirement_certificate_required=args.execute),indent=2))
    return result


if __name__ == '__main__':
    raise SystemExit(main())
