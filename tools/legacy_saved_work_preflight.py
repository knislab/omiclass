#!/usr/bin/env python3
"""Verify old CPU saved work using only a preserved original source tree.

No execute option, no fits, no source/attempt/cache/lock writes and no signals.
Only the old runner's artifact-location variable is redirected to the original
data root; imported scientific code must come from the checksum-verified copy.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--configuration', required=True,
                        choices=['aml_internal_seed11_expression_fixed_six_v1',
                                 'als_internal_seed61_expression_fixed_six_v1',
                                 'als_internal_seed61_de_fixed_six_v1'])
    args = parser.parse_args()
    from preserve_legacy_source import check_snapshot
    snapshot = args.snapshot.resolve()
    manifest = check_snapshot(snapshot)
    source = snapshot/'source'
    original = Path(manifest['source_root'])
    spec = next(x for x in manifest['configurations'] if args.configuration in x['manifest'])
    # Drop the mutable source locations, including an inherited PYTHONPATH.
    sys.path[:] = [p for p in sys.path if p and Path(p).resolve() not in
                   {original, original/'full_runs', original/'tools'}]
    sys.path[:0] = [str(source), str(source/'full_runs')]
    sys.dont_write_bytecode = True
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',
                      PYTHONPATH=os.pathsep.join([str(source), str(source/'full_runs')]))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    path = source/'full_runs/tools/run_fixed_six_cpu.py'
    module_spec = importlib.util.spec_from_file_location('preserved_cpu_preflight', path)
    runner = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(runner)
    # Data/checkpoints remain at their original paths. Code and provenance
    # hashes still resolve through runner.REPO, the preserved source directory.
    runner.HOME = original/'full_runs'
    jobs = 50 if spec['task'] == 'aml/internal' else 38 if spec['configuration'].startswith('de__') else 12
    import tempfile
    output = Path(tempfile.gettempdir())/('omiclass-legacy-preflight-not-created-'+str(os.getpid()))
    sys.argv = [str(path), '--source-attempt', spec['attempt'], '--output', str(output),
                '--manifest', spec['manifest'], '--jobs', str(jobs), '--verify-saved-work']
    started = time.monotonic()
    result = runner.main()
    if result or output.exists():
        raise AssertionError('Read-only legacy preflight failed or created an execution output')
    origins = {}
    for name, module in list(sys.modules.items()):
        if name == 'api' or name.startswith(('omiclass.', '_shared.')) or name in {'model_runner', 'model_worker'}:
            file = getattr(module, '__file__', None)
            if file:
                path = Path(file).resolve()
                if not path.is_relative_to(source):
                    raise AssertionError('Scientific import escaped original snapshot: '+name+' '+str(path))
                origins[name] = str(path.relative_to(source))
    print(json.dumps(dict(configuration=args.configuration, snapshot=str(snapshot),
        elapsed_seconds=time.monotonic()-started, all_scientific_imports_preserved=True,
        imported_scientific_modules=origins, fits=0, searches_launched=0,
        outputs_created=False, old_processes_relocated=False,
        limitation='This verifies checkpoint loading with original code, not live-process import relocation or a full training replay.'), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
