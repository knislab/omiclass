#!/usr/bin/env python3
"""Zero-fit original-source ALS preflight plus two real loky checkpoint readers."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def read_in_worker(entry, snapshot_source, barrier, excluded):
    import numpy as np
    import sys
    from omiclass.train import execution
    from full_runs.tools.verified_stacking_manifest import load_entry
    source = Path(snapshot_source)
    for module in (execution, sys.modules[load_entry.__module__]):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise AssertionError('Worker imported mutable scientific/reader source')
    marker = Path(barrier)/str(os.getpid())
    marker.write_text('ready')
    until = time.monotonic()+30
    while len(list(Path(barrier).iterdir())) < 2:
        if time.monotonic() >= until:
            raise TimeoutError('Two independent loky workers did not become ready')
        time.sleep(.02)
    def tripwire(frame, event, arg):
        if event == 'call' and frame.f_code.co_name in {'fit','fit_transform','fit_resample'}:
            obj = frame.f_locals.get('self')
            name = type(obj).__module__ if obj is not None else frame.f_globals.get('__name__','')
            if name.startswith(('sklearn','skopt','omiclass','xgboost','lightgbm')):
                raise AssertionError('Worker tried to fit during checkpoint verification')
    old = sys.getprofile()
    sys.setprofile(tripwire)
    try:
        value = load_entry(entry)
    finally:
        sys.setprofile(old)
    probability = value[1]
    if (set(entry['train_ids'])|set(entry['prediction_ids'])) & set(excluded):
        raise AssertionError('Outer validation patient entered recovered block')
    return dict(pid=os.getpid(), source_identity=execution.source_identity(),
        probability_sha256=hashlib.sha256(probability.tobytes()).hexdigest(),
        probability_shape=list(probability.shape), classes=entry['class_order'],
        imported_execution=str(Path(execution.__file__).resolve()),
        fits=0, searches=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', choices=['expression','de'], required=True)
    parser.add_argument('--candidate-root', type=Path, default=ROOT)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise ValueError('Choose a new audit report path')
    snapshot = Path(json.loads((ROOT/'docs/source_dependency_audit/source_snapshot.json').read_text())['snapshot'])
    path = args.candidate_root/'tools/run_preserved_als.py'
    module_spec = importlib.util.spec_from_file_location('preserved_loky_preflight',path)
    runner = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = runner
    module_spec.loader.exec_module(runner)
    # Put the tested revised source on the path deliberately. The wrapper must
    # still use exclusively the frozen original scientific package in workers.
    sys.path[:0] = [str(args.candidate_root),str(args.candidate_root/'full_runs')]
    original_argv = sys.argv
    output = Path(tempfile.gettempdir())/('omiclass-als-worker-preflight-not-created-'+str(os.getpid()))
    sys.argv = [str(path),'--configuration',args.configuration,'--snapshot',str(snapshot),'--output',str(output)]
    started = time.monotonic()
    try:
        result = runner.main()
    finally:
        sys.argv = original_argv
    if result or output.exists():
        raise AssertionError('Original-source preflight failed or created execution outputs')
    key = 'als_internal_seed61_'+args.configuration+'_fixed_six_v1'
    data = json.loads((ROOT/'stacking_optimization_audit/manifests'/key/'manifest.json').read_text())
    block = next(x for x in data['blocks'] if x['status']=='verified')
    entry = dict(block['entry'])
    for name in ('train_ids','prediction_ids','class_order'):
        entry[name] = block[name]
    excluded = next(x['validation_ids'] for x in data['outer_folds'] if x['outer']==block['outer'])
    from joblib import Parallel, delayed, parallel_config
    with tempfile.TemporaryDirectory(prefix='omiclass-als-two-readers-') as barrier:
        with parallel_config(backend='loky',inner_max_num_threads=1):
            workers = Parallel(n_jobs=2,batch_size=1,pre_dispatch=2)(
                delayed(read_in_worker)(entry,str(snapshot/'source'),barrier,excluded) for _ in range(2))
    from joblib.externals.loky import get_reusable_executor
    get_reusable_executor().shutdown(wait=True)
    if len({w['pid'] for w in workers}) != 2 or len({w['probability_sha256'] for w in workers}) != 1:
        raise AssertionError('Independent workers disagree or did not both execute')
    proof = dict(status='passed',configuration=args.configuration,candidate_root=str(args.candidate_root),
        snapshot=str(snapshot),saved_work_preflight=True,workers=workers,
        two_distinct_loky_workers=True,probabilities_identical=True,base_fits=0,searches=0,
        execution_outputs_created=False,elapsed_seconds=time.monotonic()-started)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open('x') as stream:
        json.dump(proof,stream,indent=2)
    print(json.dumps(proof,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
