#!/usr/bin/env python3
"""Read-only planning or explicit prediction-only execution; never training."""
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil
from collections import Counter

sys.dont_write_bytecode = True
HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
sys.path.insert(0, str(HOME.parent))


def run_plan(plan, lane, args):
    from _shared.third_cohort import execute_prediction
    jobs = [j for j in plan['jobs'] if j['lane']==lane]
    if getattr(args,'validate_schema',False):
        from _shared.catalogue import validate_schema
        for job in jobs:validate_schema(job['source_job'])
    if args.dry_run or getattr(args,'resume_plan',False) or args.status:
        print(json.dumps(dict(task=plan['task'], seed=plan['seed'], mode='prediction_only',
            target=plan['target'], counts=dict(Counter(j['status'] for j in jobs)),
            schema_validation='passed' if getattr(args,'validate_schema',False) else 'not_requested',
            base_fits=0, searches=0, jobs=jobs), indent=2))
        return 0
    # One encoder/CPU prediction at a time per invocation. Independent lanes
    # can overlap. No training scheduler, source seed lock or old attempt opens.
    from _shared.common import lock
    from omiclass.utils.scratch import validate_root, cleanup
    from omiclass.utils.artifacts import artifact_root
    if artifact_root() is None:
        raise ValueError('Set OMICLASS_ARTIFACT_ROOT to a durable shared artifact directory')
    validate_root(args.scratch_root)
    args.scratch_root.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(args.scratch_root).free < 16 * 1024**3:
        raise ValueError('Insufficient local prediction scratch (minimum 16 GiB)')
    with lock(Path(plan['seed_root'])/('.'+lane+'.prediction.lock'),blocking=False):
        results=[]
        for job in jobs:
            if job['status']!='planned_prediction':
                print(job['id'],job['status'],'; '.join(job['reasons']),flush=True)
                # Keep the full requested graph and its blockers visible.
                # Runnable-subset execution may advance to the next seed once
                # every eligible prediction succeeded; strict mode still
                # requires every requested job. Actual prediction errors below
                # continue to propagate and cannot be hidden by this option.
                if not getattr(args,'runnable_only',False):
                    results.append(False)
                continue
            scratch=Path(tempfile.mkdtemp(prefix='omiclass-predict-',dir=args.scratch_root))
            previous={k:os.environ.get(k) for k in ('TMPDIR','JOBLIB_TEMP_FOLDER','OMICLASS_SCRATCH_ROOT','OMICLASS_ALLOCATION_FILE')}
            try:
                for k in ('TMPDIR','JOBLIB_TEMP_FOLDER','OMICLASS_SCRATCH_ROOT'):os.environ[k]=str(scratch)
                allocation=scratch/'allocation.json'
                available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
                budget=min(available,getattr(args,'cpu_budget',None) or available,
                           getattr(args,'within_task_jobs',1))
                allocation.write_text(json.dumps(dict(jobs=max(1,budget))))
                os.environ['OMICLASS_ALLOCATION_FILE']=str(allocation)
                tempfile.tempdir=None
                execute_prediction(job);results.append(True)
            finally:
                for k,v in previous.items():
                    if v is None:os.environ.pop(k,None)
                    else:os.environ[k]=v
                tempfile.tempdir=None
                cleanup(scratch)
        return 0 if all(results) else 1


def main(task, lane, argv=None):
    # Retain the usual --seed/--n-jobs/--dry-run interface.
    from model_runner import main as native_main
    return native_main(task,lane,argv)
