#!/usr/bin/env python3
"""Enumerate every task/seed without launching, then smoke-test CLI dry-runs.

Outputs belong to an explicit audit directory, never production results.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'full_runs')]
sys.dont_write_bytecode=True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--current-tree',action='store_true',help='Allow the pre-integration training graph; label it explicitly')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from model_runner import build_plan
    from _shared.catalogue import registry,validate_schema
    data,_=registry();counts=[];validation_errors=[]
    for task in data['tasks']:
        for seed in (11,61,73,80,89):
            plan=build_plan(task,seed,2)
            for lane in ('cpu','gpu'):
                jobs=[j for j in plan['jobs'] if j['lane']==lane]
                counts.append(dict(task=task,seed=seed,lane=lane,mode=plan.get('mode','training'),
                                   jobs=len(jobs),statuses=dict(collections.Counter(j.get('status','training') for j in jobs))))
            if seed==11 and plan.get('mode')!='prediction_only':
                for job in plan['jobs']:
                    try:validate_schema(job)
                    except Exception as exc:validation_errors.append(dict(task=task,configuration=job['id'],reason=str(exc)))
    expected={'brca/scanb','ibd/gse235236','ra/peac'}
    observed={c['task'] for c in counts if c['mode']=='prediction_only'}
    if not args.current_tree and observed!=expected:
        raise ValueError('Integration is not applied: third-cohort graph is still training. Use --current-tree only to audit the preserved baseline.')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    cli=[]
    tasks=['brca/scanb','ibd/gse235236','ra/peac'] if observed else ['brca/internal','ibd/internal','ra/internal']
    for task in tasks:
        for lane in ('cpu','gpu'):
            output=args.output/(task.replace('/','_')+'_'+lane+'_dryrun.json')
            with output.open('w') as stream:
                result=subprocess.run([sys.executable,'-B',str(ROOT/'full_runs'/task/('run_'+lane+'.py')),
                    '--seed','11','61','73','80','89','--n-jobs','2','--dry-run','--validate-schema'],
                    cwd=ROOT,env=env,stdout=stream,stderr=subprocess.PIPE,text=True,timeout=300)
            cli.append(dict(task=task,lane=lane,returncode=result.returncode,error=result.stderr))
    result=dict(source=str(ROOT),revised_graph=observed==expected,task_seed_lanes=counts,
                schema_errors=validation_errors,cli_checks=cli,training_launched=False,production_writes=False)
    (args.output/'enumeration.json').write_text(json.dumps(result,indent=2))
    failures=validation_errors+[c for c in cli if c['returncode']]
    print(json.dumps(dict(tasks=len(data['tasks']),seeds=5,task_seed_lane_plans=len(counts),
        revised_graph=result['revised_graph'],schema_errors=len(validation_errors),cli_checks=len(cli),
        cli_failures=sum(c['returncode']!=0 for c in cli),output=str(args.output)),indent=2))
    return 1 if failures else 0


if __name__=='__main__':raise SystemExit(main())
