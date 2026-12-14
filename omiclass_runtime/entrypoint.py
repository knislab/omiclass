"""Portable configuration support for existing per-workflow run_cpu/run_gpu scripts."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main(task,lane,argv):
    from .config import load,activate
    from .graph import build
    from .io import atomic,read
    from .stages import initialize,node_directory
    from .cli import main as cli
    p=argparse.ArgumentParser(description='Existing task entrypoint with portable roots and stage workers')
    p.add_argument('--portable-config',type=Path)
    p.add_argument('--seed',type=int,nargs='+',required=True)
    p.add_argument('--n-jobs','--task-jobs',type=int,default=1,help='Legacy local concurrency; portable local stages execute sequentially')
    p.add_argument('--within-task-jobs',type=int);p.add_argument('--cpu-budget',type=int)
    p.add_argument('--scratch-root',type=Path);p.add_argument('--run-tag')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--status',action='store_true')
    p.add_argument('--resume-plan',action='store_true');p.add_argument('--fresh',action='store_true')
    p.add_argument('--validate-schema',action='store_true')
    p.add_argument('--runnable-only',action='store_true')
    p.add_argument('--prediction-only',action='store_true')
    for field in ('configuration','classifier','backend','stage'):p.add_argument('--'+field,action='append')
    args=p.parse_args(argv)
    overrides={}
    if args.run_tag:overrides['run_tag']=args.run_tag
    if args.scratch_root:overrides['roots']={'scratch':str(args.scratch_root)}
    config=load(args.portable_config,overrides)
    if args.within_task_jobs:
        config['resources'].setdefault('default',{})['cpus']=min(args.within_task_jobs,args.cpu_budget or args.within_task_jobs)
    graph=build(config,tasks=[task],seeds=args.seed,lanes=[lane],backends=args.backend,
        classifiers=args.classifier,configurations=args.configuration,stages=args.stage,prediction_only=args.prediction_only)
    path=Path(config['roots']['intermediates'])/config['run_tag']/'entrypoints'/task/(lane+'-plan.json')
    if args.dry_run or args.resume_plan:
        print(json.dumps(dict(identity=graph['identity'],nodes=len(graph['nodes']),
            stages=dict(Counter(n['stage'] for n in graph['nodes'])),
            availability=dict(Counter(n['availability'] for n in graph['nodes'])),
            local_execution='sequential independent stage workers; use Slurm for concurrent arrays'),indent=2))
        return 0
    if args.status:return cli(['status','--manifest',str(path),'--json'])
    if args.fresh and any((node_directory(config,n)/'state.json').exists() for n in graph['nodes']):
        p.error('--fresh refuses prior state; select a new run tag')
    with activate(config):
        initialize(config)
        if path.exists() and read(path)['identity']!=graph['identity']:
            p.error('Existing plan differs; preserve it and select a new run tag')
        atomic(path,graph)
    return cli(['run-local','--manifest',str(path),'--execute'])
