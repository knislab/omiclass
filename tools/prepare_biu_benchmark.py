#!/usr/bin/env python3
"""Prepare the non-CLL article DAG; never train, submit or transfer anything."""
import argparse
from collections import Counter
import copy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
EXCLUDED={'cll/internal','cll/dkfz'}


def prepare(config,destination,*,check_inputs=False):
    from omiclass_runtime.catalogue import registry
    from omiclass_runtime.config import activate,SEEDS,owned
    from omiclass_runtime.graph import build
    from omiclass_runtime.io import atomic,identity,sha256
    from omiclass_runtime.pool_slurm import preview
    from omiclass_runtime.profiles import reservation,GIB
    destination=Path(destination).resolve()
    if Path(config['source_root']).resolve()!=ROOT:
        raise ValueError('source_root must select this checkout')
    with activate(config):owned(destination)
    manifest=destination/'benchmark.plan.json'
    if manifest.exists():raise ValueError('Plan already exists; resume the saved manifest instead of replanning')
    from omiclass_runtime.stages import initialize
    with activate(config):initialize(config)
    with activate(config):data,_=registry(hydrate=False)
    requested=sorted(set(data['tasks'])-EXCLUDED)
    original=build(config,tasks=requested,seeds=list(SEEDS))
    graph=copy.deepcopy(original)
    # Missing assets are deployment errors. Scientific compatibility blockers
    # are reported separately and never silently assigned a different protocol.
    if check_inputs:
        from omiclass_runtime.assets import validate
        from omiclass_runtime.preflight import environment
        tasks=sorted({n['task'] for n in graph['nodes'] if n['availability']!='blocked'})
        check=validate(config,tasks=tasks,backends=['cpu','bulkformer','cellfm','bulkrnabert'],hash_files=True)
        check['environment']=environment(config,['cpu','bulkformer','cellfm','bulkrnabert'])
        destination.mkdir(parents=True,exist_ok=True);atomic(destination/'preflight.json',check)
        if not check['valid'] or not check['environment']['valid']:
            raise ValueError('Input/environment preflight failed; inspect '+str(destination/'preflight.json'))
        for task,reason in check['blockers'].items():
            if not isinstance(reason,dict):
                raise ValueError('Cannot establish native compatibility for '+task+': '+str(reason))
            for node in graph['nodes']:
                key=(node.get('job') or {}).get('id') or node['key']
                if node['task']==task and key in reason:
                    node['availability']='blocked';node['reasons'].append(reason[key])
        nodes={n['id']:n for n in graph['nodes']}
        for node in graph['nodes']:
            for dep in node['dependencies']:
                if nodes[dep]['availability']=='blocked':
                    node['availability']='blocked';node['reasons'].append('Blocked dependency: '+dep)
    blocked=[dict(id=n['id'],task=n['task'],seed=n['seed'],stage=n['stage'],configuration=n['key'],
                  reasons=n['reasons']) for n in graph['nodes'] if n['availability']=='blocked']
    eligible={n['id']:n for n in graph['nodes'] if n['availability']!='blocked'}
    needed={key for key,n in eligible.items() if n['stage'] in {'classify','compare','predict'}}
    todo=list(needed)
    while todo:
        for dep in eligible[todo.pop()]['dependencies']:
            if dep not in eligible:raise ValueError('Runnable stage has a blocked prerequisite')
            if dep not in needed:needed.add(dep);todo.append(dep)
    graph['nodes']=[n for n in graph['nodes'] if n['id'] in needed]
    graph['tasks']=sorted({n['task'] for n in graph['nodes']})
    if not graph['nodes']:raise ValueError('No runnable benchmark stages')
    graph['complete_requested_graph']=False  # CLL and unsupported catalogue entries are intentionally absent.
    graph['identity']=identity({k:v for k,v in graph.items() if k!='identity'})
    pools=preview(graph)
    if pools['uncovered']:raise ValueError('Some runnable stages have no allocation pool')
    from omiclass_runtime.benchmark_selection import EXCLUDED as EXCLUDED_CONFIGURATIONS,is_fsva
    for node in graph['nodes']:
        if node['task'] in EXCLUDED or node.get('source_task') in EXCLUDED:
            raise ValueError('A CLL dependency entered the non-CLL graph')
        if (is_fsva(node) or node['stage']=='classify' and node['key'] in EXCLUDED_CONFIGURATIONS or
                (node.get('source_job') or {}).get('id') in EXCLUDED_CONFIGURATIONS):
            raise ValueError('Excluded expression Omiclass entered the graph')
    # These are admission reservations, not measured or predicted retained bytes.
    reserved=sum(reservation(config,n)['persistent'] for n in graph['nodes'])/GIB
    report=dict(version=1,manifest=str(manifest),input_preflight_checked=check_inputs,
        source_catalogue_identity=original['identity'],execution_identity=graph['identity'],
        excluded_workflows=sorted(EXCLUDED),requested_workflows=requested,runnable_workflows=graph['tasks'],seeds=graph['seeds'],
        unsupported_workflows=sorted(set(requested)-set(graph['tasks'])),
        stages=dict(Counter(n['stage'] for n in graph['nodes'])),total_stages=len(graph['nodes']),
        stages_by_workflow={task:dict(Counter(n['stage'] for n in graph['nodes'] if n['task']==task)) for task in graph['tasks']},
        cpu_stages=sum(not n.get('requires_gpu') for n in graph['nodes']),gpu_stages=sum(bool(n.get('requires_gpu')) for n in graph['nodes']),
        unsupported_stages=len(blocked),unsupported_by_workflow=dict(Counter(n['task'] for n in blocked)),
        unsupported_by_stage=dict(Counter(n['stage'] for n in blocked)),
        pools=pools['pools'],maximum_concurrent_allocations=sum(p['allocations'] for p in pools['pools'].values()),
        storage=dict(config['pool']['storage'],retention=config['retention'],
            sum_persistent_admission_reservations_gib=reserved,
            estimate_note='Reservation sum is not a storage forecast. Full retained storage is unmeasured; admission/free-space guards can stop the run.'),
        scratch=dict(path=config['roots']['scratch'],capacity='Detected separately in every allocation; configured caps and free-space margins apply'),
        preparation_tool_sha256=sha256(__file__),scientific_work_executed=False,submitted=False)
    destination.mkdir(parents=True,exist_ok=True)
    atomic(destination/'unsupported.json',blocked)
    atomic(manifest,graph);atomic(destination/'summary.json',report)
    return report


def main(argv=None):
    from omiclass_runtime.config import load
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--check-inputs',action='store_true',help='Read-only input/hash, native compatibility and installed-environment validation')
    args=p.parse_args(argv)
    try:
        report=prepare(load(args.config,environ={}),args.destination,check_inputs=args.check_inputs)
        import json
        print(json.dumps(report,indent=2,sort_keys=True))
        return 0
    except (OSError,ValueError) as error:
        print(str(error),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
