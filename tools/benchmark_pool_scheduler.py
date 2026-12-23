#!/usr/bin/env python3
"""Bounded, offline scheduler comparison on a saved DAG; no fitting or submission."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))


def main():
    from omiclass_runtime.io import identity,read
    from omiclass_runtime.pool_index import Index,scope,reservation
    from omiclass_runtime.pool_policy import fair_order
    from omiclass_runtime.pool_queue import execution_identity
    from omiclass_runtime.recovery import GitSource
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--baseline-commit',default='797d3e3')
    p.add_argument('--baseline-queue-limit',type=int,default=400)
    args=p.parse_args()
    if not 1<=args.baseline_queue_limit<=1000:p.error('Use a bounded baseline queue of 1..1000 entries')
    graph=read(args.manifest);nodes=graph['nodes'];git=GitSource(REPO,args.baseline_commit)
    source=ast.parse(git.read('omiclass_runtime/pool_policy.py').decode())
    definition=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='fair_order')
    namespace={'Counter':Counter};exec(compile(ast.Module(body=[definition],type_ignores=[]),'<historical fair_order>','exec'),namespace)
    started=time.perf_counter();index=Index(graph);compile_seconds=time.perf_counter()-started
    snapshot=index.snapshot
    for node in nodes:
        if node['stage']=='prepare':snapshot.change(node['id'],True)
    for node in [n for n in nodes if n['stage']=='normalize'][:43]:snapshot.change(node['id'],True)
    ready=[n for n in nodes if n['id'] in snapshot.ready and not n.get('requires_gpu')]
    def measured(function):
        start=time.perf_counter();value=function();return time.perf_counter()-start,value
    priority=lambda n:reservation(graph['config'],n)['priority']
    estimate=lambda n:reservation(graph['config'],n)['estimated_seconds']
    subset=ready[:args.baseline_queue_limit]
    old_seconds,old_order=measured(lambda:namespace['fair_order'](subset,{}, {},priority,estimate))
    with scope(graph,index):
        new_seconds,new_order=measured(lambda:fair_order(subset,{}, {},priority,estimate))
        full_seconds,full_order=measured(lambda:fair_order(ready,{}, {},priority,estimate))
        digest_seconds,_=measured(lambda:[execution_identity(graph) for _ in range(1000)])
    assert [n['id'] for n in old_order]==[n['id'] for n in new_order]
    legacy_digest_seconds,_=measured(lambda:identity(dict(nodes=nodes,source=graph.get('source_manifest',{}))))
    print(json.dumps(dict(stages=len(nodes),compile_seconds=compile_seconds,
        snapshot='Synthetic completion flags: every preparation and first 43 normalizations; no scientific payload reads',
        ready_cpu_stages=len(ready),compared_queue_size=len(subset),exact_order_equal=True,
        baseline_queue_seconds=old_seconds,optimized_queue_seconds=new_seconds,
        queue_speedup=old_seconds/max(1e-9,new_seconds),optimized_full_queue_seconds=full_seconds,
        baseline_full_graph_identity_seconds=legacy_digest_seconds,
        cached_identity_1000_calls_seconds=digest_seconds,scientific_work_executed=False,submitted=False),indent=2))


if __name__=='__main__':main()
