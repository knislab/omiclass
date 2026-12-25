"""Explicit bounded control-plane resubmission, never scientific computation.

Useful for a GPU pool released while waiting for CPU source fits. Run only where
site policy permits a lightweight scheduler client. Unreadable scheduler state
fails closed; it cannot authorize duplicate paid allocations.
"""
from pathlib import Path
import subprocess
import time
import os
import pwd

from .io import read
from .pool_config import settings
from .pool_dispatch import accepts,reservation_signature
from .pool_queue import Queue, directory, execution_identity, complete, cancel_path,allocation_name
from .pool_policy import terminal
from .pool_index import indexed,current,profile,reservation
from .shared_fs import paths,exists


def state(graph):
    if current(graph) is None:
        from .pool_index import scope
        with scope(graph):return state(graph)
    snapshot=current(graph).snapshot.refresh()
    blocked=snapshot.blocked(settings(graph['config'])['max_attempts'])
    unfinished=[n for n in graph['nodes'] if n['id'] not in snapshot.done]
    useful=[n for n in unfinished if n['id'] not in blocked and not n.get('consume_only')]
    nodes={n['id']:n for n in graph['nodes']}
    ready=[n for n in useful if n['id'] in snapshot.ready and n['id'] not in snapshot.claimed]
    pools=[name for name,pool in settings(graph['config'])['pools'].items()
           if any(accepts(name,pool,n,profile(graph['config'],n)) for n in ready)]
    return dict(unfinished=len(unfinished),useful=len(useful),ready_pools=pools,terminal=blocked)


def active(graph,runner):
    jobs={}
    for path in paths(directory(graph)/'submissions','submission-*/submission.json'):
        record=read(path)
        index=current(graph);manifest=record['manifest']
        if index is not None:
            from .pool_verify import generation
            stamp=generation(manifest);cached=index.submissions.get(manifest)
            if not cached or cached[0]!=stamp:
                cached=(stamp,execution_identity(read(manifest)));index.submissions[manifest]=cached
            producer=cached[1]
        else:producer=execution_identity(read(manifest))
        if producer!=execution_identity(graph):continue
        jobs.update({r['job_id']:r['pool'] for r in record.get('jobs',[])})
    # Query current owned jobs rather than historical IDs: squeue can reject a
    # completed ID after Slurm purges it, days before CPU source fits finish.
    response=runner(['squeue','--noheader','--user='+pwd.getpwuid(os.getuid()).pw_name,
                     '--format=%A|%j'],capture_output=True,text=True,check=True)
    names={allocation_name(graph,name):name for name in settings(graph['config'])['pools']}
    pools=set()
    for line in response.stdout.splitlines():
        if not line.strip():continue
        fields=line.strip().split('|',1)
        if len(fields)!=2:raise ValueError('Unreadable scheduler state; refusing resubmission')
        job,name=fields
        if job in jobs:pools.add(jobs[job])
        if name in names:pools.add(names[name])
    return pools


def resource_blocked(graph,name,prior,terminal):
    if prior.get('status')!='resource_blocked':return False
    snapshot=current(graph).snapshot
    candidates=sorted(n['id'] for n in graph['nodes'] if n['id'] not in terminal and n['id'] in snapshot.ready and
        n['id'] not in snapshot.claimed and accepts(name,settings(graph['config'])['pools'][name],n,profile(graph['config'],n)))
    owners=[snapshot.claims[key] for key in snapshot.claimed if key in snapshot.claims]
    return (candidates==prior.get('blocked_ready') and
            reservation_signature(owners,prior.get('hostname'))==prior.get('reservation_signature'))


@indexed
def storage_admission(graph,names,terminal):
    """Check ready work against free capacity and current reservations before billing."""
    from .io import lock
    from .pool_queue import DURABLE
    from .shared_fs import disk_usage
    queue=Queue(graph);index=current(graph);snapshot=index.snapshot
    free=min(disk_usage(graph['config']['roots'][key]).free for key in DURABLE)
    required={}
    for name in names:
        pool=settings(graph['config'])['pools'][name]
        candidates=[index.nodes[key] for key in snapshot.ready if key not in terminal and key not in snapshot.claimed
            and not index.nodes[key].get('consume_only') and accepts(name,pool,index.nodes[key],profile(graph['config'],index.nodes[key]))]
        if candidates:required[name]=min(reservation(graph['config'],n)['persistent'] for n in candidates)
    diagnostic=queue.storage()
    with lock(directory(graph)/'admission.lock'):
        live=queue.live()
        result={}
        for name,amount in required.items():
            room,reason,_=queue.storage_room(live,amount,current=diagnostic,free=free)
            result[name]=dict(admissible=room,reason=reason,available_bytes=free,
                reserved_bytes=sum(r.get('reservation',{}).get('persistent',0) for r in live),minimum_ready_bytes=amount)
        return result


@indexed
def watch(graph, *, execute=False, timeout=86400, interval=30,runner=None,sleep=None):
    from .stage_adoption import guard
    guard(graph,fresh=execute)
    if execute and graph['config'].get('continuation'):
        from .pool_continuation import guard as continuation_guard
        continuation_guard(graph,full=False)
    if timeout<=0 or interval<=0:raise ValueError('Supervisor requires finite positive time limits')
    if not execute:
        from .pool_slurm import preview
        return dict(executed=False,preview=preview(graph),supervisor_timeout_seconds=timeout,
                    note='Explicit execution may submit paid allocations; budgets apply at allocation startup')
    from .pool_slurm import submit
    from .allocation_budget import Budget
    from .io import lock
    from .stages import initialize
    from .config import activate
    with activate(graph['config']):initialize(graph['config'])
    run=runner or subprocess.run;pause=sleep or time.sleep
    end=time.monotonic()+timeout
    # One supervisor per exact scientific selection; allocations keep their
    # independent durable claims. No heartbeat expiry steals a live owner.
    with lock(directory(graph)/('supervisor-'+execution_identity(graph)+'.lock'),blocking=False):
        while time.monotonic()<end:
            if exists(cancel_path(graph)):return dict(status='cancelled')
            progress=state(graph)
            if not progress['useful']:
                return dict(status='complete' if not progress['unfinished'] else 'terminal_dependencies',**progress)
            live=active(graph,run);ready=[];exhausted=[]
            blockers={}
            previous={}
            from .pool_verify import generation
            for path in sorted(paths(directory(graph)/'allocations','*/status.json'),key=lambda p:generation(p)[4]):
                row=read(path)
                if row.get('graph_identity')==graph['identity']:previous[row['pool']]=row
            for name in progress['ready_pools']:
                if name in live:continue
                if previous.get(name,{}).get('status') in {'unschedulable','persistent_budget'}:
                    blockers[name]=previous[name]['status'];continue
                prior=previous.get(name,{})
                if resource_blocked(graph,name,prior,progress['terminal']):
                    blockers[name]='resource_blocked';continue
                budget=Budget(graph,name,'preview')
                rows=read(budget.path) if exists(budget.path) else {}
                if len(rows)>=budget.cycles or sum(r['charged_seconds'] for r in rows.values())+budget.wall>budget.maximum:
                    exhausted.append(name)
                else:ready.append(name)
            if ready:
                storage=storage_admission(graph,ready,progress['terminal'])
                for name,row in storage.items():
                    if not row['admissible']:blockers[name]=row['reason']
                ready=[name for name in ready if name in storage and storage[name]['admissible']]
            if blockers and not live and not ready:return dict(status='configuration_blocker',pools=blockers,**progress)
            if ready:submit(graph,execute=True,runner=run,ready_only=True,only_pools=ready)
            elif not live and exhausted:return dict(status='allocation_budget_exhausted',pools=exhausted,**progress)
            elif not live and not progress['ready_pools']:
                return dict(status='unresolved_dependencies',**progress)
            pause(min(interval,max(0,end-time.monotonic())))
    return dict(status='supervisor_timeout',note='Existing allocations retain their configured bounds')
