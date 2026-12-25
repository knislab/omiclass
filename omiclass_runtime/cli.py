"""Portable local/container/Slurm commands. Planning and status do not fit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .config import ROOTS,load,activate
from .io import atomic,identity,read


def checked_graph(path):
    graph=read(path)
    if graph.get('identity')!=identity({k:v for k,v in graph.items() if k!='identity'}):
        raise ValueError('Execution plan checksum/identity differs')
    return graph


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path)
    p.add_argument('--root',action='append',default=[],metavar='NAME=/ABSOLUTE/PATH')
    p.add_argument('--run-tag')
    sub=p.add_subparsers(dest='command',required=True)
    plan=sub.add_parser('plan',help='Offline native execution DAG; default prints summary only')
    for flag in ('task','seed','lane','backend','classifier','configuration','stage'):
        plan.add_argument('--'+flag,action='append',type=int if flag=='seed' else str)
    plan.add_argument('--output',type=Path)
    plan.add_argument('--json',action='store_true')
    plan.add_argument('--prediction-only',action='store_true',help='Consume certified source fits; never schedule missing source training')
    status=sub.add_parser('status',help='Read-only progress and scheduler accounting')
    status.add_argument('--manifest',type=Path,required=True)
    status.add_argument('--scheduler',action='store_true');status.add_argument('--storage',action='store_true')
    status.add_argument('--json',action='store_true')
    status.add_argument('--verify',action='store_true',help='Hash scientific payloads and transitive dependencies read-only')
    recover=sub.add_parser('recovery-prepare',help='Verify historical stages; explicitly publish a separate recovered plan')
    recover.add_argument('--manifest',type=Path,required=True)
    recover.add_argument('--source-manifest',type=Path,required=True)
    recover.add_argument('--source-project',type=Path,required=True)
    recover.add_argument('--source-commit',help='Verify historical source from this Git commit in the current checkout')
    recover.add_argument('--destination',type=Path,required=True)
    recover.add_argument('--approved-changes',type=Path,required=True)
    recover.add_argument('--bindings',type=Path)
    recover.add_argument('--execute',action='store_true')
    recover.add_argument('--expect-completed',type=int)
    recover.add_argument('--expect-stages',type=int)
    continuation=sub.add_parser('recovery-continue',help='Reverify a quiescent recovered run after a runtime-only repair')
    continuation.add_argument('--manifest',type=Path,required=True)
    continuation.add_argument('--destination',type=Path,required=True)
    continuation.add_argument('--source-commit',required=True,help='Commit that produced the existing recovered run')
    continuation.add_argument('--execute',action='store_true',help='Publish new provenance only; never train or submit')
    scheduler_continue=sub.add_parser('pool-continue',help='Verify same-root scientific reuse after reviewed scheduler changes')
    scheduler_continue.add_argument('--manifest',type=Path,required=True)
    scheduler_continue.add_argument('--source-commit',required=True)
    scheduler_continue.add_argument('--destination',type=Path,required=True)
    scheduler_continue.add_argument('--execute',action='store_true')
    scheduler_continue.add_argument('--filesystem-storage',action='store_true',
        help='Replace inode budget admission with filesystem availability and at least 100 GiB headroom')
    scheduler_continue.add_argument('--retry-input-identity-errors',action='store_true',
        help='Credit only logged implementation-identity failures whose historical inputs/tasks pass verification')
    scheduler_continue.add_argument('--exclude-expression-omiclass',action='store_true',
        help='Archive none/limma expression Omiclass stages and replace their comparisons; preserve all historical payloads')
    scheduler_continue.add_argument('--exclude-fsva',action='store_true',
        help='Archive all exact-fSVA non-CLL stages, preserving scientific results and producer evidence')
    recover_preview=sub.add_parser('recovery-preview',help='Read-only verified recovery frontier; no training or submission')
    recover_preview.add_argument('--manifest',type=Path,required=True)
    recover_preview.add_argument('--verify',action='store_true',help='Freshly hash all certified dependency files')
    recover_preview.add_argument('--models',action='store_true',help='Include every original/resolved model filename')
    worker=sub.add_parser('worker',help='Execute exactly one planned stage')
    worker.add_argument('--manifest',type=Path,required=True)
    group=worker.add_mutually_exclusive_group(required=True)
    group.add_argument('--node');group.add_argument('--bucket',type=Path)
    worker.add_argument('--index',type=int)
    local=sub.add_parser('run-local',help='Execute a planned graph in separate local workers')
    local.add_argument('--manifest',type=Path,required=True)
    local.add_argument('--execute',action='store_true',help='Without this flag, only show planned workers')
    slurm=sub.add_parser('slurm',help='Prepare submission scripts, or explicitly submit arrays')
    slurm.add_argument('--manifest',type=Path,required=True);slurm.add_argument('--directory',type=Path)
    slurm.add_argument('--submit',action='store_true');slurm.add_argument('--retry',action='store_true')
    slurm.add_argument('--retry-stale',action='store_true',help='Explicitly include unverified stale workers; execution locks still reject live duplicates')
    pooled=sub.add_parser('pool-submit',help='Preview or explicitly submit independent native allocation pools')
    pooled.add_argument('--manifest',type=Path,required=True)
    pooled.add_argument('--submit',action='store_true')
    pooled.add_argument('--resume',action='store_true',help='Clear cancellation and reset exhausted, unlocked retries')
    pooled.add_argument('--ready-only',action='store_true',help='Submit only pools with ready useful work')
    supervisor=sub.add_parser('pool-watch',help='Preview or explicitly run bounded allocation resubmission')
    supervisor.add_argument('--manifest',type=Path,required=True)
    supervisor.add_argument('--execute',action='store_true')
    supervisor.add_argument('--timeout',type=float,default=86400)
    supervisor.add_argument('--interval',type=float,default=30)
    dispatcher=sub.add_parser('pool-run',help='Run a ready queue inside one existing allocation; preview by default')
    dispatcher.add_argument('--manifest',type=Path,required=True)
    dispatcher.add_argument('--pool',required=True)
    dispatcher.add_argument('--execute',action='store_true')
    dispatcher.add_argument('--deadline',type=float,help='Optional earlier UTC Unix deadline')
    resources=sub.add_parser('pool-report',help='Read-only resource measurements and unapplied recommendations')
    resources.add_argument('--manifest',type=Path,required=True)
    resources.add_argument('--json',action='store_true')
    resources.add_argument('--scheduler',action='store_true',help='Read Slurm allocation accounting, including queued pool jobs')
    resources.add_argument('--live',action='store_true',help='Read current allocation telemetry without scanning attempt history')
    cancel=sub.add_parser('pool-cancel',help='Preview cancellation or explicitly cancel this selection\'s allocations')
    cancel.add_argument('--manifest',type=Path,required=True)
    cancel.add_argument('--execute',action='store_true')
    inventory=sub.add_parser('inventory',help='External dependency manifest, with no patient data')
    inventory.add_argument('--output',type=Path)
    preflight=sub.add_parser('preflight',help='Read-only schema/hash/runtime compatibility checks')
    preflight.add_argument('--task',action='append');preflight.add_argument('--backend',action='append',choices=('cpu','bulkformer','cellfm','bulkrnabert'))
    preflight.add_argument('--hash',action='store_true');preflight.add_argument('--environment',action='store_true')
    preflight.add_argument('--gpu',action='store_true')
    storage=sub.add_parser('storage',help='Retained bytes/file counts; optional managed-run cleanup')
    storage.add_argument('--manifest',type=Path,required=True)
    storage.add_argument('--cleanup',action='store_true');storage.add_argument('--execute',action='store_true')
    storage.add_argument('--policy',choices=('full','resume','prediction'))
    storage.add_argument('--retire-fsva',action='store_true',help='Verify and retire completed CV fSVA state during a controlled pause; dry-run unless --execute')
    storage.add_argument('--retire-excluded-fsva',action='store_true',help='Plan or execute verified cleanup of excluded fSVA execution state while paused')
    storage.add_argument('--cleanup-plan',type=Path,help='Saved excluded-fSVA cleanup plan; required for execution')
    fs=sub.add_parser('filesystem',help='Explicit small filesystem test or cross-node visibility check')
    fs.add_argument('--path',type=Path,required=True)
    fs.add_argument('--publish',action='store_true');fs.add_argument('--observe-sha256')
    core=sub.add_parser('core',help='Ordinary local framework with optional portable directories')
    core.add_argument('--expression',type=Path,required=True);core.add_argument('--options',type=Path,required=True)
    core.add_argument('--manifest',type=Path,help='Save managed standalone plan for status/storage/retry')
    return p


def configuration(args):
    overrides={}
    for value in args.root:
        key,sep,path=value.partition('=')
        if not sep or key not in ROOTS:raise ValueError('--root requires NAME=/ABSOLUTE/PATH')
        overrides.setdefault('roots',{})[key]=path
    if args.run_tag:overrides['run_tag']=args.run_tag
    return load(args.config,overrides)


def emit(value):
    print(json.dumps(value,indent=2,sort_keys=True,default=str))


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command in ('status','worker','run-local','slurm','storage','pool-submit','pool-run','pool-report','pool-cancel','pool-watch','recovery-prepare','recovery-preview','recovery-continue','pool-continue'):
            graph=checked_graph(args.manifest);config=graph['config']
        else:config=configuration(args)
        if args.command=='plan':
            from .graph import build
            graph=build(config,tasks=args.task,seeds=args.seed,lanes=args.lane,backends=args.backend,
                classifiers=args.classifier,configurations=args.configuration,stages=args.stage,prediction_only=args.prediction_only)
            if args.output:
                from .stages import initialize
                from .config import owned
                with activate(config):initialize(config);atomic(owned(args.output),graph)
            if args.json:emit(graph)
            else:
                from collections import Counter
                emit(dict(identity=graph['identity'],nodes=len(graph['nodes']),
                    stages=dict(Counter(n['stage'] for n in graph['nodes'])),
                    availability=dict(Counter(n['availability'] for n in graph['nodes'])),
                    benchmark_policy=graph['benchmark_policy'],
                    tasks=graph['tasks'],seeds=graph['seeds'],manifest=str(args.output) if args.output else None))
        elif args.command=='recovery-prepare':
            from .stage_adoption import prepare
            result=prepare(graph,args.source_manifest,args.source_project,args.destination,
                execute=args.execute,bindings=read(args.bindings) if args.bindings else None,
                approved_changes=read(args.approved_changes),expected_completed=args.expect_completed,
                expected_total=args.expect_stages,source_commit=args.source_commit,
                progress=lambda row: print('Recovery verification: '+json.dumps(row),file=sys.stderr,flush=True))
            emit(result)
            return 0 if result['valid'] else 2
        elif args.command=='pool-continue':
            from .pool_continuation import prepare
            result=prepare(args.manifest,args.destination,source_commit=args.source_commit,execute=args.execute,
                filesystem_storage=args.filesystem_storage,retry_input_errors=args.retry_input_identity_errors,
                exclude_expression_omiclass=args.exclude_expression_omiclass,exclude_fsva=args.exclude_fsva)
            emit(result)
        elif args.command=='recovery-continue':
            from .stage_adoption import continue_recovery
            result=continue_recovery(args.manifest,args.destination,source_commit=args.source_commit,execute=args.execute,
                progress=lambda row:print('Recovery verification: '+json.dumps(row),file=sys.stderr,flush=True))
            emit(result)
            return 0 if result['valid'] else 2
        elif args.command=='recovery-preview':
            from .stage_adoption import preview
            emit(preview(graph,fresh=args.verify,models=args.models))
        elif args.command=='worker':
            node=args.node
            if args.bucket:
                bucket=read(args.bucket)
                if args.index is None or not 0<=args.index<len(bucket['nodes']):raise ValueError('Array index outside planned bucket')
                node=bucket['nodes'][args.index]
            from .stages import run_node
            emit(run_node(graph,node))
        elif args.command=='status':
            from .status import summarize,terminal
            result=summarize(graph,query_scheduler=args.scheduler,storage=args.storage,verify=args.verify)
            emit(result) if args.json else print(terminal(result))
        elif args.command=='run-local':
            from .slurm import local_command
            from .stages import initialize
            if args.execute:
                from .stage_adoption import guard
                guard(graph,fresh=True)
                initialize(config)
            failed=[]
            recovery_runtime=None
            if config.get('recovery'):
                from .provenance import runtime_identity
                recovery_runtime=runtime_identity(config)
            for node in graph['nodes']:
                if recovery_runtime:
                    from .pool_queue import complete
                    if complete(graph,node,recovery_runtime):continue
                if node['availability']=='blocked':
                    failed.append(node['id']);continue
                if node.get('consume_only'):
                    if args.execute:
                        from .stages import run_node
                        try:run_node(graph,node['id'])
                        except Exception as exc:
                            failed.append(node['id']);print(str(exc),file=sys.stderr)
                    else:print('Verify certified source prerequisite: '+node['id'])
                    continue
                # Stage boundaries are processes; in-process callbacks never switch
                # Python/R/JAX environments or reuse mutable RNG/module state.
                local_config=dict(config)
                if config.get('runtime','local')=='local':
                    local_config['commands']=dict(config.get('commands',{}),python=sys.executable)
                cmd=local_command(local_config,node,args.manifest)
                if args.execute:
                    env=dict(os.environ)
                    if 'CUDA_VISIBLE_DEVICES' in env:env['APPTAINERENV_CUDA_VISIBLE_DEVICES']=env['CUDA_VISIBLE_DEVICES']
                    response=subprocess.run(cmd,env=env)
                    if response.returncode:failed.append(node['id'])
                else:print(__import__('shlex').join(cmd))
            if args.execute:
                emit(dict(failed_or_blocked=failed,entire_requested_graph_complete=not failed))
                return 1 if failed else 0
        elif args.command=='slurm':
            from .slurm import submit
            retry=None
            if args.retry:
                from .status import summarize
                eligible={n['id'] for n in graph['nodes'] if n['availability']!='blocked'}
                retry={n['id'] for n in summarize(graph,query_scheduler=args.submit)['nodes']
                       if n['status'] in ('failed','interrupted','invalid') or
                          (n['status']=='blocked' and n['id'] in eligible) or
                          (args.retry_stale and n['status']=='stale_or_unverified') or
                          (n['status']=='pending' and not n.get('slurm_job_id'))}
            directory=args.directory or Path(config['roots']['intermediates'])/config['run_tag']/'slurm'
            from .stages import initialize
            from .config import owned
            with activate(config):
                initialize(config)
                emit(submit(graph,args.manifest,owned(directory),execute=args.submit,retry_ids=retry))
        elif args.command=='pool-submit':
            from .pool_slurm import submit
            emit(submit(graph,execute=args.submit,resume=args.resume,ready_only=args.ready_only))
        elif args.command=='pool-watch':
            from .pool_supervisor import watch
            emit(watch(graph,execute=args.execute,timeout=args.timeout,interval=args.interval))
        elif args.command=='pool-run':
            from .pool_slurm import preview
            if not args.execute:
                emit(preview(graph))
            else:
                from .pool_dispatch import Dispatcher
                result=Dispatcher(graph,args.manifest,args.pool,deadline=args.deadline).run()
                emit(result)
                return 0 if result['status']=='complete' else 75
        elif args.command=='pool-report':
            from .pool_report import report,terminal
            result=report(graph,query_scheduler=args.scheduler,live_only=args.live)
            emit(result) if args.json else print(terminal(result))
        elif args.command=='pool-cancel':
            from .pool_slurm import cancel
            emit(cancel(graph,execute=args.execute))
        elif args.command=='inventory':
            from .assets import inventory
            result=inventory(config)
            if args.output:atomic(args.output,result)
            else:emit(result)
        elif args.command=='preflight':
            from .assets import validate
            result=validate(config,tasks=args.task,backends=args.backend,hash_files=args.hash)
            if args.environment:
                from .preflight import environment
                result['environment']=environment(config,args.backend,args.gpu)
            emit(result)
            return 0 if result['valid'] and not result['blockers'] and result.get('environment',{}).get('valid',True) else 2
        elif args.command=='storage':
            from .storage import cleanup,report
            if args.cleanup_plan and not args.retire_excluded_fsva:
                raise ValueError('--cleanup-plan requires --retire-excluded-fsva')
            if args.retire_excluded_fsva:
                if args.cleanup or args.retire_fsva or not args.cleanup_plan:
                    raise ValueError('Excluded-fSVA cleanup requires --cleanup-plan and no other cleanup mode')
                from .fsva_exclusion_cleanup import cleanup as excluded_cleanup
                emit(excluded_cleanup(graph,args.cleanup_plan,execute=args.execute))
            elif args.retire_fsva:
                if args.cleanup:raise ValueError('Select either general cleanup or fSVA retirement')
                from .fsva_retirement import retire
                emit(retire(graph,execute=args.execute))
            else:emit(cleanup(config,graph,execute=args.execute,policy=args.policy) if args.cleanup else report(config,graph))
        elif args.command=='filesystem':
            from .filesystem import probe,publish,observe
            emit(publish(args.path) if args.publish else observe(args.path,args.observe_sha256) if args.observe_sha256 else probe(args.path))
        elif args.command=='core':
            from .stages import initialize,run_node
            from .standalone import plan
            with activate(config):
                initialize(config)
                graph=plan(config,args.expression,read(args.options))
                manifest=args.manifest or Path(config['roots']['intermediates'])/config['run_tag']/'standalone'/graph['nodes'][0]['key']/'graph.json'
                from .config import owned
                atomic(owned(manifest),graph)
                result=run_node(graph,graph['nodes'][0]['id'])
                emit(dict(manifest=str(manifest),**result))
        return 0
    except Exception as exc:
        from .shared_fs import stale
        if stale(exc):
            import traceback
            traceback.print_exc()
        else:print(type(exc).__name__+': '+str(exc),file=sys.stderr)
        return 2
    except __import__('omiclass_runtime.signals',fromlist=['InterruptedRun']).InterruptedRun as exc:
        print(str(exc),file=sys.stderr)
        return 75
