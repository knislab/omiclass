"""Slurm DAG submission with arrays, exact upstream dependencies and a global cap.

Planning has no Slurm dependency. Submission is explicit; no shell evaluation of
user configuration occurs. afterany lets independent work survive failures; the
worker refuses to consume any non-complete prerequisite.
"""
from collections import defaultdict
from pathlib import Path
import shlex
import subprocess
import sys

from .io import atomic,identity


def profile(config,node):
    from .profiles import profile as effective
    return effective(config,node)


def batches(graph):
    config=graph['config'];limits=config.get('resources',{}).get('scheduler',{})
    size=max(1,int(limits.get('array_size',1000)));concurrency=max(1,int(limits.get('array_concurrency',16)))
    buckets=[];pending={n['id']:n for n in graph['nodes'] if n['availability']!='blocked' and not n.get('consume_only')}
    done={n['id'] for n in graph['nodes'] if n.get('consume_only') and n['availability']!='blocked'}
    if config.get('recovery'):
        from .pool_queue import complete
        from .provenance import runtime_identity
        runtime=runtime_identity(config)
        done.update(n['id'] for n in graph['nodes'] if complete(graph,n,runtime))
        pending={key:node for key,node in pending.items() if key not in done}
    # Topological generations; retain exact dependencies for independent retries.
    while pending:
        ready=[n for n in pending.values() if set(n['dependencies'])<=done]
        if not ready:raise ValueError('DAG cycle or eligible node depends on a blocked node')
        groups=defaultdict(list)
        for node in ready:
            p=profile(config,node)
            groups[(node['stage'],node['backend'],identity(p),tuple(sorted(node['dependencies'])))].append(node)
        for key,nodes in sorted(groups.items()):
            for offset in range(0,len(nodes),size):
                subset=nodes[offset:offset+size]
                buckets.append(dict(id='array-'+str(len(buckets)),nodes=[n['id'] for n in subset],
                    dependencies=list(key[3]),profile=profile(config,subset[0]),
                    image='omiclass-'+key[1],concurrency=min(concurrency,len(subset))))
        for n in ready:done.add(n['id']);pending.pop(n['id'])
    return buckets


def command(config,image,manifest,bucket=None,index='${SLURM_ARRAY_TASK_ID}',requires_gpu=False,node_id=None):
    python=config.get('commands',{}).get('python','python3')
    arguments=['-B','-m','omiclass_runtime','worker','--manifest',str(manifest)]
    arguments+=['--node',node_id] if node_id is not None else ['--bucket',str(bucket),'--index',index]
    runtime=config.get('runtime','local')
    if runtime=='local':return [python]+arguments
    location=config.get('images',{}).get(image)
    if not location:raise ValueError('Missing image location for '+image)
    if runtime=='apptainer':
        argv=[config.get('commands',{}).get('apptainer','apptainer'),'exec','--cleanenv']
        if requires_gpu:argv+=['--nv']
        mounts=sorted(set(config['roots'].values()),key=len)
        for path in mounts:
            readonly=path in [config['roots'][k] for k in ('inputs','metadata','models','annotations')]
            argv+=['--bind',path+':'+path+(':ro' if readonly else ':rw')]
        for name in ('SLURM_JOB_ID','SLURM_ARRAY_JOB_ID','SLURM_ARRAY_TASK_ID','SLURM_CPUS_PER_TASK'):
            # Submission scripts expand values from their allocation, never the
            # submitting machine. No default GPU mask is supplied.
            argv+=['--env',name+'=${'+name+'-}']
        argv+=['--env','OMICLASS_SOURCE_ROOT=/app',location,'python3']+arguments
        return argv
    if runtime=='docker':
        argv=[config.get('commands',{}).get('docker','docker'),'run','--rm','--read-only',
              '--tmpfs','/tmp:rw,nosuid,nodev','--user','${UID}:${GID}']
        if requires_gpu:argv+=['--gpus','device=${CUDA_VISIBLE_DEVICES:?Slurm_GPU_allocation_required}']
        for path in sorted(set(config['roots'].values())):
            readonly=path in [config['roots'][k] for k in ('inputs','metadata','models','annotations')]
            argv+=['--mount','type=bind,src='+path+',dst='+path+(',readonly' if readonly else '')]
        argv+=['--env','OMICLASS_SOURCE_ROOT=/app']
        for name in ('SLURM_JOB_ID','SLURM_ARRAY_JOB_ID','SLURM_ARRAY_TASK_ID','SLURM_CPUS_PER_TASK','CUDA_VISIBLE_DEVICES'):
            argv+=['--env',name]
        return argv+[location,'python3']+arguments
    raise ValueError('Unsupported container runtime')


def local_command(config,node,manifest):
    """Expand only generated allocation placeholders, without a shell."""
    import os
    argv=command(config,'omiclass-'+node['backend'],manifest,requires_gpu=bool(node.get('requires_gpu')),node_id=node['id'])
    result=[]
    for arg in argv:
        if arg=='${UID}:${GID}':arg=str(os.getuid())+':'+str(os.getgid())
        elif arg=='device=${CUDA_VISIBLE_DEVICES:?Slurm_GPU_allocation_required}':
            if not os.environ.get('CUDA_VISIBLE_DEVICES'):
                raise ValueError('Set CUDA_VISIBLE_DEVICES to the authorized local GPU allocation')
            arg='device='+os.environ['CUDA_VISIBLE_DEVICES']
        else:
            for name in ('SLURM_JOB_ID','SLURM_ARRAY_JOB_ID','SLURM_ARRAY_TASK_ID','SLURM_CPUS_PER_TASK'):
                arg=arg.replace('${'+name+'-}',os.environ.get(name,''))
        result.append(arg)
    return result


def shell_command(argv):
    # Only these generated environment placeholders are expanded by the batch
    # shell. Every other argument is fully shell-quoted.
    import re
    pattern=re.compile(r'^(?:\$\{SLURM_ARRAY_TASK_ID\}|(?:[A-Z_]+=)?\$\{[A-Z_]+-\}|\$\{UID\}:\$\{GID\}|device=\$\{CUDA_VISIBLE_DEVICES:\?Slurm_GPU_allocation_required\})$')
    return ' '.join('"'+a+'"' if pattern.fullmatch(a) else shlex.quote(a) for a in argv)


def prepare(graph,manifest,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    result=[]
    for bucket in batches(graph):
        path=directory/(bucket['id']+'.json');atomic(path,bucket)
        script=directory/(bucket['id']+'.sh')
        argv=command(graph['config'],bucket['image'],manifest,path,requires_gpu=bool(bucket['profile'].get('gpus')))
        script.write_text('#!/usr/bin/env bash\nset -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1\n'
            'export UID GID="$(id -g)"\n'
            'if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; fi\n'
            'exec '+shell_command(argv)+'\n')
        result.append(dict(bucket,bucket_file=str(path),script=str(script)))
    return result


def submit(graph,manifest,directory,*,execute=False,runner=None,retry_ids=None):
    from .stage_adoption import guard
    guard(graph,fresh=execute)
    config=graph['config'];limit=max(1,int(config.get('resources',{}).get('scheduler',{}).get('max_concurrent_jobs',32)))
    from uuid import uuid4
    directory=Path(directory)/('submission-'+uuid4().hex)
    directory.mkdir(parents=True,exist_ok=False)
    # Pending arrays read an immutable snapshot, never a later edited plan.
    manifest=directory/'graph.json';atomic(manifest,graph)
    prepared=prepare(graph,manifest,directory)
    mapping={};slots=[None]*limit;cursor=0;submissions=[]
    run=runner or subprocess.run
    for bucket in prepared:
        if retry_ids is not None and not any(n in retry_ids for n in bucket['nodes']):continue
        if retry_ids is not None:
            bucket['nodes']=[n for n in bucket['nodes'] if n in retry_ids]
            atomic(bucket['bucket_file'],{k:v for k,v in bucket.items() if k not in ('script','bucket_file')})
        tokens=min(limit,bucket['concurrency'],len(bucket['nodes']))
        dependencies=set()
        for dep in bucket['dependencies']:
            if dep in mapping:dependencies.add(mapping[dep])
            # On retry, completed prerequisites need no scheduler reservation;
            # every worker independently verifies their durable state.
        selected=[(cursor+i)%limit for i in range(tokens)];cursor=(cursor+tokens)%limit
        dependencies.update(slots[i] for i in selected if slots[i])
        profile_=bucket['profile'];argv=['sbatch','--parsable',f'--array=0-{len(bucket["nodes"])-1}%{tokens}',
            '--cpus-per-task='+str(profile_.get('cpus',1)),
            '--mem='+str(profile_.get('memory','4G')),'--time='+str(profile_.get('time','01:00:00')),
            '--signal=B:USR1@'+str(profile_.get('warning_seconds',120)),
            '--output='+str(Path(config['roots']['logs'])/config['run_tag']/'slurm-%A_%a.log')]
        if profile_.get('gpu_type') and profile_.get('gpus') and ':' not in str(profile_['gpus']):
            profile_=dict(profile_,gpus=profile_['gpu_type']+':'+str(profile_['gpus']))
        for key,flag in [('partition','--partition'),('account','--account'),('qos','--qos'),('constraint','--constraint'),('gpus','--gpus')]:
            if profile_.get(key) is not None:argv+=[flag+'='+str(profile_[key])]
        if dependencies:argv+=['--dependency=afterany:'+':'.join(sorted(dependencies))]
        argv+=[bucket['script']]
        if execute:
            Path(config['roots']['logs'],config['run_tag']).mkdir(parents=True,exist_ok=True)
            response=run(argv,capture_output=True,text=True,check=True)
            job_id=response.stdout.strip().split(';')[0]
            if not job_id.isdigit():raise ValueError('Invalid sbatch job ID: '+job_id)
        else:job_id='PREVIEW'+str(len(submissions))
        for i,node in enumerate(bucket['nodes']):mapping[node]=job_id+'_'+str(i)
        for i in selected:slots[i]=job_id
        submissions.append(dict(array=bucket['id'],job_id=job_id,command=argv,nodes=bucket['nodes']))
        # Publish incrementally so failed later submissions never erase IDs of
        # arrays Slurm already accepted. This supports reconciliation/retries.
        atomic(Path(directory)/'submission.json',dict(submitted=execute,graph_identity=graph['identity'],arrays=submissions))
    return dict(submitted=execute,arrays=submissions,global_concurrency_limit=limit,
                submission_record=str(directory/'submission.json'))
