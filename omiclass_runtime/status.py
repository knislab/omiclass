"""Read-only scheduler-aware status. Never repair a receipt or acquire job locks."""
from collections import Counter,defaultdict
from pathlib import Path
import subprocess
import time

from .io import read,sha256
from .stages import node_directory
from .benchmark_selection import EXCLUDED,PRIMARY_GROUPS,is_fsva


ACTIVE={'RUNNING','COMPLETING','PENDING','CONFIGURING','SUSPENDED','RESIZING'}


def scheduler_states(job_ids):
    if not job_ids:return {}
    ids=','.join(sorted(set(job_ids)))
    try:
        result=subprocess.run(['sacct','-n','-P','-j',ids,'--format=JobIDRaw,JobID,State,Elapsed,MaxRSS,TotalCPU'],
                              capture_output=True,text=True,timeout=20)
    except (OSError,subprocess.TimeoutExpired):return {}
    if result.returncode:return {}
    states={}
    for line in result.stdout.splitlines():
        fields=line.split('|')
        if len(fields)<6 or '.' in fields[0]:continue
        row=dict(zip(('state','elapsed','max_rss','total_cpu'),fields[2:]))
        for alias in fields[:2]:states[alias]=row
    return states


def verify_result(config,node,result,*,checksum=None,diagnostic=None):
    """Optional expensive read-only verification, never unpickle fitted models."""
    from .config import activate
    hash_file=checksum or sha256
    if result.get('receipt'):
        path=Path(result['receipt'])
        if hash_file(path)!=result.get('sha256'):return False
        receipt=read(path)
        if node['stage']=='classify':
            from .catalogue import bootstrap
            with activate(config):
                bootstrap(config)
                from _shared.verification import verify_receipt
                valid,reason=verify_receipt(receipt,receipt.get('fingerprint'),checksum=hash_file)
                if not valid and diagnostic:diagnostic(reason)
                return valid
        if node['stage']=='core':return all(Path(p).is_file() and hash_file(p)==h for p,h in receipt['files'].items())
        if node['stage']=='predict':
            if not all((path.parent/p).is_file() and hash_file(path.parent/p)==h for p,h in receipt['artifacts'].items()):return False
            from .catalogue import bootstrap
            with activate(config):
                bootstrap(config)
                from _shared.verification import verify_shared_dependencies
                verify_shared_dependencies(path.parent,checksum=hash_file)
    if result.get('context'):
        path=Path(result['context'])
        if hash_file(path)!=result.get('sha256'):return False
        if not all(Path(p).is_file() and hash_file(p)==h for p,h in read(path)['prepared_hashes'].items()):return False
    for product in result.get('products',[]):
        path=Path(product['manifest'])
        if hash_file(path)!=product['sha256']:return False
        doc=read(path)
        if doc.get('status')!='complete':return False
        if not all((path.parent/p).is_file() and hash_file(path.parent/p)==h for p,h in doc['files'].items()):return False
        if not all(Path(d['path']).is_file() and hash_file(d['path'])==d['sha256'] for d in doc.get('dependencies',[])):return False
    return True


def summarize(graph,*,scheduler=None,query_scheduler=False,storage=False,verify=False):
    config=graph['config'];records=[];ids=[]
    submitted={}
    submission_root=Path(config['roots']['intermediates'])/config['run_tag']/'slurm'
    if submission_root.is_dir():
        for p in sorted(submission_root.glob('submission-*/submission.json'),key=lambda p:p.stat().st_mtime):
            d=read(p)
            if d.get('submitted') and d.get('graph_identity')==graph['identity']:
                for array in d['arrays']:
                    for index,node in enumerate(array['nodes']):
                        submitted[node]=(array['job_id'],str(index))
    for node in graph['nodes']:
        directory=node_directory(config,node);path=directory/'state.json'
        try:record=read(path) if path.is_file() else {}
        except (OSError,ValueError):record=dict(status='invalid',reason='Unreadable execution record')
        if config.get('recovery'):
            from .stage_adoption import record as adopted_record,history
            try:
                adopted=adopted_record(graph,node)
                if adopted is not None:record=adopted
                elif not record:
                    inherited=history(graph,node)
                    if inherited:record=dict(status=inherited['status'],recovery_history=inherited.get('history'))
            except (OSError,ValueError,KeyError) as exc:record=dict(status='invalid',reason=str(exc))
        if node['id'] in submitted and record.get('status')!='complete':
            job,index=submitted[node['id']]
            record=dict(record,slurm_job_id=job,slurm_array_job_id=job,slurm_array_task_id=index)
        if record.get('slurm_job_id'):ids.append(record['slurm_job_id'])
        records.append((node,directory,record))
    scheduler=scheduler if scheduler is not None else scheduler_states(ids) if query_scheduler else {}
    counts=Counter();workflow=defaultdict(Counter);seeds=defaultdict(Counter);stages=defaultdict(Counter);scopes=defaultdict(Counter)
    rows=[]
    for node,directory,record in records:
        status=record.get('status','pending')
        if node['availability']=='blocked':status='blocked'
        job_id=record.get('slurm_job_id');index=record.get('slurm_array_task_id')
        array_id=record.get('slurm_array_job_id') or job_id
        scheduler_id=array_id+'_'+str(index) if array_id and index is not None else job_id
        accounting=scheduler.get(scheduler_id,scheduler.get(job_id,{}))
        state=(accounting.get('state','').split() or [''])[0].split('+')[0]
        if status=='running':
            if state and state not in ACTIVE:status='interrupted' if state in ('TIMEOUT','PREEMPTED','CANCELLED','NODE_FAIL') else 'failed'
            elif not state:
                # PID/hostname alone do not establish liveness on another node.
                status='stale_or_unverified'
        if state in ('PENDING','CONFIGURING') and status not in ('complete','blocked'):status='pending'
        if state in ('TIMEOUT','PREEMPTED','CANCELLED','NODE_FAIL') and status not in ('complete','blocked'):status='interrupted'
        if state in ('FAILED','OUT_OF_MEMORY','BOOT_FAIL','DEADLINE') and status not in ('complete','blocked'):status='failed'
        if state in ('RUNNING','COMPLETING') and status not in ('complete','blocked'):
            status='retrying' if record.get('attempt_number',0)>1 else 'running'
        if status=='complete':
            result=record.get('result',{})
            if result.get('receipt') and not record.get('adoption'):
                p=Path(result['receipt'])
                if not p.is_file() or sha256(p)!=result.get('sha256'):status='invalid'
            if verify and not record.get('adoption'):
                try:
                    if not verify_result(config,node,result):status='invalid'
                except (OSError,ValueError,KeyError,TypeError):status='invalid'
        counts[status]+=1;workflow[node['task']][status]+=1;seeds[str(node['seed'])][status]+=1;stages[node['stage']][status]+=1
        row=dict(id=node['id'],task=node['task'],seed=node['seed'],stage=node['stage'],backend=node['backend'],
                 status=status,reasons=node['reasons']+([record['reason']] if record.get('reason') else []),
                 slurm_job_id=scheduler_id,accounting=accounting)
        historical_expression=(
            node['stage']=='classify' and node['key'] in EXCLUDED or
            node['stage']=='compare' and node['key'] in PRIMARY_GROUPS or
            node['stage']=='predict' and (node.get('source_job') or {}).get('id') in EXCLUDED)
        scope=('supplementary' if node['task']=='cll/internal' and
            node['key'] in {'expression__none__omiclass','expression__none'} else 'excluded') if historical_expression else 'primary'
        if is_fsva(node):scope='excluded'
        row['benchmark_scope']=scope;scopes[scope][status]+=1
        if record.get('adoption'):row['adoption']=record['adoption']
        measurements=directory/'measurements.json'
        if measurements.is_file():row['measurements']=read(measurements)
        life=directory/'lifecycle.json'
        if life.is_file():
            progress=Path(read(life)['logs'])/'progress_summary.json'
            if progress.is_file():row['progress']=read(progress)
        rows.append(row)
    total=len(rows);eligible=sum(n['availability']!='blocked' for n in graph['nodes'])
    result=dict(version=1,planned=total,eligible=eligible,counts=dict(counts),
        verification='scientific payload hashes and transitive dependencies' if verify else 'completion record/receipt digests; use --verify for full payload checks',
        completed_percentage=100*counts['complete']/total if total else 0,
        eligible_completed_percentage=100*counts['complete']/eligible if eligible else 0,
        entire_requested_graph_complete=bool(total) and counts['complete']==total,
        full_benchmark_selected=graph.get('complete_requested_graph',False),
        by_workflow={k:dict(v) for k,v in workflow.items()},by_seed={k:dict(v) for k,v in seeds.items()},
        by_stage={k:dict(v) for k,v in stages.items()},by_benchmark_scope={k:dict(v) for k,v in scopes.items()},nodes=rows,
        primary_benchmark_complete=bool(scopes['primary']) and all(r['status']=='complete' for r in rows if r['benchmark_scope']=='primary'),
        requires_attention=[r['id'] for r in rows if r['status'] in ('failed','interrupted','invalid','stale_or_unverified')])
    if storage:
        from .storage import report
        result['storage']=report(config,graph)
    if config.get('continuation'):
        from .pool_continuation import certificate
        doc=certificate(graph);current={n['id'] for n in graph['nodes']}
        result['archived_historical_completions']=len(set(doc['completed'])-current)
        result['historical_manifest']=doc['producer_plan']['path']
    return result


def terminal(document):
    lines=[f"Planned {document['planned']} | eligible {document['eligible']} | completed {document['completed_percentage']:.1f}%",
           ' | '.join(f'{key}: {value}' for key,value in sorted(document['counts'].items()))]
    for task,counts in sorted(document['by_workflow'].items()):
        lines.append(task+': '+', '.join(f'{k}={v}' for k,v in sorted(counts.items())))
    if document['requires_attention']:lines.append('Attention: '+str(len(document['requires_attention']))+' jobs; use --json for IDs/reasons')
    return '\n'.join(lines)
