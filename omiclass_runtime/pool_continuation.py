"""Verified same-root continuation after explicitly reviewed scheduler repairs.

Scientific nodes, fitting implementation, dependency locks, paths and producer
receipts stay unchanged. Only a new certificate and plan are published.
"""
from contextlib import ExitStack
import copy
import fcntl
import hashlib
from pathlib import Path
import os
import pwd
import subprocess
from datetime import datetime,timezone

from .io import atomic,identity,read,sha256
from .pool_verify import generation
from .shared_fs import retry_read

FORMAT='omiclass-scheduler-continuation-v1'
ALLOWED={'omiclass_runtime/'+name+'.py' for name in (
    'pool_index','pool_verify','pool_continuation','pool_dispatch','pool_supervisor',
    'pool_queue','pool_policy','pool_slurm','pool_report','status','config','cli','stages','stage_adoption',
    'io','shared_fs','storage_ledger','pool_capacity','pool_config','profiles','storage','fsva_retirement')}
ALLOWED.add('full_runs/_shared/verification.py')
_certificates={}
TERMINAL={'CANCELLED','COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}


def _queue_clear(jobs,names,runner):
    user=pwd.getpwuid(os.getuid()).pw_name
    result=runner(['squeue','--noheader','--user='+user,'--format=%A|%j|%u'],
        capture_output=True,text=True,check=True,timeout=30)
    for line in result.stdout.splitlines():
        if not line.strip():continue
        fields=line.strip().split('|')
        if len(fields)!=3:raise ValueError('Unreadable Slurm queue; cannot reconcile allocations')
        if fields[0] in jobs or fields[1] in names:
            raise ValueError('Benchmark allocation is still queued or active: '+fields[0])
    return datetime.now(timezone.utc).isoformat()


def _terminal_reports(graph,paths,runner):
    """Require owned, identity-bound terminal accounting; never edit old reports."""
    from .pool_queue import directory,allocation_name,execution_identity
    jobs={}
    for path in (directory(graph)/'submissions').glob('submission-*/submission.json'):
        record=read(path)
        if record.get('graph_identity')!=graph['identity']:
            if not graph['config'].get('continuation') or not record.get('manifest'):continue
            submitted=read(record['manifest'])
            if (submitted.get('identity')!=identity({k:v for k,v in submitted.items() if k!='identity'}) or
                    submitted['identity']!=record.get('graph_identity')):
                raise ValueError('Historical submission plan identity differs')
            if execution_identity(submitted)!=execution_identity(graph):continue
        for row in record.get('jobs',[]):
            job=str(row['job_id']);pool=row['pool']
            if not job.isdigit() or pool not in graph['config']['pool']['pools']:
                raise ValueError('Invalid submitted allocation identity')
            if job in jobs and jobs[job]!=pool:raise ValueError('Ambiguous submitted allocation identity')
            jobs[job]=pool
    reports=[]
    for path in paths:
        row=read(path);job=str(row.get('allocation_id',''))
        if job not in jobs or row.get('pool')!=jobs[job]:
            raise ValueError('Active allocation report has no matching submitted Slurm job: '+str(path))
        reports.append(dict(path=str(path),sha256=sha256(path),job_id=job,pool=jobs[job]))
    names={allocation_name(graph,name) for name in graph['config']['pool']['pools']}
    user=pwd.getpwuid(os.getuid()).pw_name
    try:
        checked=_queue_clear(jobs,names,runner)
        result=runner(['sacct','--noheader','--parsable2','--duplicates','--jobs='+','.join(sorted(jobs)),
            '--format=JobIDRaw,JobName%128,User%64,State%64,ExitCode,ElapsedRaw,End'],
            capture_output=True,text=True,check=True,timeout=30)
    except (OSError,subprocess.SubprocessError) as exc:
        raise ValueError('Cannot verify terminal Slurm allocations; reconciliation refused') from exc
    accounting=[];seen=set()
    for line in result.stdout.splitlines():
        if not line.strip():continue
        fields=line.strip().split('|')
        if len(fields)==8 and fields[-1]=='':fields.pop()
        if len(fields)!=7:raise ValueError('Unreadable Slurm accounting; reconciliation refused')
        job,name,owner,state,exitcode,elapsed,end=fields;allocation=job.split('.',1)[0]
        if allocation not in jobs:raise ValueError('Unexpected Slurm accounting identity: '+job)
        if job==allocation:
            if name!=allocation_name(graph,jobs[job]) or owner!=user:
                raise ValueError('Slurm allocation name/owner differs: '+job)
            seen.add(job)
        elif owner not in ('',user):raise ValueError('Slurm step owner differs: '+job)
        state=(state.split() or [''])[0].split('+')[0]
        if state not in TERMINAL or not elapsed.isdigit() or end in ('','Unknown','None'):
            raise ValueError('Slurm allocation/step is not verifiably terminal: '+job)
        accounting.append(dict(job_id=job,name=name,user=owner,state=state,exit_code=exitcode,
            elapsed_seconds=int(elapsed),end=end))
    if seen!=set(jobs):raise ValueError('Missing Slurm allocation accounting; reconciliation refused')
    return dict(reports=reports,accounting=accounting,queue_checks=[checked]),jobs,names


def certificate(graph):
    binding=graph['config'].get('continuation')
    if not binding:raise ValueError('No scheduler continuation certificate')
    from omiclass.utils.artifacts import cached_checksum
    if cached_checksum(binding['manifest'])!=binding['sha256']:raise ValueError('Continuation certificate changed')
    key=(binding['manifest'],binding['sha256'])
    if key not in _certificates:
        doc=read(binding['manifest'])
        if doc.get('format')!=FORMAT:raise ValueError('Unknown scheduler continuation format')
        _certificates.clear();_certificates[key]=doc
    doc=_certificates[key]
    return doc


def historical_completion(graph,node,path,record):
    doc=certificate(graph)
    expected=doc['completed'].get(node['id'])
    producer=doc.get('completed_producers',{}).get(node['id'],doc['producer_source_identity'])
    if not expected or record.get('source_identity')!=producer:return False
    from omiclass.utils.artifacts import cached_checksum
    return cached_checksum(path)==expected


@retry_read
def guard(graph):
    return _guard(graph,installed=True)


def _guard(graph,*,installed):
    doc=certificate(graph)
    config={k:v for k,v in graph['config'].items() if k not in {'continuation','_config_path'}}
    if identity(config)!=doc['config_identity'] or identity(graph['nodes'])!=doc['nodes_identity']:
        raise ValueError('Continuation scientific graph or runtime configuration differs')
    if graph.get('source_manifest')!=doc['target_source']:raise ValueError('Continuation target source differs')
    from .provenance import source_inventory,runtime_identity
    if installed and source_inventory(graph['config']['source_root'])!=doc['target_source']:
        raise ValueError('Source changed after scheduler continuation')
    if runtime_identity(graph['config'])!=doc['runtime']:raise ValueError('Continuation dependency runtime differs')
    from .recovery import GitSource
    GitSource(**doc['producer_git']).verify(doc['producer_source'])
    from omiclass.utils.artifacts import cached_checksum
    parent=doc.get('parent');seen=set()
    while parent:
        if parent['manifest'] in seen:raise ValueError('Cyclic scheduler continuation provenance')
        seen.add(parent['manifest'])
        if cached_checksum(parent['manifest'])!=parent['sha256']:raise ValueError('Parent continuation changed')
        ancestor=read(parent['manifest'])
        GitSource(**ancestor['producer_git']).verify(ancestor['producer_source'])
        parent=ancestor.get('parent')
    retired_certificates=set()
    for path,row in doc['files'].items():
        if not Path(path).exists():
            from .fsva_retirement import retired_file
            if retired_file(graph['config'],path,row['sha256'],verified=retired_certificates):continue
        if generation(path)!=tuple(row['generation']) and cached_checksum(path)!=row['sha256']:
            raise ValueError('Continuation artifact changed: '+path)


def prepare(source_graph,destination,*,source_commit,execute=False,runner=None,filesystem_storage=False):
    from .provenance import source_inventory,runtime_identity
    from .recovery import GitSource,legacy_functions
    from .pool_queue import directory,execution_identity
    from .pool_index import scope
    from .config import activate
    old=read(source_graph)
    if old.get('identity')!=identity({k:v for k,v in old.items() if k!='identity'}):
        raise ValueError('Producer plan identity differs')
    if old['config'].get('recovery'):
        raise ValueError('Use recovery-continue for adopted historical experiments')
    parent=old['config'].get('continuation')
    if parent:_guard(old,installed=False)
    git=GitSource(old['config']['source_root'],source_commit);before=old.get('source_manifest',{})
    if not before:raise ValueError('Producer plan has no source checksums')
    git.verify(before)
    after=source_inventory(old['config']['source_root'])
    changed={p for p in set(before)|set(after) if before.get(p)!=after.get(p)}
    if changed-ALLOWED:raise ValueError('Unreviewed scheduler source changes: '+', '.join(sorted(changed-ALLOWED)))
    for name in ('conda-explicit.txt','pip-requirements.txt','manifest.json'):
        relative='installation/locks/linux-64/'+name
        if hashlib.sha256(git.read(relative)).hexdigest()!=sha256(Path(old['config']['source_root'])/relative):
            raise ValueError('Dependency locks differ')
    target=copy.deepcopy(old);target['source_manifest']=after
    if filesystem_storage:
        storage=target['config']['pool'].setdefault('storage',{})
        storage.update(admission='filesystem',minimum_free_gib=max(100,float(storage.get('minimum_free_gib',0))))
        storage.pop('budget_gib',None)
    destination=Path(destination).resolve()
    if destination.exists():raise ValueError('Continuation destination already exists; use its saved plan or a new child directory')
    root=Path(old['config']['roots']['intermediates']).resolve()
    if not destination.is_relative_to(root) or destination==root:
        raise ValueError('Publish scheduler continuation beneath the existing intermediates root')
    completed={};producers={};files={};states={};runtime=None
    with ExitStack() as stack:
        # Refuse live supervisors, dispatchers and workers. Never steal locks.
        pool=directory(old)
        paths=[pool/('supervisor-'+execution_identity(old)+'.lock'),
               Path(old['config']['roots']['results'])/'.lifecycle.lock',pool/'admission.lock']
        for path in paths:
            if not path.exists():continue
            stream=stack.enter_context(path.open('rb'))
            try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise ValueError('Active scheduler/worker; drain allocations before continuation') from exc
        # Holding admission and lifecycle locks prevents new legitimate claims.
        # Probe each inherited owner sequentially instead of retaining thousands
        # of FDs. Existing live workers still veto continuation immediately.
        claims=sorted((pool/'claims').glob('*.lock'))
        if claims and not (pool/'admission.lock').is_file():
            raise ValueError('Missing admission lock; cannot safely probe worker claims')
        for path in claims:
            with path.open('rb') as stream:
                try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError as exc:raise ValueError('Active scheduler/worker; drain allocations before continuation') from exc
        active=[path for path in (pool/'allocations').glob('*/status.json')
                if read(path).get('status') in {'running','draining'}]
        reconciliation=None;run=runner or subprocess.run
        if active:reconciliation,jobs,names=_terminal_reports(old,active,run)
        with activate(old['config']),scope(old) as index:
            from omiclass.train.execution import source_identity
            if source_identity()!=legacy_functions(git)['source_identity']():
                raise ValueError('Scientific checkpoint implementation/library identity differs')
            runtime=runtime_identity(old['config']);index.runtime=runtime
            snapshot=index.snapshot.refresh()
            for key,record in snapshot.states.items():
                if record.get('status')!='complete':continue
                if key not in snapshot.done:raise ValueError('Completed stage failed integrity verification: '+key)
                if any(dep not in snapshot.done for dep in index.nodes[key]['dependencies']):
                    raise ValueError('Completed stage has an incompatible/missing dependency: '+key)
                path=Path(old['config']['roots']['results'])/'.execution'/old['config']['run_tag']/identity(key)/'state.json'
                completed[key]=index.verification.checksum(path)
                producers[key]=record.get('source_identity')
                entry=index.verification.entries[key]
                witnesses=dict(entry[2]);witnesses[str(path)]=generation(path)
                for name,digest in index.nodes[key].get('inputs',{}).items():
                    if index.verification.checksum(name)!=digest:raise ValueError('Scientific input changed: '+name)
                    witnesses[name]=generation(name)
                if record.get('result',{}).get('context'):
                    context=read(record['result']['context'])
                    for name,row in context.get('source_identities',{}).items():
                        if row.get('sha256') and index.verification.checksum(name)!=row['sha256']:
                            raise ValueError('Prepared source input changed: '+name)
                        witnesses[name]=generation(name)
                for name,version in witnesses.items():
                    if version is None or Path(name).is_dir():continue
                    from .fsva_retirement import location
                    if Path(name)==location(old['config'])/'index.json':continue
                    files[name]=dict(generation=version,sha256=index.verification.checksum(name))
            if reconciliation:
                try:reconciliation['queue_checks'].append(_queue_clear(jobs,names,run))
                except (OSError,subprocess.SubprocessError) as exc:
                    raise ValueError('Cannot recheck Slurm queue; reconciliation refused') from exc
                for row in reconciliation['reports']:
                    if sha256(row['path'])!=row['sha256']:raise ValueError('Allocation report changed during reconciliation')
                    files[row['path']]=dict(generation=generation(row['path']),sha256=row['sha256'])
            if parent:
                ancestor=certificate(old)
                files.update(ancestor['files'])
                files[parent['manifest']]=dict(generation=generation(parent['manifest']),sha256=parent['sha256'])
            report=dict(valid=True,total_stages=len(old['nodes']),verified_completed=len(completed),
                remaining_stages=len(old['nodes'])-len(completed),verified_files=len(files),
                source_commit=git.commit,checkpoints_unchanged=True,scientific_work_executed=False,
                changed_source_files=sorted(changed),reconciled_allocations=len(active))
            if not execute:return report
            doc=dict(format=FORMAT,producer_git=git.descriptor(),producer_source=before,
                producer_source_identity=identity(before),target_source=after,runtime=runtime,
                execution_identity=execution_identity(old),nodes_identity=identity(old['nodes']),
                config_identity=identity({k:v for k,v in target['config'].items() if k not in {'continuation','_config_path'}}),
                producer_plan=dict(path=str(Path(source_graph).resolve()),sha256=sha256(source_graph)),
                completed=completed,completed_producers=producers,files=files,report=report)
            if parent:doc['parent']=parent
            if reconciliation:doc['terminal_reconciliation']=reconciliation
            destination.mkdir(parents=True,exist_ok=False)
            atomic(destination/'continuation.json',doc)
            target['config']['continuation']=dict(manifest=str(destination/'continuation.json'),sha256=sha256(destination/'continuation.json'))
            target['identity']=identity({k:v for k,v in target.items() if k!='identity'})
            atomic(destination/'continued.plan.json',target)
            return dict(report,manifest=str(destination/'continued.plan.json'))
