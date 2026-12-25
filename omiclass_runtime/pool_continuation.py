"""Verified same-root continuation after explicitly reviewed scheduler repairs.

Fitting implementation, dependency locks, paths and producer receipts stay
unchanged. Optional explicit benchmark selection archives excluded nodes and
publishes separate comparisons. Only a new certificate and plan are written.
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
INPUT_IDENTITY_ERROR='Input identities changed for this seed. Preserve old results and use --run-tag NEW_NAME.'
ALLOWED={'omiclass_runtime/'+name+'.py' for name in (
    'pool_index','pool_verify','pool_continuation','pool_dispatch','pool_supervisor',
    'pool_queue','pool_policy','pool_slurm','pool_report','status','config','cli','stages','stage_adoption',
    'io','shared_fs','storage_ledger','pool_capacity','pool_config','profiles','storage','fsva_retirement','verification_cache',
    'graph','benchmark_selection','fsva_exclusion_cleanup')}
ALLOWED.add('full_runs/_shared/verification.py')
ALLOWED.add('full_runs/_shared/inputs.py')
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


def prepared_context(plan,sources,context):
    """Accept only explicitly certified, unchanged historical preparation.

    Input identities historically included operational verifier source bytes.
    This does not discard that identity: the original context and its scientific
    task/input identities must match a reviewed continuation certificate.
    """
    manifest=os.environ.get('OMICLASS_CONTINUATION_MANIFEST')
    expected=os.environ.get('OMICLASS_CONTINUATION_SHA256')
    if not manifest or not expected:return False
    from .verification_cache import checksum
    if checksum(manifest)!=expected:raise ValueError('Continuation certificate changed')
    doc=read(manifest);path=Path(plan['shared'])/'context.json'
    row=doc.get('prepared_contexts',{}).get(str(path.resolve()))
    if row is None:return False
    from _shared.common import identity as original_identity
    return (checksum(path)==row['sha256'] and context['identity']==row['identity'] and
        plan['seed']==row['seed'] and original_identity(plan['definition'])==row['task_identity'] and
        sources==context['source_identities']==row['source_identities'])


def failures(graph,record,node_id=None):
    count=record.get('failures',0)
    if graph['config'].get('continuation'):
        credit=certificate(graph).get('retry_credits',{}).get(node_id or record.get('node'),{})
        count-=credit.get('credits',0)
    return max(0,count)


@retry_read
def guard(graph,*,full=True):
    return _guard(graph,installed=True,verify_files=full)


def _guard(graph,*,installed,verify_files=True):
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
    if not verify_files:return
    from .pool_verify import Verification
    verifier=Verification(graph)
    retired_certificates=set()
    for path,row in doc['files'].items():
        if not Path(path).exists():
            from .fsva_retirement import retired_file
            if retired_file(graph['config'],path,row['sha256'],verified=retired_certificates):continue
        if generation(path)!=tuple(row['generation']) and verifier.checksum(path)!=row['sha256']:
            raise ValueError('Continuation artifact changed: '+path)


def _reviewed_selection_sources(git, before, after):
    """Approve only the exact policy edits, never arbitrary scientific runner changes."""
    edits = {
        'full_runs/_shared/catalogue.py': (
            b"        return 'supplementary' if task==SUPPLEMENTARY_TASK else 'excluded'\n    return 'primary'",
            b"        return 'supplementary' if task==SUPPLEMENTARY_TASK else 'excluded'\n"
            b"    if configuration=='expression__limma__omiclass':return 'excluded'\n    return 'primary'"),
        'full_runs/model_runner.py': (
            b"if primary_only and group=='expression__none':group+='__benchmark'",
            b"if primary_only and group in ('expression__none','expression__limma'):group+='__benchmark'")}
    approved = set()
    for path, (old, new) in edits.items():
        if before.get(path) == after.get(path):continue
        original = git.read(path)
        expected=original.replace(old,new) if original.count(old)==1 else original
        if path=='full_runs/_shared/catalogue.py':
            line=b"    if configuration=='expression__limma__omiclass':return 'excluded'\n"
            extension=b"    if task not in {'cll/internal','cll/dkfz'} and 'fsva_exact' in configuration.split('__'):return 'excluded'\n"
            if extension not in expected:expected=expected.replace(line,line+extension)
        if hashlib.sha256(expected).hexdigest() != after.get(path):
            raise ValueError('Unreviewed benchmark/scientific source change: ' + path)
        approved.add(path)
    return approved


def prepare(source_graph,destination,*,source_commit,execute=False,runner=None,filesystem_storage=False,
            retry_input_errors=False,exclude_expression_omiclass=False,exclude_fsva=False):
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
    if parent:
        _guard(old,installed=False,verify_files=False)
    git=GitSource(old['config']['source_root'],source_commit);before=old.get('source_manifest',{})
    if not before:raise ValueError('Producer plan has no source checksums')
    git.verify(before)
    after=source_inventory(old['config']['source_root'])
    changed={p for p in set(before)|set(after) if before.get(p)!=after.get(p)}
    approved = _reviewed_selection_sources(git,before,after)
    if changed-ALLOWED-approved:raise ValueError('Unreviewed scheduler source changes: '+', '.join(sorted(changed-ALLOWED-approved)))
    for name in ('conda-explicit.txt','pip-requirements.txt','manifest.json'):
        relative='installation/locks/linux-64/'+name
        if hashlib.sha256(git.read(relative)).hexdigest()!=sha256(Path(old['config']['source_root'])/relative):
            raise ValueError('Dependency locks differ')
    target=copy.deepcopy(old);target['source_manifest']=after
    selection = None
    if exclude_expression_omiclass or exclude_fsva:
        from .benchmark_selection import restrict
        target, selection = restrict(target,exclude_fsva=exclude_fsva)
    target_ids = {n['id'] for n in target['nodes']}
    if filesystem_storage:
        storage=target['config']['pool'].setdefault('storage',{})
        storage.update(admission='filesystem',minimum_free_gib=max(100,float(storage.get('minimum_free_gib',0))))
        storage.pop('budget_gib',None)
    destination=Path(destination).resolve()
    if destination.exists():raise ValueError('Continuation destination already exists; use its saved plan or a new child directory')
    root=Path(old['config']['roots']['intermediates']).resolve()
    if not destination.is_relative_to(root) or destination==root:
        raise ValueError('Publish scheduler continuation beneath the existing intermediates root')
    completed={};producers={};files={};states={};runtime=None;prepared_contexts={}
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
                if read(path).get('status') in {'running','draining','initializing'}]
        reconciliation=None;run=runner or subprocess.run
        if active:reconciliation,jobs,names=_terminal_reports(old,active,run)
        if parent:
            from .verification_cache import Shared
            # Import old digests only for exact local generations, under pause.
            Shared(old).seed(certificate(old)['files'])
            _guard(old,installed=False)
        with activate(old['config']),scope(old) as index:
            from omiclass.train.execution import source_identity
            if source_identity()!=legacy_functions(git)['source_identity']():
                raise ValueError('Scientific checkpoint implementation/library identity differs')
            runtime=runtime_identity(old['config']);index.runtime=runtime
            snapshot=index.snapshot.refresh(verify_all=True)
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
                    if 'source_identities' in context:
                        from .catalogue import training_plan
                        plan=training_plan(index.nodes[key]['task'],index.nodes[key]['seed'],old['config'])
                        from _shared.common import identity as original_identity
                        from _shared.inputs import source_identities
                        if source_identities(plan)!=context['source_identities']:
                            raise ValueError('Scientific preparation inputs changed: '+key)
                        histories=[before];ancestor=certificate(old) if parent else None
                        while ancestor:
                            histories.extend((ancestor['producer_source'],ancestor['target_source']))
                            binding=ancestor.get('parent');ancestor=read(binding['manifest']) if binding else None
                        implementations={original_identity({p:d for p,d in source.items()
                            if p.startswith(('omiclass/','full_runs/_shared/'))}) for source in histories}
                        matching=[impl for impl in implementations if original_identity(dict(task=plan['definition'],
                            seed=plan['seed'],inputs=context['source_identities'],implementation=impl))==context['identity']]
                        if len(matching)!=1:raise ValueError('Historical preparation implementation/task is not certified: '+key)
                        prepared_contexts[str(Path(record['result']['context']).resolve())]=dict(
                            sha256=record['result']['sha256'],identity=context['identity'],seed=plan['seed'],
                            task=index.nodes[key]['task'],
                            task_identity=original_identity(plan['definition']),source_identities=context['source_identities'],
                            producer_implementation=matching[0])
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
                # Prior selection changes can archive stages outside today's DAG.
                # Their verified files and original producer identities remain bound.
                for key,digest in ancestor['completed'].items():
                    if key not in index.nodes:
                        completed[key]=digest
                        producers[key]=ancestor.get('completed_producers',{}).get(key,ancestor['producer_source_identity'])
            credits=copy.deepcopy(certificate(old).get('retry_credits',{})) if parent else {}
            credited=0
            if retry_input_errors:
                compatible={(row['task_identity'],row['seed']) for row in prepared_contexts.values()}
                for key,state in snapshot.states.items():
                    node=index.nodes[key]
                    if (node['stage'] not in {'classify','normalize','extract'} or state.get('status')!='failed' or
                        state.get('reason')!=INPUT_IDENTITY_ERROR or
                        state.get('source_identity')!=identity(before)):continue
                    from .catalogue import training_plan
                    from _shared.common import identity as original_identity
                    plan=training_plan(node['task'],node['seed'],old['config'])
                    if (original_identity(plan['definition']),node['seed']) not in compatible:continue
                    row=credits.setdefault(key,dict(credits=0,attempts={}))
                    history=[(p,read(p)) for p in (pool/'attempts'/identity(key)).glob('*.json')]
                    history=sorted(((p,r) for p,r in history if r.get('status')=='failed' and r.get('node')==key),
                        key=lambda item:item[1]['attempt'],reverse=True)
                    current_failures=snapshot.claims.get(key,{}).get('failures',0)
                    # Do not credit failures from before a historical manual
                    # counter reset or exceed the current cumulative counter.
                    for attempt,record in history[:current_failures]:
                        if row['credits']>=current_failures:break
                        if str(attempt) in row['attempts']:continue
                        log=pool/'allocations'/record['dispatcher']/(identity(key)+'-'+str(record['attempt'])+'.log')
                        if not log.is_file() or INPUT_IDENTITY_ERROR not in log.read_text():continue
                        for path in (attempt,log):
                            files[str(path)]=dict(generation=generation(path),sha256=index.verification.checksum(path))
                        row['attempts'][str(attempt)]=files[str(attempt)]['sha256'];row['credits']+=1;credited+=1
            retained = set(completed) & target_ids
            report=dict(valid=True,total_stages=len(target['nodes']),verified_completed=len(completed),
                retained_verified_completed=len(retained),archived_verified_completed=len(completed)-len(retained),
                source_total_stages=len(old['nodes']),
                remaining_stages=len(target['nodes'])-len(retained),verified_files=len(files),
                source_commit=git.commit,checkpoints_unchanged=True,scientific_work_executed=False,
                changed_source_files=sorted(changed),reconciled_allocations=len(active),
                verified_historical_preparations=len(prepared_contexts),input_identity_retry_credits=credited,
                preparation_compatibility=[{k:row[k] for k in ('task','seed','identity','producer_implementation')}
                    for row in prepared_contexts.values()])
            if selection is not None:report['benchmark_selection']=selection
            if not execute:return report
            from .verification_cache import Shared
            shared=Shared(target)
            for key in completed:
                if key not in target_ids:continue
                stamp,_,witnesses=index.verification.entries[key]
                shared.save(index.nodes[key],runtime,stamp,witnesses)
            doc=dict(format=FORMAT,producer_git=git.descriptor(),producer_source=before,
                producer_source_identity=identity(before),target_source=after,runtime=runtime,
                execution_identity=execution_identity(old),nodes_identity=identity(target['nodes']),
                config_identity=identity({k:v for k,v in target['config'].items() if k not in {'continuation','_config_path'}}),
                producer_plan=dict(path=str(Path(source_graph).resolve()),sha256=sha256(source_graph)),
                completed=completed,completed_producers=producers,files=files,report=report,
                prepared_contexts=prepared_contexts,retry_credits=credits)
            if selection is not None:doc['benchmark_selection']=selection
            if parent:doc['parent']=parent
            if reconciliation:doc['terminal_reconciliation']=reconciliation
            destination.mkdir(parents=True,exist_ok=False)
            atomic(destination/'continuation.json',doc)
            target['config']['continuation']=dict(manifest=str(destination/'continuation.json'),sha256=sha256(destination/'continuation.json'))
            target['identity']=identity({k:v for k,v in target.items() if k!='identity'})
            atomic(destination/'continued.plan.json',target)
            return dict(report,manifest=str(destination/'continued.plan.json'))
