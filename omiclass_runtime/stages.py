"""Independent stage workers around the existing scientific implementations."""
from contextlib import contextmanager
import copy
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time
import traceback
from uuid import uuid4

from .catalogue import bootstrap, training_plan
from .config import activate
from .io import atomic, identity, lock, read, sha256
from .signals import InterruptedRun, handling


def node_directory(config,node):
    return Path(config['roots']['results'])/'.execution'/config['run_tag']/identity(node['id'])


def initialize(config):
    """Create only explicitly configured new-run directories, never legacy trees."""
    root=Path(config['roots']['results'])
    with lock(root/'.initialization.lock'):
        marker=root/'.omiclass-runtime-v1.json'
        expected=dict(version=1,roots=config['roots'],fresh_cluster_runs=True)
        if marker.exists() and read(marker)!=expected:
            raise ValueError('Result root belongs to different directory configuration')
        if not marker.exists():
            existing=[p for p in root.iterdir() if p.name!='.initialization.lock']
            if existing:
                raise ValueError('Fresh portable result root must be empty before initialization')
            atomic(marker,expected)
        for name in ('intermediates','artifacts','cache','checkpoints','scratch','logs'):
            directory=Path(config['roots'][name]);directory.mkdir(parents=True,exist_ok=True)
            own=directory/'.omiclass-runtime-owner.json'
            binding=dict(results=str(root.resolve()),version=1)
            if own.exists() and read(own)!=binding:
                raise ValueError('Writable root is owned by another execution installation: '+name)
            if not own.exists():
                if any(p for p in directory.iterdir() if p.name!='.omiclass-runtime-owner.json'):
                    raise ValueError('New portable writable root must be empty: '+name)
                atomic(own,binding)


@contextmanager
def allocation(config,node,directory):
    from .resources import cpu_limit
    from .slurm import profile as resource_profile
    profile=resource_profile(config,node)
    cpus=(int(os.environ['OMICLASS_POOL_MAX_CPUS']) if os.environ.get('OMICLASS_PHASE_DIRECTORY')
          else cpu_limit(profile.get('cpus',1)))
    from omiclass.utils.scratch import validate_root
    scratch_parent=os.environ.get('OMICLASS_POOL_SCRATCH',config['roots']['scratch'])
    validate_root(scratch_parent)
    scratch=Path(tempfile.mkdtemp(prefix='omiclass-'+node['stage']+'-',dir=scratch_parent))
    required=int(float(profile.get('scratch_minimum_gib',0))*1024**3)
    if shutil.disk_usage(scratch).free<required:
        scratch.rmdir();raise ValueError('Insufficient configured local scratch reservation')
    logs=Path(config['roots']['logs'])/config['run_tag']/identity(node['id'])/uuid4().hex
    logs.mkdir(parents=True)
    bootstrap_provenance=os.environ.get('OMICLASS_CONTAINER_PROVENANCE_FILE')
    if bootstrap_provenance and Path(bootstrap_provenance).is_file():
        shutil.copyfile(bootstrap_provenance,logs/'container_provenance.json')
    checkpoint=Path(config['roots']['checkpoints'])/config['run_tag']/node['task']/str(node['seed'])/identity(node['key'])
    cache=Path(config['roots']['cache'])/config['run_tag']/node['task']/str(node['seed'])/node.get('lane','shared')
    values=dict(TMPDIR=str(scratch),JOBLIB_TEMP_FOLDER=str(scratch/'joblib'),
        OMICLASS_SCRATCH_ROOT=str(scratch),MPLCONFIGDIR=str(scratch/'matplotlib'),
        NUMBA_CACHE_DIR=str(scratch/'numba'),XDG_CACHE_HOME=str(scratch/'cache'),
        OMICLASS_CACHE_ROOT=str(cache),OMICLASS_CHECKPOINT_ROOT=str(checkpoint),
        OMICLASS_PROGRESS_FILE=str(logs/'progress.jsonl'),
        OMICLASS_RESOURCE_PATHS_FILE=str(directory/'resource_paths.json'),
        OMICLASS_REQUIRE_NORMALIZED='1' if node['stage'] in ('extract','predict-extract') else '',
        OMICLASS_ARTIFACT_PIN_FILE=str(directory/'artifact_dependencies.json'))
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        values[name]='1'
    if node['stage'] not in ('extract','predict-extract') or not node.get('requires_gpu'):
        values['CUDA_VISIBLE_DEVICES']=''
    values['OMICLASS_ALLOCATION_FILE']=str(scratch/'allocation.json')
    atomic(scratch/'allocation.json',dict(jobs=len(os.sched_getaffinity(0)) if os.environ.get('OMICLASS_PHASE_DIRECTORY') else cpus))
    if os.environ.get('OMICLASS_PHASE_DIRECTORY'):
        atomic(Path(os.environ['OMICLASS_PHASE_DIRECTORY'])/'phase-context.json',
               dict(allocation_file=str(scratch/'allocation.json')))
    old={k:os.environ.get(k) for k in values};os.environ.update(values);tempfile.tempdir=None
    started=time.monotonic();before=resource.getrusage(resource.RUSAGE_SELF)
    before_children=resource.getrusage(resource.RUSAGE_CHILDREN)
    atomic(directory/'lifecycle.json',dict(version=1,checkpoint=str(checkpoint),cache=str(cache),
        outputs=str(directory),logs=str(logs),policy=config['retention'],node=node['id']))
    atomic(directory/'resource_paths.json',dict(paths=[]))
    from .metrics import Meter
    meter=Meter(scratch).start()
    workers_stopped=False
    try:
        from .logging_context import bounded
        from .telemetry import shutdown_workers
        with bounded(logs,scratch,config['source_root']):
            try:
                yield cpus,scratch,logs
            finally:
                shutdown_workers()
                workers_stopped=True
    finally:
        from omiclass.utils.scratch import cleanup
        after=resource.getrusage(resource.RUSAGE_SELF)
        after_children=resource.getrusage(resource.RUSAGE_CHILDREN)
        sampled=meter.finish()
        atomic(directory/'measurements.json',dict(elapsed_seconds=time.monotonic()-started,
            process_cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
            worker_tree_cpu_seconds=(after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+
                after_children.ru_utime+after_children.ru_stime-before_children.ru_utime-before_children.ru_stime),
            process_high_water_rss_kib=after.ru_maxrss,cpus=cpus,
            slurm_job_id=os.environ.get('SLURM_JOB_ID'),slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),
            memory_scope='process high-water RSS plus separately sampled descendant RSS/PSS',sampled=sampled,
            image=os.environ.get('OMICLASS_IMAGE_ID')))
        if workers_stopped:cleanup(scratch)
        for key,val in old.items():
            if val is None:os.environ.pop(key,None)
            else:os.environ[key]=val
        tempfile.tempdir=None


def resolve_job(plan,descriptor):
    from .graph import job_identity
    job=next(j for j in plan['jobs'] if j['id']==descriptor['id'])
    if job_identity(job)!=descriptor['signature']:
        raise ValueError('Catalogue scientific configuration changed since planning')
    return copy.deepcopy(job)


def prepared(plan):
    from .stage_adoption import prepared as adopted_preparation
    adopted=adopted_preparation(plan,materialize=True)
    if adopted is not None:
        from _shared.inputs import source_identities
        return source_identities(plan),adopted
    from _shared.inputs import source_identities,prepare_shared
    sources=source_identities(plan)
    missing=[p for p,v in sources.items() if v.get('absent')]
    if missing:raise ValueError('Missing required inputs: '+', '.join(missing))
    return sources,prepare_shared(plan,sources)


def encoder_input(plan,job):
    from .stage_adoption import rebind_job
    job=rebind_job(plan,job)
    from _shared.catalogue import validate_schema
    from omiclass.foundation.runner import _resolve_paths,_metadata,_split
    from omiclass.foundation import extraction
    cfg=_resolve_paths(validate_schema(job))
    cfg.foundation.seed_policy='runtime_v1';cfg.foundation.extraction_seed=cfg.runtime.random_state
    if job['model'].startswith('cellfm'):cfg.cellfm.random_state=cfg.runtime.random_state
    counts=extraction.read_expression(job['expression'],protocol=extraction.input_identifier_protocol(cfg))
    metadata=_metadata(cfg);_split(counts,metadata,cfg)
    return counts,cfg,metadata


def _classify(config,node,plan,job,directory,cpus):
    from _shared.common import atomic as native_atomic
    from _shared.catalogue import remap
    from _shared.inputs import source_identities
    from _shared import worker
    from _shared.verification import verify_receipt
    from model_runner import complete_receipt,verify_training
    from omiclass.train.execution import source_identity
    from .provenance import source_inventory
    from .products import installed
    sources,context=prepared(plan)
    from .stage_adoption import rebind_job
    job=rebind_job(plan,job)
    fingerprint=identity(dict(plan=plan['identity'],job=job,sources=sources,
                              implementation=source_identity(),
                              orchestration=identity(source_inventory(config['source_root'])),
                              producer_ids=config['producer_ids']))
    output=Path(plan['seed_root'])/job['lane']/job['id'];output.mkdir(parents=True,exist_ok=True)
    state=output/'state.json'
    if state.is_file():
        previous=read(state)
        valid,reason=verify_receipt(previous,fingerprint)
        if valid:return dict(receipt=str(state),sha256=sha256(state))
        if previous.get('status')=='complete':
            raise ValueError('Completed configuration changed; use a new run tag: '+str(reason))
        if previous.get('fingerprint')==fingerprint and previous.get('attempt'):
            attempt=Path(previous['attempt'])
            if (attempt/'worker_result.json').is_file():
                try:
                    receipt=complete_receipt(attempt,job,fingerprint,context['split'])
                    native_atomic(state,receipt)
                    return dict(receipt=str(state),sha256=sha256(state))
                except (ValueError,OSError,KeyError,TypeError):
                    pass  # Preserve the uncertified attempt; create a fresh one.
    numbers=[int(p.name.split('_')[-1]) for p in output.glob('attempt_*') if p.is_dir() and p.name.split('_')[-1].isdigit()]
    attempt=output/f'attempt_{max(numbers,default=0)+1:04d}';attempt.mkdir()
    job=remap(job,{str(output/'ATTEMPT'):str(attempt)})
    job['kwargs']['runtime']['n_jobs']=cpus
    request=dict(plan={k:plan[k] for k in ('definition','shared','seed')},job=job,
                 attempt=str(attempt),fingerprint=fingerprint)
    request['plan']['jobs']=[job]
    native_atomic(attempt/'request.json',request)
    native_atomic(state,dict(status='running',fingerprint=fingerprint,attempt=str(attempt)))
    old=worker.verify_training;worker.verify_training=verify_training
    backend='cellfm' if job.get('model','').startswith('cellfm') else job.get('model')
    pin=os.environ.get('OMICLASS_ARTIFACT_PIN_FILE')
    os.environ['OMICLASS_ARTIFACT_PIN_FILE']=str(attempt/'artifact_dependencies.json')
    try:
        from .prediction import recoverable_predictions
        with recoverable_predictions(directory), installed(consumer=True,producer_id=config['producer_ids'].get(backend)):
            worker.execute(request)
        if source_identities(plan)!=sources:
            raise ValueError('Input identities changed during fitting')
        native_atomic(state,complete_receipt(attempt,job,fingerprint,context['split']))
    except BaseException as exc:
        native_atomic(state,dict(status='interrupted' if isinstance(exc,InterruptedRun) else 'failed',
            fingerprint=fingerprint,attempt=str(attempt),reason=str(exc)))
        raise
    finally:
        worker.verify_training=old
        if pin is None:os.environ.pop('OMICLASS_ARTIFACT_PIN_FILE',None)
        else:os.environ['OMICLASS_ARTIFACT_PIN_FILE']=pin
    return dict(receipt=str(state),sha256=sha256(state))


def _prediction(config,node,directory):
    from _shared.third_cohort import build_prediction_plan,execute_prediction
    from .products import installed
    from .prediction import extraction_phase,recoverable_predictions,prepare_attempt
    plan=build_prediction_plan(node['task'],node['seed'],1,run_tag=config['run_tag'])
    job=next(j for j in plan['jobs'] if j['id']==node['key'])
    if job['status']!='planned_prediction':
        raise ValueError('Prediction dependency/compatibility: '+'; '.join(job['reasons']))
    if node['stage']!='predict':
        return extraction_phase(config,node,job,directory)
    prepare_attempt(job)
    backend=node['source_job']['model'];backend='cellfm' if backend.startswith('cellfm') else backend
    with recoverable_predictions(directory):
        with installed(consumer=True,producer_id=config['producer_ids'].get(backend)):
            receipt=execute_prediction(job)
    path=Path(job['output'])/'prediction_receipt.json'
    return dict(receipt=str(path),sha256=sha256(path),evaluated_models=receipt['evaluated_models'])


def execute(config,node,directory,cpus):
    if node['stage']=='core':
        from .standalone import execute as standalone_execute
        return standalone_execute(config,node,directory,cpus)
    if node['stage'].startswith('predict'):
        return _prediction(config,node,directory)
    plan=training_plan(node['task'],node['seed'],config)
    if node['stage']=='prepare':
        sources,context=prepared(plan)
        return dict(context=str(Path(plan['shared'])/'context.json'),
                    sha256=sha256(Path(plan['shared'])/'context.json'))
    if node['stage']=='compare':
        from model_runner import comparisons
        from _shared.verification import verify_receipt
        jobs=[j for j in plan['jobs'] if j['id'] in node['configuration_ids']]
        if {j['id'] for j in jobs}!=set(node['configuration_ids']):
            raise ValueError('Comparison configurations changed; prepare a current benchmark plan')
        completed=[];adopted_receipts={}
        from .stage_adoption import classification,resolver
        for j in jobs:
            adopted=classification(plan,j)
            if adopted is not None:
                completed.append(j['id']);adopted_receipts[j['id']]=adopted['receipt'];continue
            path=Path(plan['seed_root'])/j['lane']/j['id']/'state.json'
            if path.is_file():
                receipt=read(path)
                if verify_receipt(receipt,receipt.get('fingerprint'))[0]:completed.append(j['id'])
        result=comparisons(dict(plan,jobs=jobs),node['lane'],set(completed),
                           receipt_paths=adopted_receipts,resolve=resolver().resolve if resolver() else None,
                           primary_only=node.get('benchmark_primary',False))[node['key']]
        if result['status']!='complete':raise ValueError('Comparison requires all original classifier families')
        return result
    job=resolve_job(plan,node['job'])
    from _shared.compatibility import availability
    blocked,_=availability(plan)
    if job['id'] in blocked:raise ValueError(blocked[job['id']])
    if node['stage']=='classify':
        return _classify(config,node,plan,job,directory,cpus)
    prepared(plan)
    from .products import installed,normalize
    from omiclass.foundation import extraction
    counts,cfg,metadata=encoder_input(plan,job)
    products=[]
    if node['stage']=='normalize':
        products.append(normalize(counts,cfg,metadata))
    elif node['stage']=='extract':
        with installed(producer_id=config['producer_ids'].get(node['backend']),index=products):
            extraction.extract(counts,cfg,directory/('extraction-'+uuid4().hex),metadata)
    else:raise ValueError('Unsupported stage: '+node['stage'])
    # Frozen external CLL evaluation uses its original combined cohort procedure.
    if job.get('external'):
        from _shared.inputs import prepare_external_foundation
        from omiclass.foundation.runner import _metadata
        expr,meta=prepare_external_foundation(plan,job['model'])
        external=cfg.model_copy(deep=True);external.project.meta_path=Path(meta)
        if job['model']=='bulkrnabert':external.bulkrnabert.tpm_input_path=Path(expr)
        values=extraction.read_expression(expr,protocol=extraction.input_identifier_protocol(external))
        labels=_metadata(external) if external.foundation.correction!='none' else None
        if node['stage']=='normalize':products.append(normalize(values,external,labels))
        else:
            with installed(producer_id=config['producer_ids'].get(node['backend']),index=products):
                extraction.extract(values,external,directory/('external-'+uuid4().hex),labels)
    return dict(products=products)


def run_node(graph,node_id,*,allow_blocked=False):
    config=copy.deepcopy(graph['config'])
    if os.environ.get('OMICLASS_SOURCE_ROOT'):config['source_root']=os.environ['OMICLASS_SOURCE_ROOT']
    node=next(n for n in graph['nodes'] if n['id']==node_id)
    if node['availability']=='blocked' and not allow_blocked:
        raise ValueError('Scientifically blocked: '+'; '.join(node['reasons']))
    with activate(config):
        bootstrap(config)
        from .provenance import source_inventory,runtime_identity
        if graph.get('source_manifest') and source_inventory(config['source_root'])!=graph['source_manifest']:
            raise ValueError('Runtime source changed since planning; generate a new plan from the intended revision')
        if config.get('continuation'):
            from .pool_queue import complete
            if complete(graph,node):return read(node_directory(config,node)/'state.json')
        if config.get('recovery'):
            from .stage_adoption import guard,record as adopted_record
            guard(graph,inputs_only=True)
            adopted=adopted_record(graph,node)
            if adopted is not None:return adopted
        if node.get('consume_only'):
            from .status import verify_result
            state=node_directory(config,node)/'state.json'
            if not state.is_file() or read(state).get('status')!='complete':
                raise ValueError('Prediction-only source stage is not complete: '+node['id'])
            record=read(state)
            if not verify_result(config,node,record.get('result',{})):
                raise ValueError('Prediction-only source certification failed: '+node['id'])
            return record
        initialize(config)
        directory=node_directory(config,node);directory.mkdir(parents=True,exist_ok=True)
        # Lifecycle reader lock includes the entire worker, so cleanup cannot race
        # any native/joblib/R reader. Configuration ownership is independent.
        lifecycle=(Path(config['roots']['results'])/'.lifecycle.lock').open('a+b')
        import fcntl
        fcntl.flock(lifecycle,fcntl.LOCK_SH)
        try:
            with lock(directory/'execution.lock',blocking=False):
                for dependency in node['dependencies']:
                    parent=next(n for n in graph['nodes'] if n['id']==dependency)
                    state=node_directory(config,parent)/'state.json'
                    from .pool_queue import complete
                    dependency_complete=(complete(graph,parent) if config.get('recovery') or config.get('continuation') else
                                         state.is_file() and read(state).get('status')=='complete')
                    if not dependency_complete:
                        atomic(directory/'state.json',dict(version=1,node=node['id'],status='blocked',
                            reason='Unfinished upstream dependency: '+dependency,graph_identity=graph['identity']))
                        raise ValueError('Unfinished upstream dependency: '+dependency)
                state=directory/'state.json';previous=read(state) if state.exists() else {}
                attempt=int(previous.get('attempt_number',0))+1
                record=dict(version=1,node=node['id'],status='running',attempt_number=attempt,
                    node_identity=identity(node),source_identity=identity(graph.get('source_manifest',{})),
                    runtime_identity=runtime_identity(config),
                    graph_identity=graph['identity'],started_at=time.time(),pid=os.getpid(),
                    hostname=__import__('socket').gethostname(),slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                    slurm_array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),
                    slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'))
                atomic(state,record)
                try:
                    with allocation(config,node,directory) as (cpus,scratch,logs),handling():
                        from .stage_adoption import executing
                        with executing(node):result=execute(config,node,directory,cpus)
                    record.update(status='complete',finished_at=time.time(),result=result)
                except BaseException as exc:
                    record.update(status='interrupted' if isinstance(exc,InterruptedRun) else 'failed',
                                  finished_at=time.time(),reason=str(exc),traceback=traceback.format_exc())
                    atomic(state,record)
                    raise
                atomic(state,record)
                return record
        finally:
            lifecycle.close()
