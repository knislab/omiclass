"""Sequential, restartable experiment launcher around the existing Omiclass API."""
import argparse
import copy
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from .catalogue import build_plan, remap, validate_schema, api_kwargs
from .common import HOME, REPO, atomic, identity, implementation_identity, lock, now, owned, read, sha256, versions
from .verification import inventory, verify_receipt, verify_training

sys.path.insert(0,str(REPO))


def fingerprints(plan, sources, implementation):
    return {job['id']:identity(dict(plan=plan['identity'],sources=sources,
        implementation=implementation,configuration=job['id'])) for job in plan['jobs']}


def state_path(plan, job):
    return Path(plan['seed_root'])/job['lane']/job['id']/'state.json'


def status(plan, expected_fingerprints, *, verify=True, errors=None, blocked=None):
    completed,failed,missing,invalid=[],[],[],[]
    blocked = blocked or {}
    errors=list(errors or [])
    for job in plan['jobs']:
        if job['id'] in blocked:
            continue
        path=state_path(plan,job)
        try:
            receipt=read(path) if path.is_file() else {}
        except (ValueError,OSError) as exc:
            receipt={}
            invalid.append(dict(id=job['id'],reason='Unreadable state: '+str(exc)))
        valid,reason=verify_receipt(receipt,expected_fingerprints[job['id']],hash_files=verify)
        if valid:
            completed.append(job['id'])
        elif receipt.get('status')=='failed' and receipt.get('fingerprint')==expected_fingerprints[job['id']]:
            failed.append(dict(id=job['id'],reason=receipt.get('reason','Worker failed')))
        else:
            missing.append(job['id'])
            if receipt:
                invalid.append(dict(id=job['id'],reason=reason))
    completed_set=set(completed)
    shared_verified=False
    if verify:
        try:
            context=read(Path(plan['shared'])/'context.json')
            if not context.get('prepared_hashes'):
                raise ValueError('Shared input checksums are missing')
            for path,digest in context['prepared_hashes'].items():
                if not Path(path).is_file() or sha256(path)!=digest:
                    raise ValueError(f'Shared input/split changed: {path}')
            shared_verified=True
        except (ValueError,OSError,KeyError) as exc:
            errors.append(str(exc))
    lane_complete={lane:verify and shared_verified and not errors and set(ids).issubset(completed_set)
                   for lane,ids in plan['expected'].items()}
    runnable={lane:[key for key in ids if key not in blocked] for lane,ids in plan['expected'].items()}
    runnable_complete={lane:verify and shared_verified and not errors and set(ids).issubset(completed_set)
                       for lane,ids in runnable.items()}
    from .catalogue import benchmark_scope
    primary={lane:[key for key in ids if benchmark_scope(plan['task'],key)=='primary']
             for lane,ids in plan['expected'].items()}
    primary_complete={lane:verify and shared_verified and not errors and set(ids).issubset(completed_set)
                      for lane,ids in primary.items()}
    return dict(schema_version=1,task=plan['task'],seed=plan['seed'],updated_at=now(),
        expected_configurations=plan['expected'],completed_configurations=completed,
        failed_configurations=failed,missing_configurations=missing,invalid_records=invalid,
        blocked_configurations=[dict(id=key,reason=value) for key,value in blocked.items()],
        runnable_configurations=runnable,
        cpu_runnable_complete=runnable_complete['cpu'],gpu_runnable_complete=runnable_complete['gpu'],
        runnable_subset_complete=all(runnable_complete.values()) and not errors,
        cpu_complete=lane_complete['cpu'],gpu_complete=lane_complete['gpu'],
        cpu_primary_complete=primary_complete['cpu'],gpu_primary_complete=primary_complete['gpu'],
        primary_expected_configurations=primary,
        entire_seed_complete=all(lane_complete.values()) and not errors,
        artifacts_fully_reverified=verify,shared_inputs_verified=shared_verified,
        exclusions=plan['exclusions'],runner_errors=errors)


def update_status(plan, expected_fingerprints, *, verify=True, errors=None, blocked=None):
    with lock(Path(plan['seed_root'])/'.status.lock'):
        result=status(plan,expected_fingerprints,verify=verify,errors=errors,blocked=blocked)
        atomic(Path(plan['seed_root'])/'status.json',result)
        return result


def complete_receipt(attempt, job, fingerprint, split):
    result=read(attempt/'worker_result.json')
    if result.get('status')!='complete':
        raise ValueError('Worker did not certify completion')
    certified=result.get('certified_artifacts',{})
    if len(certified)<5:
        raise ValueError('Worker did not bind its completion to artifact checksums')
    for relative,digest in certified.items():
        from .verification import safe_file
        if sha256(safe_file(attempt,relative,nonempty=False))!=digest:
            raise ValueError(f'Worker-certified artifact changed: {relative}')
    verification=verify_training(result['out_dir'],job,split,result['verification']['models'])
    if job['external']:
        external=result.get('external') or {}
        if external.get('predicted')!=job['external']['expected_samples'] or external.get('scored')!=job['external']['expected_labelled'] or external.get('fit') is not False:
            raise ValueError('Required frozen external evaluation is incomplete')
        if job['kind']=='core' and job.get('classifiers'):
            if set(external.get('evaluated_models',[]))!=set(verification['models']):
                raise ValueError('External comparison did not evaluate every native classifier candidate')
    receipt=dict(status='complete',fingerprint=fingerprint,attempt=str(attempt),
        completed_at=now(),worker_result_sha256=sha256(attempt/'worker_result.json'),
        artifacts=inventory(attempt),verification=verification,n_jobs=job['kwargs']['runtime']['n_jobs'])
    valid,reason=verify_receipt(receipt,fingerprint)
    if not valid:
        raise ValueError(reason)
    return receipt


def launch(plan, job, fingerprint, context, lane_lock):
    directory=owned(Path(plan['seed_root'])/job['lane']/job['id'])
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'state.json'
    previous=read(path) if path.is_file() else {}
    valid,_=verify_receipt(previous,fingerprint)
    if valid:
        print('verified; reusing',job['id'],flush=True)
        return True
    # Recover a worker that completed after its launcher was interrupted.
    if previous.get('status') in {'running','failed'} and previous.get('fingerprint')==fingerprint and previous.get('attempt'):
        attempt=owned(previous['attempt'])
        if (attempt/'worker_result.json').is_file() and read(attempt/'request.json').get('fingerprint')==fingerprint:
            try:
                receipt=complete_receipt(attempt,job,fingerprint,context['split'])
                atomic(path,receipt)
                print('recovered verified completion',job['id'],flush=True)
                return True
            except (OSError,ValueError,KeyError,TypeError):
                pass
    numbers=[int(p.name.split('_')[1]) for p in directory.glob('attempt_*')
             if p.is_dir() and p.name.split('_')[-1].isdigit()]
    attempt=directory/f'attempt_{max(numbers,default=0)+1:04d}'
    attempt.mkdir()
    resolved=copy.deepcopy(job)
    placeholder=str(Path(plan['seed_root'])/job['lane']/job['id']/'ATTEMPT')
    resolved=remap(resolved,{placeholder:str(attempt)})
    worker_plan={key:plan[key] for key in ['definition','shared','seed']}
    worker_plan['jobs']=[resolved]
    request=dict(plan=worker_plan,job=resolved,attempt=str(attempt),fingerprint=fingerprint)
    atomic(attempt/'request.json',request)
    atomic(path,dict(status='running',fingerprint=fingerprint,attempt=str(attempt),started_at=now()))
    runtime=attempt/'runtime'
    runtime.mkdir()
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(REPO),
             TMPDIR=str(runtime),MPLCONFIGDIR=str(runtime/'matplotlib'),XDG_CACHE_HOME=str(runtime/'cache'),
             NUMBA_CACHE_DIR=str(runtime/'numba'),JAX_COMPILATION_CACHE_DIR=str(runtime/'jax'),
             XLA_PYTHON_CLIENT_PREALLOCATE='false')
    if job['lane']=='cpu':
        env['CUDA_VISIBLE_DEVICES']=''
    try:
        print('running',job['id'],flush=True)
        with (attempt/'run.log').open('x') as log:
            process=subprocess.run([sys.executable,'-B',str(HOME/'_shared/worker.py'),str(attempt/'request.json')],
                cwd=attempt,env=env,stdout=log,stderr=subprocess.STDOUT,
                # The worker retains this lock if the parent is killed. A
                # restart cannot duplicate a still-running experiment.
                pass_fds=(lane_lock.fileno(),))
        if process.returncode:
            failure=read(attempt/'failure.json') if (attempt/'failure.json').is_file() else {}
            raise RuntimeError(failure.get('reason',f'Worker exit code {process.returncode}; see {attempt}/run.log'))
        receipt=complete_receipt(attempt,resolved,fingerprint,context['split'])
        atomic(path,receipt)
        return True
    except Exception as exc:
        atomic(path,dict(status='failed',fingerprint=fingerprint,attempt=str(attempt),
                         failed_at=now(),reason=str(exc),exception=type(exc).__name__))
        print('failed',job['id'],str(exc),file=sys.stderr,flush=True)
        return False


def dry_run(plan, lane, schema=False):
    if plan.get('mode')=='prediction_only':
        from types import SimpleNamespace
        from third_cohort_runner import run_plan
        return run_plan(plan,lane,SimpleNamespace(dry_run=True,status=False,validate_schema=schema))
    from .compatibility import availability
    blocked,evidence=availability(plan)
    calls=[]
    errors=[]
    for job in plan['jobs']:
        if job['lane']!=lane:
            continue
        if schema:
            try:
                validate_schema(job)
            except Exception as exc:
                errors.append(dict(id=job['id'],reason=str(exc)))
        sequence=[dict(function='omiclass.config.loaders.freeze_config',
                       directory=job['kwargs']['project']['out_dir'],configuration=job['kwargs']),
                  dict(function='api.run',expression=job['expression'],kwargs=api_kwargs(job))]
        if job['kwargs'].get('run_de') and job['kwargs']['de'].get('training_counts_path'):
            sequence.insert(0,dict(function='omiclass.train.preprocessing.load_training_counts',
                input=job['kwargs']['de']['training_counts_path'],
                scope='Native split training IDs only; each DE fit further subsets its training partition. Classifier expression remains normalized.'))
        if job.get('normalization_source'):
            sequence.insert(0,dict(function=('omiclass.batch.reference_pipeline.read_expression'
                if job.get('normalization_input_scale') == 'log1p_tpm' else
                'omiclass.data.processor.DataProcessor.normalize_raw_counts'),
                input=job['normalization_source'],output=job['expression'],scale='log1p_tpm',
                reference_fit=False,training_ids='exact shared split.train_index; fit references inside native estimator partitions'))
        if job['external']:
            if lane=='gpu':
                sequence.append(dict(function='api.predict',expression='shared/external_counts.csv or external_bert.csv',
                    model_dir='actual api.run result.out_dir',output_dir='ATTEMPT/external',
                    metadata=job['external']['metadata']))
                sequence.append(dict(function='omiclass.eval.holdout._metrics',
                    scope='113 known DKFZ labels after frozen prediction; no fitting'))
            elif job.get('normalization_source'):
                sequence += [dict(function='_shared.references.external_prediction',
                    expression=job['external']['core_tpm'],
                    scope='Frozen native selected estimator owns its reference; external-only log1p TPM, no refitting or limma re-correction')]
            else:
                sequence += [dict(function='omiclass.utils.pipeline.maybe_log1p_expression',expression=job['external']['core_tpm']),
                    dict(function='omiclass.pipeline.steps.rebatch_step.RebatchCorrectionStep.run',
                         scope='original full-reference-plus-DKFZ transductive replay'),
                    dict(function='omiclass.eval.holdout.evaluate_holdout',scope='training-CV-selected frozen model, 113 known labels')]
        calls.append(dict(id=job['id'],calls=sequence,source_profile=job['profile'],
            classifiers=job.get('classifiers'),status='blocked' if job['id'] in blocked else 'runnable',
            reason=blocked.get(job['id'])))
    output=dict(task=plan['task'],lane=lane,seed=plan['seed'],identity=plan['identity'],
        required_experiments=len(calls),training_api_calls=len(calls),
        classification_configurations=sum(len(job.get('classifiers', [None])) for job in plan['jobs'] if job['lane']==lane),
        runnable_training_api_calls=sum(item['status']=='runnable' for item in calls),
        blocked_configurations=[dict(id=key,reason=value) for key,value in blocked.items() if key in plan['expected'][lane]],
        compatibility_evidence=evidence,
        prediction_api_calls=len(calls) if lane=='gpu' and plan['definition']['protocol']=='frozen_external' else 0,
        expected=plan['expected'],seed_root=plan['seed_root'],
        split=plan['definition']['split'],exclusions=plan['exclusions'],
        seed_exceptions=plan['seed_exceptions'],cache_policy=plan['cache_policy'],
        schema_validation='passed' if schema and not errors else 'failed' if errors else 'not requested; use --validate-schema',
        schema_errors=errors,configurations=calls)
    supplementary=int(plan['task']=='cll/internal' and lane=='cpu' and any(
        j['id'] in ('expression__none','expression__none__omiclass') and 'omiclass' in j.get('classifiers',[])
        for j in plan['jobs']))
    output.update(primary_classification_configurations=output['classification_configurations']-supplementary,
        supplementary_classification_configurations=supplementary)
    print(json.dumps(output,indent=2,ensure_ascii=False))
    return 1 if errors else 0


def main(task, lane, argv=None):
    parser=argparse.ArgumentParser(description='Run all applicable '+lane+' configurations for '+task)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--n-jobs',type=int,required=True)
    parser.add_argument('--dry-run',action='store_true',help='Print every planned API call; do not create files or train')
    parser.add_argument('--validate-schema',action='store_true',help='Validate dry-run calls using this worktree API (requires core dependencies)')
    parser.add_argument('--settings',type=Path,help='JSON with path_replacements only; scientific parameters remain frozen')
    parser.add_argument('--run-tag',help='Optional new results namespace; preserves earlier attempts with different inputs')
    parser.add_argument('--status',action='store_true',help='Reverify completion and update status without starting experiments')
    parser.add_argument('--runnable-only',action='store_true',
        help='Exit successfully when this lane\'s runnable subset is complete; retain every blocked requirement')
    args=parser.parse_args(argv)
    plan=None
    expected=None
    blocked={}
    try:
        plan=build_plan(task,args.seed,args.n_jobs,settings=args.settings,run_tag=args.run_tag)
        if plan.get('mode')=='prediction_only':
            from third_cohort_runner import run_plan
            args.scratch_root=Path('/tmp')
            return run_plan(plan,lane,args)
        if args.dry_run:
            return dry_run(plan,lane,args.validate_schema)
        root=owned(plan['seed_root'])
        root.mkdir(parents=True,exist_ok=True)
        runtime=root/'runtime'/lane
        runtime.mkdir(parents=True,exist_ok=True)
        for name,path in [('TMPDIR',runtime),('MPLCONFIGDIR',runtime/'matplotlib'),
                          ('XDG_CACHE_HOME',runtime/'cache'),('NUMBA_CACHE_DIR',runtime/'numba')]:
            os.environ[name]=str(path)
        os.environ['PYTHONDONTWRITEBYTECODE']='1'
        os.environ.setdefault('MPLBACKEND','Agg')
        # Recovered ALS/IBD wrappers select R from the same scientific Python
        # environment. Apply that setup to this process/its children only.
        r_home=Path(sys.base_prefix)/'lib/R'
        if r_home.is_dir():
            os.environ.setdefault('R_HOME',str(r_home))
            for name in ['R_LIBS','R_LIBS_USER','R_LIBS_SITE']:
                os.environ.setdefault(name,str(Path(os.environ['R_HOME'])/'library'))
            os.environ.setdefault('R_ENVIRON_USER','/dev/null')
            os.environ.setdefault('R_PROFILE_USER','/dev/null')
        from .inputs import source_identities,prepare_shared
        from .compatibility import availability
        with lock(root/('.'+lane+'.lock'),blocking=False) as lane_lock:
            sources=source_identities(plan)
            implementation=implementation_identity()
            expected=fingerprints(plan,sources,implementation)
            blocked,evidence=availability(plan)
            if args.status:
                report=update_status(plan,expected,verify=True,blocked=blocked)
                print(json.dumps(report,indent=2))
                return 0 if report[lane+('_runnable_complete' if args.runnable_only else '_complete')] else 1
            recorded_plan=copy.deepcopy(plan)
            recorded_plan['availability']=dict(blocked=blocked,evidence=evidence)
            atomic(root/'plan.json',recorded_plan)
            atomic(root/(lane+'_provenance.json'),dict(implementation=implementation,input_identities=sources,
                versions=versions(),python=sys.executable,started_at=now(),n_jobs=args.n_jobs,
                r_environment={k:os.environ.get(k) for k in ['R_HOME','R_LIBS','R_LIBS_USER','R_LIBS_SITE']}))
            context=prepare_shared(plan,sources) if any(j['lane']==lane and j['id'] not in blocked for j in plan['jobs']) else {}
            outcomes=[]
            for job in plan['jobs']:
                if job['lane']==lane:
                    if job['id'] in blocked:
                        atomic(state_path(plan,job),dict(status='blocked',fingerprint=expected[job['id']],
                            reason=blocked[job['id']],checked_at=now()))
                        print('blocked',job['id'],blocked[job['id']],flush=True)
                        continue
                    outcomes.append(launch(plan,job,expected[job['id']],context,lane_lock))
                    update_status(plan,expected,verify=False,blocked=blocked)
            # No completion certificate is issued if an input or implementation
            # changed while the lane was running.
            errors=[]
            if source_identities(plan)!=sources or implementation_identity()!=implementation:
                errors.append('Inputs or implementation changed during execution; seed is not certified complete')
            report=update_status(plan,expected,verify=True,errors=errors,blocked=blocked)
            atomic(root/(lane+'_summary.json'),dict(lane=lane,seed=args.seed,
                expected=plan['expected'][lane],complete=report[lane+'_complete'] and not errors,
                runnable_subset_complete=report[lane+'_runnable_complete'] and not errors,
                blocked=[x for x in report['blocked_configurations'] if x['id'] in plan['expected'][lane]],
                failed=[x for x in report['failed_configurations'] if x['id'] in plan['expected'][lane]],
                missing=[x for x in report['missing_configurations'] if x in plan['expected'][lane]],
                errors=errors,updated_at=now()))
            print(f'{lane.upper()} complete: {report[lane+"_complete"] and not errors}; '
                  f'runnable lane subset complete: {report[lane+"_runnable_complete"] and not errors}; '
                  f'entire seed complete: {report["entire_seed_complete"]}; status: {root}/status.json')
            completion=lane+('_runnable_complete' if args.runnable_only else '_complete')
            return 0 if all(outcomes) and report[completion] and not errors else 1
    except Exception as exc:
        print(f'{task}/{lane}: {type(exc).__name__}: {exc}',file=sys.stderr)
        if plan and not args.dry_run:
            root=owned(plan['seed_root'])
            atomic(root/(lane+'_failure.json'),dict(status='failed',reason=str(exc),updated_at=now()))
            atomic(root/(lane+'_summary.json'),dict(lane=lane,seed=args.seed,complete=False,
                expected=plan['expected'][lane],errors=[str(exc)],updated_at=now()))
            if expected:
                update_status(plan,expected,verify=True,errors=[str(exc)],blocked=blocked)
        return 1
