#!/usr/bin/env python3
"""Run independent configuration/classifier tasks within one named dataset.

The legacy engine and scientific implementations stay unchanged, so an already
running legacy invocation retains its implementation identity.
"""
import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.dont_write_bytecode = True

from _shared.catalogue import build_plan as grouped_plan, remap
from _shared.common import (HOME, REPO, atomic, identity, implementation_identity,
                           lock, now, owned, read, sha256, versions)
from _shared import runner as legacy
from _shared.verification import (inventory, verify_receipt, verify_training as legacy_verify,
                                  require, safe_file, table)

THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS')


def operational_environment(env,attempt,runtime):
    bootstrap=runtime/'bootstrap';bootstrap.mkdir()
    (bootstrap/'sitecustomize.py').write_text(
        'import os\nif os.environ.get("OMICLASS_CPU_LOG_DIR"):\n'
        '    from full_runs.tools.cpu_job_runtime import install\n    install()\n')
    env.update(OMICLASS_CPU_LOG_DIR=str(attempt),OMICLASS_CPU_LOG_LOCK=str(runtime/'log.lock'),
        OMICLASS_ARTIFACT_ROOT=env.get('OMICLASS_ARTIFACT_ROOT',str(HOME/'artifacts_v1')),
        JOBLIB_TEMP_FOLDER=str(runtime/'joblib'),
        PYTHONPATH=os.pathsep.join([str(bootstrap),str(REPO),str(HOME)]))
    env.pop('OMICLASS_PROGRESS_FILE',None)
    return env


def build_plan(task, seed, n_jobs, *, within_task_jobs=1, source_run_tag=None, **options):
    # Task concurrency is separate from the existing internal runtime.n_jobs.
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError('--n-jobs must be -1 or a positive integer')
    plan = grouped_plan(task, seed, 1, **options)
    if plan.get('mode') == 'prediction_only':
        if source_run_tag is not None:
            from _shared.third_cohort import build_prediction_plan
            return build_prediction_plan(task,seed,n_jobs,source_run_tag=source_run_tag,**options)
        return plan
    if source_run_tag is not None:
        raise ValueError('--source-run-tag applies only to prediction tasks')
    jobs = []
    for group in plan['jobs']:
        for classifier in group['classifiers']:
            job = copy.deepcopy(group)
            job_id = (group['id'].removesuffix('__all_classifiers') + '__' + classifier)
            old = str(Path(plan['seed_root']) / group['lane'] / group['id'] / 'ATTEMPT')
            new = str(Path(plan['seed_root']) / group['lane'] / job_id / 'ATTEMPT')
            job = remap(job, {old: new})
            job.update(id=job_id, comparison_group=group['id'],
                       classifier=classifier, classifiers=[classifier])
            cfg = job['kwargs']
            cfg['runtime']['n_jobs'] = within_task_jobs
            cfg['project']['name'] += '__' + classifier
            if job['lane'] == 'cpu':
                cfg['classification']['classifiers'] = [classifier]
            else:
                cfg['foundation'].update(classifier=classifier, classifiers=[classifier])
            jobs.append(job)
    plan['jobs'] = jobs
    plan['expected'] = {lane: [j['id'] for j in jobs if j['lane'] == lane] for lane in ('cpu', 'gpu')}
    plan['cache_policy'] = ('Frozen extraction is shared across downstream representations and classifiers; '
                            'fitted transforms and models are reused only for identical permitted training partitions.')
    scientific_plan = copy.deepcopy({k: v for k, v in plan.items() if k != 'identity'})
    for job in scientific_plan['jobs']:
        job['kwargs']['runtime']['n_jobs'] = 1
    plan['identity'] = identity(scientific_plan)
    return plan


def verify_training(run, job, split, expected_models=None):
    # The legacy verifier assumes every core job includes the native Omiclass
    # suite. Standalone core classifier tasks use its existing non-foundation
    # artifact checks without imposing that unrelated native candidate suite.
    check = job
    if job['kind'] == 'core' and 'omiclass' not in job.get('classifiers', []):
        check = dict(job, kind='standalone')
    return legacy_verify(run, check, split, expected_models)


def implementation():
    result = implementation_identity()
    for name in ('model_runner.py', 'model_worker.py'):
        result['full_runs/' + name] = sha256(HOME / name)
    return result


def resume_actions(plan, lane, expected):
    """Read-only scheduling decision; verifies completed artifacts before reuse."""
    reused, pending = [], []
    for job in plan['jobs']:
        if job['lane'] != lane:
            continue
        path = legacy.state_path(plan, job)
        receipt = read(path) if path.is_file() else {}
        valid, reason = verify_receipt(receipt, expected[job['id']])
        if receipt.get('status') == 'complete' and not valid:
            raise ValueError('Completed task failed verification and was preserved: ' + job['id'] + ': ' + str(reason))
        (reused if valid else pending).append(job['id'])
    return dict(reused=reused, pending=pending)


def complete_receipt(attempt, job, fingerprint, split):
    result = read(attempt / 'worker_result.json')
    require(result.get('status') == 'complete', 'Worker did not certify completion')
    certified = result.get('certified_artifacts', {})
    require(len(certified) >= 5, 'Worker did not bind its completion to artifact checksums')
    for relative, digest in certified.items():
        require(sha256(safe_file(attempt, relative, nonempty=False)) == digest, 'Worker-certified artifact changed: ' + relative)
    verification = verify_training(result['out_dir'], job, split, result['verification']['models'])
    if job['external']:
        external = result.get('external') or {}
        require(external.get('predicted') == job['external']['expected_samples'] and
                external.get('scored') == job['external']['expected_labelled'] and
                external.get('fit') is False, 'Required frozen external evaluation is incomplete')
        if job['kind'] == 'core':
            require(set(external.get('evaluated_models', [])) == set(verification['models']),
                    'External comparison did not evaluate every native classifier candidate')
    receipt = dict(status='complete', fingerprint=fingerprint, attempt=str(attempt),
        completed_at=now(), worker_result_sha256=sha256(attempt / 'worker_result.json'),
        artifacts=inventory(attempt), verification=verification, n_jobs=result.get('n_jobs', 1))
    valid, reason = verify_receipt(receipt, fingerprint)
    require(valid, reason)
    return receipt


def launch(plan, job, fingerprint, context, lane_lock, extraction_key):
    directory = owned(Path(plan['seed_root']) / job['lane'] / job['id'])
    directory.mkdir(parents=True, exist_ok=True)
    state = legacy.state_path(plan, job)
    previous = read(state) if state.is_file() else {}
    valid, _ = verify_receipt(previous, fingerprint)
    if valid:
        print('verified; reusing', job['id'], flush=True)
        return True
    if previous.get('fingerprint') == fingerprint and previous.get('attempt'):
        attempt = owned(previous['attempt'])
        if (attempt / 'worker_result.json').is_file() and read(attempt / 'request.json').get('fingerprint') == fingerprint:
            try:
                atomic(state, complete_receipt(attempt, job, fingerprint, context['split']))
                print('recovered', job['id'], flush=True)
                return True
            except (OSError, ValueError, KeyError, TypeError):
                pass
    numbers = [int(p.name.split('_')[1]) for p in directory.glob('attempt_*')
               if p.is_dir() and p.name.split('_')[-1].isdigit()]
    attempt = directory / f'attempt_{max(numbers, default=0) + 1:04d}'
    attempt.mkdir()
    old = str(directory / 'ATTEMPT')
    resolved = remap(job, {old: str(attempt)})
    worker_plan = {key: plan[key] for key in ('definition', 'shared', 'seed')}
    worker_plan['jobs'] = [resolved]
    request = dict(plan=worker_plan, job=resolved, attempt=str(attempt), fingerprint=fingerprint,
                   extraction_cache_key=extraction_key, preextracted=job.get('_preextracted', False))
    atomic(attempt / 'request.json', request)
    atomic(state, dict(status='running', fingerprint=fingerprint, attempt=str(attempt), started_at=now()))
    runtime = Path(tempfile.mkdtemp(prefix='omiclass-worker-', dir=plan.get('_scratch_root', '/tmp')))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', PYTHONPATH=str(REPO),
        TMPDIR=str(runtime), MPLCONFIGDIR=str(runtime / 'matplotlib'), XDG_CACHE_HOME=str(runtime / 'cache'),
        NUMBA_CACHE_DIR=str(runtime / 'numba'), JAX_COMPILATION_CACHE_DIR=str(runtime / 'jax'),
        XLA_PYTHON_CLIENT_PREALLOCATE='false')
    env.update({name: '1' for name in THREAD_ENV})
    env.update(OMICLASS_SCRATCH_ROOT=str(runtime),
        OMICLASS_ARTIFACT_ROOT=os.environ.get('OMICLASS_ARTIFACT_ROOT',str(HOME/'artifacts_v1')),
        OMICLASS_ARTIFACT_PIN_FILE=str(attempt/'artifact_dependencies.json'),
        JOBLIB_TEMP_FOLDER=str(runtime/'joblib'),
        OMICLASS_CACHE_ROOT=str(Path(plan['shared']) / ('execution_cache_v2_' + job['lane'])),
        OMICLASS_CHECKPOINT_ROOT=str(directory / 'checkpoints_v2'),
        OMICLASS_PROGRESS_FILE=str(attempt / 'progress.jsonl'))
    operational_environment(env,attempt,runtime)
    if plan.get('_execution_compatibility'):
        env['OMICLASS_EXECUTION_COMPATIBILITY'] = plan['_execution_compatibility']
    if job.get('_allocation_file'):
        env['OMICLASS_ALLOCATION_FILE'] = job['_allocation_file']
    if job['lane'] == 'cpu' or job.get('_preextracted'):
        env['CUDA_VISIBLE_DEVICES'] = ''
    try:
        print('running', job['id'], flush=True)
        with (attempt / 'run.log').open('x') as log:
            process = subprocess.run([sys.executable, '-B', str(HOME / 'model_worker.py'), str(attempt / 'request.json')],
                cwd=attempt, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lane_lock.fileno(),))
        if process.returncode:
            failure = read(attempt / 'failure.json') if (attempt / 'failure.json').is_file() else {}
            raise RuntimeError(failure.get('reason', f'Worker exit {process.returncode}; see {attempt}/run.log'))
        atomic(state, complete_receipt(attempt, resolved, fingerprint, context['split']))
        return True
    except Exception as exc:
        atomic(state, dict(status='failed', fingerprint=fingerprint, attempt=str(attempt),
                           failed_at=now(), reason=str(exc), exception=type(exc).__name__))
        print('failed', job['id'], str(exc), file=sys.stderr, flush=True)
        return False
    finally:
        from omiclass.utils.scratch import cleanup
        cleanup(runtime)


def extraction_group(job):
    from _shared.catalogue import validate_schema
    from model_worker import extraction_configuration
    return identity(dict(expression=job['expression'], configuration=extraction_configuration(validate_schema(job))))


def extract_group(plan, job, group, lane_lock):
    """GPU-only producer. CPU classifier workers require these cached outputs."""
    directory = owned(Path(plan['seed_root']) / 'extraction_v2' / group / ('attempt_' + uuid4().hex))
    directory.mkdir(parents=True)
    request = dict(phase='extraction', plan={k: plan[k] for k in ('definition', 'shared', 'seed')},
                   job=job, attempt=str(directory))
    atomic(directory / 'request.json', request)
    runtime = Path(tempfile.mkdtemp(prefix='omiclass-extract-', dir=plan.get('_scratch_root', '/tmp')))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(REPO),
               PYTHONUNBUFFERED='1', TMPDIR=str(runtime), OMICLASS_SCRATCH_ROOT=str(runtime),
               MPLCONFIGDIR=str(runtime / 'matplotlib'), XDG_CACHE_HOME=str(runtime / 'cache'),
               OMICLASS_PROGRESS_FILE=str(directory / 'progress.jsonl'))
    env.update({name: '1' for name in THREAD_ENV})
    operational_environment(env,directory,runtime)
    if plan.get('_execution_compatibility'):
        env['OMICLASS_EXECUTION_COMPATIBILITY'] = plan['_execution_compatibility']
    try:
        with (directory / 'run.log').open('x') as log:
            process = subprocess.run([sys.executable, '-B', str(HOME / 'model_worker.py'), str(directory / 'request.json')],
                cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lane_lock.fileno(),))
        if process.returncode or not (directory / 'extraction_complete.json').is_file():
            raise RuntimeError('Frozen extraction failed; see ' + str(directory / 'run.log'))
    finally:
        from omiclass.utils.scratch import cleanup
        cleanup(runtime)


def run_jobs(plan, lane, expected, context, lane_lock, blocked, limit, implementation_id, sources,
             *, cpu_budget=None, within_task_jobs=1):
    if cpu_budget is not None:
        from _shared.execution_scheduler import schedule
        actions = resume_actions(plan, lane, expected)
        reused = set(actions['reused'])
        ready = []
        for job in plan['jobs']:
            if job['lane'] != lane:
                continue
            if job['id'] in reused:
                print('verified; reusing', job['id'], flush=True)
                continue
            if job['id'] in blocked:
                atomic(legacy.state_path(plan, job), dict(status='blocked', fingerprint=expected[job['id']],
                    reason=blocked[job['id']], checked_at=now()))
            else:
                ready.append(job)
        def start(job):
            cache_key = identity(dict(plan=plan['identity'], sources=sources,
                implementation=implementation_id, group=job['comparison_group']))
            return launch(plan, job, expected[job['id']], context, lane_lock, cache_key)
        outcomes = schedule(ready, root=Path(plan['seed_root']) / (lane + '_execution_v2'),
            task_jobs=limit, within_task_jobs=within_task_jobs, cpu_budget=cpu_budget, launch=start,
            extraction_group=extraction_group if lane == 'gpu' else None,
            extract=(lambda job, group: extract_group(plan, job, group, lane_lock)) if lane == 'gpu' else None,
            update=lambda: legacy.update_status(plan, expected, verify=False, blocked=blocked))
        for job, success, reason in outcomes:
            if reason:
                atomic(legacy.state_path(plan, job), dict(status='failed', fingerprint=expected[job['id']],
                    reason=reason, failed_at=now()))
        return [True] * len(reused) + [success for _, success, _ in outcomes]
    outcomes = []
    with ThreadPoolExecutor(max_workers=limit) as pool:
        futures = {}
        for job in plan['jobs']:
            if job['lane'] != lane:
                continue
            if job['id'] in blocked:
                atomic(legacy.state_path(plan, job), dict(status='blocked', fingerprint=expected[job['id']],
                    reason=blocked[job['id']], checked_at=now()))
                print('blocked', job['id'], blocked[job['id']], flush=True)
                continue
            cache_key = identity(dict(plan=plan['identity'], sources=sources,
                implementation=implementation_id, group=job['comparison_group']))
            futures[pool.submit(launch, plan, job, expected[job['id']], context, lane_lock, cache_key)] = job['id']
        try:
            for future in as_completed(futures):
                outcomes.append(future.result())
                legacy.update_status(plan, expected, verify=False, blocked=blocked)
        except BaseException:
            for future in futures:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return outcomes


def comparisons(plan, lane, completed, *, receipt_paths=None, resolve=None, primary_only=True):
    """Restore the original cross-family choice using only training CV scores."""
    groups = {}
    resolve=resolve or Path
    from _shared.catalogue import benchmark_scope
    for job in plan['jobs']:
        if job['lane'] == lane:
            if primary_only and benchmark_scope(plan.get('task'),job['id'])!='primary':continue
            group=job['comparison_group']
            if primary_only and group in ('expression__none','expression__limma'):group+='__benchmark'
            groups.setdefault(group, []).append(job)
    reports = {}
    for name, jobs in groups.items():
        missing = [job['id'] for job in jobs if job['id'] not in completed]
        directory = Path(plan['seed_root']) / 'comparisons' / lane / name
        rows = []
        if not missing:
            for job in jobs:
                receipt = read((receipt_paths or {}).get(job['id'],legacy.state_path(plan, job)))
                result = read(resolve(Path(receipt['attempt']) / 'worker_result.json'))
                for row in table(resolve(Path(result['out_dir']) / 'leaderboard.csv')):
                    score = float(row['selection_score_mean'])
                    require(math.isfinite(score), 'Nonfinite classifier selection score')
                    rows.append(dict(row, task=job['id'], run=result['out_dir']))
            require(len({row['model'] for row in rows}) == len(rows), 'Duplicate comparison candidates')
            require(len({row['selection_scoring'] for row in rows}) == 1, 'Different comparison scorers')
            rows.sort(key=lambda row: (-float(row['selection_score_mean']), row['model']))
        output = dict(status='incomplete' if missing else 'complete', source='training_outer_cv',
            holdout_used=False, missing_tasks=missing, selected_model=rows[0]['model'] if rows else None,
            selected_task=rows[0]['task'] if rows else None, selected_run=rows[0]['run'] if rows else None,
            candidates=rows)
        selection = directory / 'selection.json'
        if (selection.is_file() and read(selection).get('status') == 'complete' and
                (not missing or plan.get('_execution_compatibility'))):
            require(read(selection) == output, 'Completed comparison changed and was preserved: ' + name)
            fields = list(dict.fromkeys(key for row in rows for key in row))
            expected_rows = [{key: str(row.get(key, '') or '') for key in fields} for row in rows]
            require((directory / 'leaderboard.csv').is_file() and
                    table(directory / 'leaderboard.csv') == expected_rows,
                    'Completed comparison leaderboard changed and was preserved: ' + name)
            reports[name] = output
            continue
        atomic(directory / 'selection.json', output)
        if rows:
            with (directory / 'leaderboard.csv').open('w', newline='') as stream:
                fields = list(dict.fromkeys(key for row in rows for key in row))
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        reports[name] = output
    return reports


def main(task, lane, argv=None):
    parser = argparse.ArgumentParser(description=f'Run model tasks within {task} ({lane}) with bounded task and internal parallelism')
    parser.add_argument('--seed', type=int, nargs='+', required=True,
                        help='One or more seeds, executed sequentially in the given order')
    parser.add_argument('--n-jobs', '--task-jobs', dest='n_jobs', type=int, required=True,
                        help='Maximum concurrent classifier/configuration tasks in this dataset; -1 uses available CPUs')
    parser.add_argument('--within-task-jobs', type=int, default=1,
                        help='Maximum existing Omiclass runtime.n_jobs allocation per task')
    parser.add_argument('--cpu-budget', type=int, help='Total logical CPUs shared by extraction and all task children')
    parser.add_argument('--scratch-root', type=Path, default=Path('/tmp'), help='Node-local ephemeral fitting scratch')
    parser.add_argument('--fresh', action='store_true', help='Refuse existing lane outputs/checkpoints; never delete or silently resume')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume-plan', action='store_true', help='Verify receipts and print pending tasks without writing or launching')
    parser.add_argument('--validate-schema', action='store_true')
    parser.add_argument('--settings', type=Path)
    parser.add_argument('--run-tag')
    parser.add_argument('--source-run-tag',help='Prediction source tag; defaults to --run-tag. Use default for untagged source fits.')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--runnable-only', action='store_true')
    args = parser.parse_args(argv)
    for seed in args.seed:
        seed_args = copy.copy(args)
        seed_args.seed = seed
        code = _run_seed(task, lane, seed_args)
        if code:
            return code
    return 0


def _run_seed(task, lane, args):
    try:
        if args.within_task_jobs < 1 or (args.cpu_budget is not None and args.cpu_budget < 1):
            raise ValueError('Within-task parallelism and CPU budget must be positive')
        plan = build_plan(task, args.seed, args.n_jobs, within_task_jobs=args.within_task_jobs,
                          settings=args.settings, run_tag=args.run_tag,source_run_tag=getattr(args,'source_run_tag',None))
        if plan.get('mode') == 'prediction_only':
            from third_cohort_runner import run_plan
            return run_plan(plan, lane, args)
        available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
        budget = min(available, args.cpu_budget or available)
        limit = min(budget, available if args.n_jobs == -1 else args.n_jobs, len(plan['expected'][lane]))
        if args.resume_plan:
            from _shared.inputs import source_identities
            from _shared.resume_compat import resolve
            sources = source_identities(plan)
            effective, compatibility = resolve(plan, implementation(), sources)
            actions = resume_actions(plan, lane, legacy.fingerprints(plan, sources, effective))
            print(json.dumps(dict(task=task, lane=lane, seed=args.seed,
                compatibility=compatibility, reused_count=len(actions['reused']),
                pending_count=len(actions['pending']), **actions), indent=2))
            return 0
        if args.dry_run:
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()) as capture:
                code = legacy.dry_run(plan, lane, args.validate_schema)
            output = json.loads(capture.getvalue())
            output['scheduling'] = dict(dataset=task, max_parallel_tasks=limit,
                model_tasks=len(plan['expected'][lane]), per_task_n_jobs=args.within_task_jobs,
                cv_parallelism=min(args.within_task_jobs, 5))
            output['execution'] = dict(cpu_budget=budget, scratch_root=str(args.scratch_root),
                gpu_extraction_ahead_of_cpu_training=lane == 'gpu', adaptive_allocations=True)
            print(json.dumps(output, indent=2, ensure_ascii=False))
            return code
        root = owned(plan['seed_root'])
        root.mkdir(parents=True, exist_ok=True)
        # Acquire before any writes to run state: an existing invocation stays untouched.
        with lock(root / f'.{lane}.lock', blocking=False) as lane_lock:
            if args.fresh and (((root / lane).is_dir() and any((root / lane).iterdir())) or
                               (root / (lane + '_execution_v2')).exists() or
                               (root / 'shared' / ('execution_cache_v2_' + lane)).exists() or
                               (lane == 'gpu' and ((root / 'extraction_v2').exists() or
                                                  (root / 'shared/foundation_cache').exists()))):
                raise ValueError('--fresh refuses previous outputs; use a new --run-tag or explicitly approve cleanup')
            scratch = args.scratch_root.expanduser().resolve()
            from omiclass.utils.scratch import validate_root
            validate_root(scratch)
            scratch.mkdir(parents=True, exist_ok=True)
            from tools.cpu_job_runtime import scratch_info
            scratch_info(scratch)
            plan['_scratch_root'] = str(scratch)
            os.environ.setdefault('MPLBACKEND', 'Agg')
            r_home = Path(sys.base_prefix) / 'lib/R'
            if r_home.is_dir():
                os.environ.setdefault('R_HOME', str(r_home))
                for key in ('R_LIBS', 'R_LIBS_USER', 'R_LIBS_SITE'):
                    os.environ.setdefault(key, str(Path(os.environ['R_HOME']) / 'library'))
                os.environ.setdefault('R_ENVIRON_USER', '/dev/null')
                os.environ.setdefault('R_PROFILE_USER', '/dev/null')
            from _shared.inputs import source_identities, prepare_shared
            from _shared.compatibility import availability
            from _shared.resume_compat import resolve
            sources, actual_impl = source_identities(plan), implementation()
            impl, compatibility = resolve(plan, actual_impl, sources)
            if compatibility:
                plan['_execution_compatibility'] = compatibility
                compatibility_hash = sha256(compatibility)
            expected = legacy.fingerprints(plan, sources, impl)
            blocked, evidence = availability(plan)
            outcomes = []
            if not args.status:
                if not (root / 'plan.json').exists():
                    atomic(root / 'plan.json', dict(plan, availability=dict(blocked=blocked, evidence=evidence)))
                provenance = root / f'{lane}_provenance.json'
                if provenance.exists():
                    provenance = root / f'{lane}_resume_provenance_{uuid4().hex}.json'
                atomic(provenance, dict(implementation=actual_impl,
                    receipt_compatibility_implementation=impl, execution_compatibility=compatibility,
                    input_identities=sources,
                    versions=versions(), python=sys.executable, started_at=now(), n_jobs=args.n_jobs,
                    max_parallel_tasks=limit, per_task_n_jobs=args.within_task_jobs, cpu_budget=budget))
                context = (prepare_shared(plan, sources)
                           if any(j['lane'] == lane and j['id'] not in blocked for j in plan['jobs']) else {})
                print(f'{task}/{lane}: {len(plan["expected"][lane])} model tasks; '
                      f'up to {limit} concurrently; up to {args.within_task_jobs} CPUs per task; '
                      f'{budget} CPUs total', flush=True)
                outcomes = run_jobs(plan, lane, expected, context, lane_lock, blocked, limit, impl, sources,
                                    cpu_budget=budget, within_task_jobs=args.within_task_jobs)
            errors = []
            if (source_identities(plan) != sources or implementation() != actual_impl or
                    (compatibility and sha256(compatibility) != compatibility_hash)):
                errors.append('Inputs or implementation changed during execution; seed is not certified complete')
            report = legacy.update_status(plan, expected, verify=True, blocked=blocked, errors=errors)
            choices = comparisons(plan, lane, set(report['completed_configurations']),primary_only=True)
            completion = lane + ('_runnable_complete' if args.runnable_only else '_complete')
            success = all(outcomes) and report[completion] and not errors
            atomic(root / f'{lane}_summary.json', dict(lane=lane, task=task, seed=args.seed,
                complete=report[lane + '_complete'] and not errors, runnable_subset_complete=report[lane + '_runnable_complete'],
                primary_complete=report[lane+'_primary_complete'],
                max_parallel_tasks=limit, per_task_n_jobs=args.within_task_jobs, cpu_budget=budget,
                comparisons={key: value['status'] for key, value in choices.items()},
                errors=errors, updated_at=now()))
            if args.status:
                print(json.dumps(report, indent=2))
            print(f'{task}/{lane} complete: {success}; status: {root}/status.json', flush=True)
            return 0 if success else 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'{task}/{lane}: {exc}', file=sys.stderr, flush=True)
        return 1
