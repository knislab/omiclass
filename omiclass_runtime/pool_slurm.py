"""Preview, explicitly submit, or cancel independent native allocation pools."""
from pathlib import Path
import shlex
import subprocess
from uuid import uuid4

from .io import atomic, read
from .pool_config import settings, validate
from .pool_dispatch import accepts
from .pool_queue import Queue, cancel_path, directory,complete,allocation_name
from .profiles import profile, reservation


def preview(graph):
    from .pool_queue import validate_dag
    validate_dag(graph)
    options = settings(graph['config']); validate(graph['config'].get('pool', {}))
    if graph['config'].get('runtime', 'local') != 'local':
        raise ValueError('Allocation pools require native local execution')
    pools = {}
    eligible = [n for n in graph['nodes'] if n['availability'] != 'blocked' and not n.get('consume_only')]
    historical=None
    if graph['config'].get('recovery'):
        from .stage_adoption import guard,session
        from .provenance import runtime_identity
        guard(graph)
        runtime=runtime_identity(graph['config'])
        eligible=[n for n in eligible if not complete(graph,n,runtime)]
        historical=session(graph)['report']['verified_historical_completions']
    for name, pool in options['pools'].items():
        selected = [n for n in eligible if accepts(name, pool, n, profile(graph['config'], n))]
        pools[name] = dict(kind=pool['kind'], allocations=pool.get('allocations', 1),
                           stages=len(selected), allocation=pool['allocation'], limits=pool.get('limits', {}))
        for n in selected:reservation(graph['config'],n)
    uncovered = [n['id'] for n in eligible if not any(accepts(name, p, n, profile(graph['config'], n))
                                                   for name, p in options['pools'].items())]
    result=dict(submitted=False, pools=pools, uncovered=uncovered,
                blocked=sum(n['availability'] == 'blocked' for n in graph['nodes']),
                storage=options.get('storage', {}), dependencies='durable stage receipts; no inter-pool Slurm dependencies')
    if historical is not None:result.update(total_stages=len(graph['nodes']),remaining_stages=len(eligible),verified_historical_completions=historical)
    return result


def submit(graph, *, execute=False, resume=False, runner=None, ready_only=False, only_pools=None):
    from .stage_adoption import guard
    guard(graph,fresh=execute)
    report = preview(graph)
    if report['uncovered']:
        raise ValueError('Some eligible stages have no matching allocation pool')
    if not execute:
        return report
    from .stages import initialize
    from .config import activate
    from .provenance import source_inventory
    config = graph['config']
    if graph.get('source_manifest') and source_inventory(config['source_root']) != graph['source_manifest']:
        raise ValueError('Source changed since planning; create a new plan')
    with activate(config):
        initialize(config)
    queue = Queue(graph)
    if cancel_path(graph).exists() and not resume:
        raise ValueError('This selection was cancelled; explicitly --resume')
    if resume:
        cancel_path(graph).unlink(missing_ok=True)
        queue.reset_failures()
    location = directory(graph)/'submissions'/('submission-'+uuid4().hex)
    location.mkdir(parents=True)
    manifest = location/'graph.json'; atomic(manifest, graph)
    result = dict(submitted=True, graph_identity=graph['identity'], manifest=str(manifest), jobs=[])
    atomic(location/'submission.json',result)
    run = runner or subprocess.run
    python = config.get('commands', {}).get('python', 'python3')
    for name, pool in settings(config)['pools'].items():
        if only_pools is not None and name not in only_pools:continue
        if not report['pools'][name]['stages']:
            continue
        candidates=[n for n in graph['nodes'] if n['availability']!='blocked' and not n.get('consume_only')
                    and accepts(name,pool,n,profile(config,n))]
        from .provenance import runtime_identity
        runtime=runtime_identity(config)
        if all(complete(graph,n,runtime) for n in candidates):
            continue
        if ready_only:
            from .pool_policy import terminal
            records={n['id']:read(queue.path(n).with_suffix('.json')) for n in graph['nodes']
                     if queue.path(n).with_suffix('.json').is_file()}
            blocked=terminal(graph['nodes'],records,lambda n:complete(graph,n,runtime),settings(config)['max_attempts'])
            nodes={n['id']:n for n in graph['nodes']}
            if not any(n['id'] not in blocked and not complete(graph,n,runtime) and
                       all(complete(graph,nodes[d],runtime) for d in n['dependencies']) for n in candidates):
                continue
        for index in range(pool.get('allocations', 1)):
            script = location/(name+'-'+str(index)+'.sh')
            argv = [python, '-B', '-m', 'omiclass_runtime', 'pool-run', '--manifest', str(manifest), '--pool', name, '--execute']
            script.write_text('#!/usr/bin/env bash\nset -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1\nexec '+shlex.join(argv)+'\n')
            a = pool['allocation']
            command = ['sbatch', '--parsable', '--nodes=1', '--ntasks=1', '--time='+a['time'],
                       '--job-name='+allocation_name(graph,name),
                       '--signal=B:USR1@'+str(int(settings(config)['drain_seconds'])),
                       '--output='+str(location/(name+'-%j.log'))]
            for key, flag in [('partition', 'partition'), ('account', 'account'), ('qos', 'qos'),
                              ('constraint', 'constraint'), ('cpus', 'cpus-per-task'),
                              ('memory', 'mem'), ('nice', 'nice')]:
                if key in a:
                    command.append('--'+flag+'='+str(a[key]))
            if a.get('gpus'):
                gpu = str(a['gpus'])
                if a.get('gpu_type'):
                    gpu = a['gpu_type']+':'+gpu
                command.append('--gpus='+gpu)
            if a.get('exclusive'):
                command.append('--exclusive')
            if 'requeue' in a:
                command.append('--requeue' if a['requeue'] else '--no-requeue')
            try:
                response = run(command+[str(script)], capture_output=True, text=True, check=True)
            except (OSError,subprocess.CalledProcessError) as exc:
                raise RuntimeError('Pool submission failed; accepted IDs remain in '+str(location/'submission.json')) from exc
            job_id = response.stdout.strip().split(';')[0]
            if not job_id.isdigit():
                raise ValueError('Slurm returned an invalid allocation ID')
            result['jobs'].append(dict(pool=name, job_id=job_id, command=command+[str(script)]))
            # Preserve every accepted ID if a later submission fails.
            atomic(location/'submission.json', result)
    result['submission_record'] = str(location/'submission.json')
    return result


def cancel(graph, *, execute=False, runner=None):
    jobs = set()
    for path in (directory(graph)/'submissions').glob('submission-*/submission.json'):
        record = read(path)
        submitted_graph = read(record['manifest'])
        from .pool_queue import execution_identity
        if execution_identity(submitted_graph) == execution_identity(graph):
            jobs.update(row['job_id'] for row in record.get('jobs', []))
    result = dict(cancelled=execute, job_ids=sorted(jobs), command=['scancel', *sorted(jobs)])
    if execute:
        atomic(cancel_path(graph), dict(cancelled=True, graph_identity=graph['identity']))
        if jobs:
            (runner or subprocess.run)(result['command'], check=True)
    return result
