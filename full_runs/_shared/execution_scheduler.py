"""Resource accounting around the runners' existing independent task workers."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
from pathlib import Path
from queue import Queue, Empty

from .common import atomic


def schedule(jobs, *, root, task_jobs, within_task_jobs, cpu_budget,
             launch, extraction_group=None, extract=None, update=lambda: None):
    """One CPU budget; extraction can run ahead of the CPU classifier queue.

    Allocations of running tasks never shrink. Once the pending queue is empty,
    released allocations grow the remaining tasks at their next fitting stage.
    """
    if min(task_jobs, within_task_jobs, cpu_budget) < 1:
        raise ValueError('Parallelism and CPU budget must be positive')
    incoming = Queue()
    groups = {}
    for job in jobs:
        groups.setdefault(extraction_group(job) if extraction_group else job['id'], []).append(job)
    producer_active = extract is not None
    def producer():
        try:
            for group, members in groups.items():
                try:
                    extract(members[0], group)
                    incoming.put(('ready', members))
                except Exception as error:
                    incoming.put(('failed', members, str(error)))
        finally:
            incoming.put(('done',))
    ready = deque(jobs if not producer_active else [])
    active, results = {}, []
    events = []
    def publish():
        snapshot = dict(cpu_budget=cpu_budget,
            extraction_cpus=1 if producer_active else 0,
            active={data['job']['id']: data['allocation'] for data in active.values()},
            pending=len(ready), events=events[-100:])
        if snapshot != getattr(publish, 'last', None):
            atomic(Path(root) / 'resources.json', snapshot)
            publish.last = snapshot
    with ThreadPoolExecutor(max_workers=task_jobs) as workers, ThreadPoolExecutor(max_workers=1) as gpu:
        extraction_future = gpu.submit(producer) if producer_active else None
        while ready or active or producer_active:
            while True:
                try:
                    item = incoming.get_nowait()
                except Empty:
                    break
                if item[0] == 'done':
                    producer_active = False
                elif item[0] == 'ready':
                    ready.extend(item[1])
                else:
                    for job in item[1]:
                        results.append((job, False, 'Embedding extraction failed: ' + item[2]))
            available = cpu_budget - (1 if producer_active else 0) - sum(d['allocation'] for d in active.values())
            base = min(within_task_jobs, max(1, (cpu_budget - (1 if extract else 0)) // task_jobs))
            while ready and len(active) < task_jobs and available > 0:
                job = copy.deepcopy(ready.popleft())
                allocation = min(base, available)
                path = Path(root) / 'allocations' / (job['id'] + '.json')
                atomic(path, dict(jobs=allocation))
                job['_allocation_file'] = str(path)
                job['_preextracted'] = extract is not None
                job['kwargs']['runtime']['n_jobs'] = within_task_jobs
                future = workers.submit(launch, job)
                active[future] = dict(job=job, allocation=allocation, path=path)
                events.append(dict(event='started', task=job['id'], jobs=allocation))
                available -= allocation
            if not ready and not producer_active and active:
                # No future extraction group can require resources: only grow.
                for data in active.values():
                    increase = min(within_task_jobs - data['allocation'], available)
                    if increase > 0:
                        data['allocation'] += increase
                        available -= increase
                        atomic(data['path'], dict(jobs=data['allocation']))
                        events.append(dict(event='expanded', task=data['job']['id'], jobs=data['allocation']))
            publish()
            if active:
                done, _ = wait(active, timeout=.1, return_when=FIRST_COMPLETED)
                for future in done:
                    data = active.pop(future)
                    try:
                        result, reason = bool(future.result()), None
                    except Exception as error:
                        result, reason = False, str(error)
                    results.append((data['job'], result, reason))
                    events.append(dict(event='finished', task=data['job']['id'], success=result))
                    update()
            elif producer_active:
                # Wait on the producer's queue, not a busy polling loop.
                try:
                    item = incoming.get(timeout=.1)
                    incoming.put(item)
                except Empty:
                    pass
        if extraction_future is not None:
            extraction_future.result()
    publish()
    return results
