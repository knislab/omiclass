"""Measured resource summaries and optional, unapplied profile recommendations."""
from collections import Counter, defaultdict
import math

from .io import read
from .pool_queue import directory
from .profiles import GIB


def report(graph,query_scheduler=False,live_only=False):
    root = directory(graph); groups = defaultdict(list); records = []
    if live_only:
        allocations=[read(p) for p in (root/'allocations').glob('*/status.json')]
        return dict(groups={},recommendations={},node_statuses={},attempts={},allocations=allocations,
            cpu_servers=[dict(hostname=a.get('hostname'),pool=a['pool'],status=a['status'],
                updated_at=a.get('updated_at'),**a['cpu_utilization']) for a in allocations if a.get('cpu_utilization')],
            jobs=[],scheduler={},storage=read(root/'storage.json') if (root/'storage.json').exists() else None,
            measurement_scope='Recent owned worker CPU rate; no attempt-history scan or scientific payload hashing')
    for path in (root/'attempts').glob('*/*.json'):
        row = read(path); records.append(row)
        if row.get('status') == 'complete':
            groups[row['group']].append(row)
    summaries = {}; recommendations = {}
    for group, rows in sorted(groups.items()):
        metrics = [r['metrics'] for r in rows]
        peak = max(m.get('peak_worker_tree_rss_bytes', 0) for m in metrics)
        scratch = max(m.get('peak_scratch_bytes', 0) for m in metrics)
        summaries[group] = dict(completed=len(rows),
            wall_seconds=sum(m['wall_seconds'] for m in metrics),
            maximum_wall_seconds=max(m['wall_seconds'] for m in metrics),
            cpu_seconds=sum(m['cpu_seconds'] for m in metrics),
            mean_cpu_utilization_percent=sum(m['cpu_utilization_percent'] for m in metrics)/len(metrics),
            peak_worker_tree_rss_bytes=peak,
            peak_worker_tree_pss_bytes=max(m.get('peak_worker_tree_pss_bytes', 0) for m in metrics),
            peak_scratch_bytes=scratch,
            peak_persistent_bytes=max((m['peak_persistent_bytes'] for m in metrics
                if m.get('peak_persistent_bytes') is not None),default=None),
            leased_core_seconds=sum(m.get('leased_core_seconds',0) for m in metrics),
            peak_gpu_vram_bytes=max((m['peak_gpu_vram_bytes'] for m in metrics if m.get('peak_gpu_vram_bytes') is not None), default=None),
            cache_hits=sum(m.get('cache_hits', 0) for m in metrics))
        recommendations[group] = dict(sample_count=len(rows), applied=False,
            suggested_memory_gib=max(1, math.ceil(peak*1.25/GIB)),
            suggested_scratch_gib=max(1, math.ceil(scratch*1.25/GIB)),
            suggested_estimated_seconds=math.ceil(max(m['wall_seconds'] for m in metrics)*1.25),
            note='Observed peaks plus 25%; sampled peaks can miss spikes. Review before editing profiles.')
    live = [read(p) for p in (root/'claims').glob('*.json')]
    allocations = [read(p) for p in (root/'allocations').glob('*/status.json')]
    storage = read(root/'storage.json') if (root/'storage.json').is_file() else None
    jobs=[job for p in (root/'submissions').glob('submission-*/submission.json')
          for job in read(p).get('jobs',[])]
    scheduler={}
    if query_scheduler:
        from .status import scheduler_states
        scheduler=scheduler_states([j['job_id'] for j in jobs])
    for group,rows in groups.items():
        candidates={}
        for p in (root/'allocations').glob('*/capacity.json'):
            status=p.parent/'status.json'
            name=read(status).get('pool') if status.is_file() else None
            selected=[r for r in rows if r['pool']==name]
            if not selected:continue
            capacity=read(p);recommended=recommendations[group]
            counts=[len(capacity['cpus'])//max(r['reservation'].get('maximum_cpus',r['reservation']['cpus']) for r in selected),
                capacity['memory']//(recommended['suggested_memory_gib']*GIB),
                capacity['scratch']//(recommended['suggested_scratch_gib']*GIB)]
            gpus=max(r['reservation']['gpus'] for r in selected)
            if gpus:counts.append(len(capacity['gpus'])//gpus)
            candidates[name]=dict(candidate_concurrency=int(min(counts)),applied=False,
                note='Observed resource ceiling per allocation; ignores current concurrency caps and is not a throughput guarantee')
        recommendations[group]['pool_capacity_candidates']=candidates
    budgets={p.name:read(p) for p in root.glob('budget-*.json')}
    return dict(groups=summaries, recommendations=recommendations,allocation_budgets=budgets,
        cpu_servers=[dict(hostname=a.get('hostname'),pool=a['pool'],status=a['status'],
            updated_at=a.get('updated_at'),**a['cpu_utilization']) for a in allocations if a.get('cpu_utilization')],
        node_statuses=dict(Counter(r.get('status', 'unknown') for r in live)),
        attempts=dict(Counter(r.get('status', 'unknown') for r in records)),
        allocations=allocations, storage=storage,attempt_records=records,jobs=jobs,scheduler=scheduler,
        measurement_scope='sampled owned worker trees; persistent storage is allocation-wide in the background ledger, not attributed per stage; GPU utilization is device-scoped; unavailable metrics are null',
        profile_changes_applied=False)


def terminal(document):
    lines = ['Allocation pool resources (measured, no automatic profile changes)',
             'Node states: '+str(document['node_statuses']), 'Attempt states: '+str(document['attempts'])]
    for row in document.get('allocations',[]):
        if row.get('status')=='initializing':
            lines.append(f"{row.get('hostname')} ({row['pool']}, job {row.get('allocation_id')}): initializing {row.get('initialization_phase')}; {row.get('verification',{})}")
    for row in document.get('cpu_servers',[]):
        lines.append(f"{row['hostname']} ({row['pool']}): {row['allocated_cpus']} allocated, "
            f"{row['reserved_cpus']} leased/reserved, {row['busy_cpu_equivalents']:.1f} busy worker-core equivalents "
            f"({row['worker_cpu_utilization_percent']:.1f}%, {row['sample_window_seconds']:.1f}s window)")
    for group, row in document['groups'].items():
        lines.append(f'{group}: {row["completed"]} complete, {row["wall_seconds"]:.1f}s wall, '
            f'{row["mean_cpu_utilization_percent"]:.1f}% CPU, '
            f'{row["peak_worker_tree_rss_bytes"]/GIB:.2f} GiB peak tree RAM, '
            f'{row["peak_scratch_bytes"]/GIB:.2f} GiB peak scratch')
    if document['storage']:
        lines.append(f'Run peak persistent storage: {document["storage"]["peak_allocated_bytes"]/GIB:.2f} GiB')
    for job in document['jobs']:
        lines.append('Slurm '+job['job_id']+' ('+job['pool']+'): '+
            document['scheduler'].get(job['job_id'],{}).get('state','not queried/unavailable'))
    lines.append(document['measurement_scope'])
    return '\n'.join(lines)
