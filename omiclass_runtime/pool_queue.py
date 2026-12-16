"""Durable claims and storage admission shared by independent allocations.

Locks, not heartbeats/lease expiry, establish ownership. Workers inherit their
claim descriptor, so loss of a dispatcher never makes a live worker stealable.
"""
import fcntl
from pathlib import Path
import shutil
import time

from .io import atomic, identity, lock, read
from .pool_config import settings
from .profiles import GIB
from .stages import node_directory

DURABLE = ('results', 'intermediates', 'artifacts', 'cache', 'checkpoints', 'logs')


def validate_dag(graph):
    from collections import deque
    nodes={n['id']:n for n in graph['nodes']}
    if len(nodes)!=len(graph['nodes']):
        raise ValueError('Duplicate DAG nodes')
    children={key:[] for key in nodes};counts={}
    for key,node in nodes.items():
        if set(node['dependencies'])-set(nodes):
            raise ValueError('Unknown DAG prerequisite')
        counts[key]=len(set(node['dependencies']))
        for dep in set(node['dependencies']):children[dep].append(key)
    ready=deque(k for k,v in counts.items() if not v);visited=0
    while ready:
        key=ready.popleft();visited+=1
        for child in children[key]:
            counts[child]-=1
            if not counts[child]:ready.append(child)
    if visited!=len(nodes):raise ValueError('DAG contains a dependency cycle')


def directory(graph):
    return Path(graph['config']['roots']['intermediates']) / graph['config']['run_tag'] / 'pool'


def execution_identity(graph):
    return identity(dict(nodes=graph['nodes'], source=graph.get('source_manifest', {})))


def cancel_path(graph):
    return directory(graph) / ('cancel-' + execution_identity(graph) + '.json')


def measure_paths(paths):
    """Allocated bytes, deduplicated across roots; never follow external symlinks."""
    import os
    total = files = 0; seen = set()
    for path in paths:
        root = Path(path)
        if not root.exists():
            continue
        for base, dirs, names in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if not Path(base, d).is_symlink()]
            for name in names:
                p = Path(base, name)
                if p.is_symlink():
                    continue
                try:
                    stat = p.stat()
                except FileNotFoundError:
                    continue  # atomically published/removed while sampling
                key = stat.st_dev, stat.st_ino
                if key not in seen:
                    total += stat.st_blocks * 512; files += 1; seen.add(key)
    return dict(allocated_bytes=total, files=files)


def complete(graph, node, runtime=None):
    from .status import verify_result
    path = node_directory(graph['config'], node) / 'state.json'
    if not path.is_file():
        return False
    try:
        record = read(path)
        if record.get('status') != 'complete':
            return False
        if record.get('node_identity') != identity(node):
            if record.get('graph_identity') != graph['identity']:
                return False
        if record.get('source_identity') not in (None, identity(graph.get('source_manifest', {}))):
            return False
        from .provenance import runtime_identity
        if record.get('runtime_identity')!=(runtime or runtime_identity(graph['config'])):
            return False
        return verify_result(graph['config'], node, record.get('result', {}))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def try_lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a+b')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    return stream


class Queue:
    def __init__(self, graph):
        self.graph = graph; self.config = graph['config']; self.root = directory(graph)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'claims').mkdir(exist_ok=True)

    def path(self, node):
        return self.root / 'claims' / identity(node['id'])

    def live(self):
        rows = []
        for path in (self.root / 'claims').glob('*.json'):
            stream = try_lock(path.with_suffix('.lock'))
            if stream is None:
                try:
                    rows.append(read(path))
                except (OSError, ValueError):
                    raise ValueError('Live claim journal is unreadable: ' + str(path))
            else:
                stream.close()
        return rows

    def storage(self, force=False):
        path = self.root / 'storage.json'
        previous = read(path) if path.is_file() else {}
        interval = settings(self.config)['storage_sample_seconds']
        if force or time.time() - previous.get('measured_at', 0) >= interval:
            current = measure_paths([self.config['roots'][k] for k in DURABLE])
            current.update(measured_at=time.time(), peak_allocated_bytes=max(
                current['allocated_bytes'], previous.get('peak_allocated_bytes', 0)))
            atomic(path, current)
            return current
        return previous

    def storage_room(self, live, required=0, force=False):
        current = self.storage(force)
        limits = settings(self.config).get('storage', {})
        outstanding = sum(row.get('reservation', {}).get('persistent', 0) for row in live)
        budget = float(limits.get('budget_gib', 0)) * GIB
        minimum = float(limits.get('minimum_free_gib', 0)) * GIB
        if budget and current['allocated_bytes'] + outstanding + required > budget:
            return False, 'persistent_budget', current
        # Roots may be separate filesystems. All must keep their own headroom;
        # this is filesystem free space, not an inferred user quota.
        free = min(shutil.disk_usage(self.config['roots'][k]).free for k in DURABLE)
        if free - outstanding - required < minimum:
            return False, 'persistent_free_space', current
        return True, None, current

    def finish(self, node, journal, status, metrics):
        path = self.path(node).with_suffix('.json')
        record = read(path)
        record.update(status=status, finished_at=time.time(), metrics=metrics)
        if status == 'failed':
            record['failures'] = record.get('failures', 0) + 1
        atomic(path, record)
        atomic(self.root/'attempts'/identity(node['id'])/(str(record['attempt'])+'.json'), record)
        journal.close()

    def reset_failures(self):
        with lock(self.root / 'admission.lock'):
            for path in (self.root / 'claims').glob('*.json'):
                stream = try_lock(path.with_suffix('.lock'))
                if stream is not None:
                    try:
                        record = read(path); record['failures'] = 0
                        atomic(path, record)
                    finally:
                        stream.close()
