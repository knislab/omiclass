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
from .shared_fs import is_file,disk_usage

DURABLE = ('results', 'intermediates', 'artifacts', 'cache', 'checkpoints', 'logs')


def validate_dag(graph):
    from collections import deque
    nodes={n['id']:n for n in graph['nodes']}
    if len(nodes)!=len(graph['nodes']):
        raise ValueError('Duplicate DAG nodes')
    children={key:[] for key in nodes};counts={};keys=set(nodes)
    for key,node in nodes.items():
        if set(node['dependencies'])-keys:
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
    from .pool_index import current
    cached=current(graph)
    if cached is not None:return cached.execution_id
    if graph['config'].get('continuation'):
        from .pool_continuation import certificate
        return certificate(graph)['execution_identity']
    return identity(dict(nodes=graph['nodes'], source=graph.get('source_manifest', {})))


def allocation_name(graph,pool):
    """Stable scheduler tag, including submissions whose response was lost."""
    return 'omiclass-'+execution_identity(graph)[:12]+'-'+pool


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
    from .pool_index import current
    cached=current(graph)
    if cached is not None:
        if cached.runtime is None:
            from .provenance import runtime_identity
            cached.runtime=runtime_identity(graph['config'])
        return cached.verification.check(node,runtime or cached.runtime)
    return _complete(graph,node,runtime)


def _complete(graph,node,runtime=None,*,checksum=None,diagnostic=None):
    if graph['config'].get('recovery'):
        from .stage_adoption import record
        if record(graph,node) is not None:return True
    from .status import verify_result
    path = node_directory(graph['config'], node) / 'state.json'
    if not is_file(path):
        return False
    try:
        record = read(path)
        if record.get('status') != 'complete':
            return False
        if record.get('node_identity') != identity(node):
            if record.get('graph_identity') != graph['identity']:
                return False
        if record.get('source_identity') not in (None, identity(graph.get('source_manifest', {}))):
            if not graph['config'].get('continuation'):return False
            from .pool_continuation import historical_completion
            if not historical_completion(graph,node,path,record):return False
        from .provenance import runtime_identity
        if record.get('runtime_identity')!=(runtime or runtime_identity(graph['config'])):
            return False
        return verify_result(graph['config'], node, record.get('result', {}),checksum=checksum,diagnostic=diagnostic)
    except (OSError, ValueError, KeyError, TypeError) as error:
        from .shared_fs import stale
        if stale(error):raise
        if diagnostic:diagnostic(type(error).__name__+': '+str(error))
        return False


def try_lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a+b')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    except BaseException:
        stream.close();raise
    return stream


class Queue:
    def __init__(self, graph):
        self.graph = graph; self.config = graph['config']; self.root = directory(graph)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'claims').mkdir(exist_ok=True)
        # A compact index of possibly live owners replaces O(all historic
        # attempts) directory/lock walks on every admission and phase change.
        # It is only a hint: inherited flock descriptors remain authoritative.
        with lock(self.root/'admission.lock'):
            if not (self.root/'live-index.json').exists():
                rows={}
                for path in (self.root/'claims').glob('*.json'):
                    row=read(path)
                    if row.get('status') in {'running','claimed'}:rows[row['node']]=path.stem
                atomic(self.root/'live-index.json',rows)

    def path(self, node):
        return self.root / 'claims' / identity(node['id'])

    def live(self):
        rows = []
        for stem in read(self.root/'live-index.json').values():
            if len(stem)!=64 or any(c not in '0123456789abcdef' for c in stem):
                raise ValueError('Invalid live-claim index')
            path=self.root/'claims'/(stem+'.json')
            stream = try_lock(path.with_suffix('.lock'))
            if stream is None:
                try:
                    rows.append(read(path))
                except (OSError, ValueError):
                    raise ValueError('Live claim journal is unreadable: ' + str(path))
            else:
                stream.close()
        return rows

    def register(self,node):
        """Caller holds admission.lock; publish before starting the worker."""
        path=self.root/'live-index.json';rows=read(path)
        rows[node['id']]=self.path(node).name;atomic(path,rows)

    def storage(self, force=False):
        path = self.root / 'storage.json'
        try:previous = read(path) if is_file(path) else {}
        except (OSError,ValueError):
            if settings(self.config).get('storage',{}).get('admission')!='filesystem':raise
            previous={'diagnostic_unavailable':True}
        # Reconciliation is explicit/background, never an admission-time walk.
        if force:
            current = measure_paths([self.config['roots'][k] for k in DURABLE])
            current.update(measured_at=time.time(), peak_allocated_bytes=max(
                current['allocated_bytes'], previous.get('peak_allocated_bytes', 0)))
            atomic(path, current)
            return current
        return previous or dict(version=2,allocated_bytes=0,files=0,measured_at=0,
                                reconciled_at=0,initializing=True)

    def storage_room(self, live, required=0, force=False,*,current=None,free=None):
        current = self.storage(force) if current is None else current
        limits = settings(self.config).get('storage', {})
        filesystem=limits.get('admission','ledger')=='filesystem'
        if current.get('initializing') and not filesystem:return False,'storage_initializing',current
        outstanding = sum(row.get('reservation', {}).get('persistent', 0) for row in live)
        budget = float(limits.get('budget_gib', 0)) * GIB
        minimum = float(limits.get('minimum_free_gib', 100 if filesystem else 0)) * GIB
        if not filesystem and budget and current['allocated_bytes'] + outstanding + required > budget:
            return False, 'persistent_budget', current
        # Roots may be separate filesystems. All must keep their own headroom;
        # this is filesystem free space, not an inferred user quota.
        free = min(disk_usage(self.config['roots'][k]).free for k in DURABLE) if free is None else free
        if free - outstanding - required < minimum:
            return False, 'persistent_free_space', current
        return True, None, current

    def finish(self, node, journal, status, metrics):
        with lock(self.root/'admission.lock'):
            path = self.path(node).with_suffix('.json')
            record = read(path)
            record.update(status=status, finished_at=time.time(), metrics=metrics)
            if status == 'failed':
                record['failures'] = record.get('failures', 0) + 1
            atomic(path, record)
            atomic(self.root/'attempts'/identity(node['id'])/(str(record['attempt'])+'.json'), record)
            index=self.root/'live-index.json';rows=read(index);rows.pop(node['id'],None);atomic(index,rows)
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
