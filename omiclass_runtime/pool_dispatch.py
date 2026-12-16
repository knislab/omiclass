"""Resource-bounded ready queue inside one native Slurm/local allocation."""
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from uuid import uuid4

from .io import atomic, identity, lock, read
from .pool_capacity import detect, memory_bounds, usage
from .pool_config import settings
from .pool_queue import Queue, cancel_path, complete, directory, measure_paths, try_lock, validate_dag
from .profiles import GIB, profile, reservation, seconds
from .stages import initialize, node_directory


def accepts(pool_name, pool, node, resource):
    kind = 'gpu' if node.get('requires_gpu') else 'cpu'
    requested = resource.get('pool')
    gpu_type = resource.get('gpu_type')
    return (pool['kind'] == kind and (not requested or requested == pool_name) and
            (not gpu_type or gpu_type == pool.get('allocation', {}).get('gpu_type')))


def history_key(node):
    job = node.get('job') or node.get('source_job') or {}
    return '/'.join((node['task'], node['stage'], job.get('id', node['backend'])))


def fits(capacity, live, request, *, hostname, allocation_id):
    local = [r for r in live if r.get('hostname') == hostname]
    same = [r for r in local if r.get('allocation_id') == allocation_id]
    busy_cpus = {c for r in local for c in r.get('cpus', [])}
    busy_gpus = {g for r in local for g in r.get('gpus', [])}
    cpus = [c for c in capacity['cpus'] if c not in busy_cpus]
    gpus = [g for g in capacity['gpus'] if g not in busy_gpus]
    if len(cpus) < request['cpus'] or len(gpus) < request['gpus']:
        return None
    for key in ('memory', 'scratch'):
        if sum(r['reservation'][key] for r in same) + request[key] > capacity[key]:
            return None
    scope=request.get('limit_key',request['group'])
    if request['max_concurrent'] and sum(scope in r.get('concurrency_tags',[r.get('group')]) for r in local) >= request['max_concurrent']:
        return None
    return cpus[:request['cpus']], gpus[:request['gpus']]


class Dispatcher:
    def __init__(self, graph, manifest, pool_name, *, deadline=None, popen=None):
        self.graph = graph; self.config = graph['config']; self.manifest = Path(manifest).absolute()
        self.options = settings(self.config)
        self.name = pool_name; self.pool = self.options['pools'][pool_name]
        if self.config.get('runtime', 'local') != 'local':
            raise ValueError('Allocation pools currently require the native local runtime')
        import sys
        python=self.config.get('commands',{}).get('python') or sys.executable
        executable=Path(shutil.which(python) or python).absolute()
        if executable.parent.parent.resolve()!=Path(sys.prefix).resolve():
            raise ValueError('Run the dispatcher with the configured native worker interpreter')
        from .provenance import runtime_identity
        self.runtime_identity=runtime_identity(self.config)
        from .provenance import source_inventory
        if graph.get('source_manifest') and source_inventory(self.config['source_root'])!=graph['source_manifest']:
            raise ValueError('Source changed since planning; create a new plan before dispatch')
        self.hostname = socket.gethostname(); self.id = uuid4().hex
        self.allocation_id = os.environ.get('SLURM_JOB_ID', self.id)
        now = time.time()
        configured_end = now + seconds(self.pool['allocation']['time'])
        self.deadline = min(deadline or configured_end,
            float(os.environ.get('SLURM_JOB_END_TIME', configured_end)))
        self.popen = popen or subprocess.Popen
        self.running = {}; self.done = set(); self.verification_cache = {}
        self.stopping = False; self.interrupt_at = None; self.last_sample = 0
        self.wait_reason = None; self.last_activity = now
        self.nodes = {n['id']: n for n in graph['nodes']}
        validate_dag(graph)

    def verified(self, node):
        if node['id'] in self.done:
            return True
        path = node_directory(self.config, node) / 'state.json'
        stamp = (path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
        cached = self.verification_cache.get(node['id'])
        if cached and cached[0] == stamp:
            return cached[1]
        value = complete(self.graph, node,self.runtime_identity)
        self.verification_cache[node['id']] = stamp, value
        if value:
            self.done.add(node['id'])
        return value

    def unfinished(self):
        return [n for n in self.graph['nodes'] if n['availability'] != 'blocked' and
                accepts(self.name, self.pool, n, profile(self.config, n)) and not self.verified(n)]

    def ready(self, pending):
        ready = []
        for node in pending:
            if node.get('consume_only'):
                continue  # never manufacture a prediction-only source fit
            if all(self.verified(self.nodes[dep]) for dep in node['dependencies']):
                r = reservation(self.config, node)
                history = self.history.get(history_key(node), 0)
                ready.append((r['priority'], r['estimated_seconds'] or history, node['id'], node))
        return [row[-1] for row in sorted(ready, key=lambda r: (-r[0], -r[1], r[2]))]

    def history_values(self):
        values = {}
        for path in (directory(self.graph) / 'claims').glob('*.json'):
            record = read(path)
            if record.get('status') == 'complete':
                group = record.get('history_key')
                values[group] = max(values.get(group, 0), record.get('metrics', {}).get('wall_seconds', 0))
        return values

    def claim(self, node):
        request = reservation(self.config, node)
        with lock(self.queue.root / 'admission.lock'):
            if self.stopping or cancel_path(self.graph).exists() or self.verified(node):
                return None
            journal = try_lock(self.queue.path(node).with_suffix('.lock'))
            if journal is None:
                return None
            admitted = False
            try:
                path = self.queue.path(node).with_suffix('.json')
                previous = read(path) if path.is_file() else {}
                if previous.get('failures', 0) >= int(self.options['max_attempts']):
                    self.wait_reason = 'retry_limit'; return None
                if previous.get('status') == 'failed' and time.time() - previous.get('finished_at', 0) < self.options['retry_delay_seconds']:
                    return None
                live = self.queue.live()
                # Our newly acquired empty claim is not published yet; live()
                # sees it only on later polls, after the journal is atomic.
                live = [r for r in live if r.get('node') != node['id']]
                same = [r for r in live if r.get('allocation_id') == self.allocation_id]
                if len(same) >= self.pool.get('limits', {}).get('max_concurrent', 1):
                    return None
                slot = fits(self.capacity, live, request, hostname=self.hostname, allocation_id=self.allocation_id)
                if slot is None:
                    self.wait_reason = 'resource_reservations'; return None
                if request['memory'] > memory_bounds()[1]:
                    self.wait_reason = 'live_memory'; return None
                minimum_scratch = float(self.pool.get('limits', {}).get('minimum_scratch_free_gib', 0)) * GIB
                if shutil.disk_usage(self.local).free < request['scratch'] + minimum_scratch:
                    self.wait_reason = 'live_scratch'; return None
                room, why, _ = self.queue.storage_room(live, request['persistent'])
                if not room:
                    self.wait_reason = why; return None
                remaining = self.deadline - time.time() - self.options['drain_seconds']
                if remaining<=0 or self.stopping:
                    self.wait_reason='deadline';return None
                estimate = request['estimated_seconds'] or self.history.get(history_key(node), 0)
                if estimate and estimate > remaining:
                    self.wait_reason = 'deadline_estimate'; return None
                cpus, gpus = slot
                row = dict(version=1, node=node['id'], node_identity=identity(node),
                    pool=self.name, dispatcher=self.id, allocation_id=self.allocation_id,
                    hostname=self.hostname, cpus=cpus, gpus=gpus, reservation=request,
                    group=request['group'], status='claimed', started_at=time.time(),
                    concurrency_tags=request['concurrency_tags'],
                    history_key=history_key(node),task=node['task'],stage=node['stage'],
                    backend=node['backend'],seed=node['seed'],configuration=node['key'],
                    attempt=previous.get('attempt', 0) + 1, failures=previous.get('failures', 0))
                atomic(path, row)
                admitted = True
                return journal, row
            finally:
                if not admitted:
                    journal.close()

    def launch(self, node, journal, row):
        local = self.local / identity(node['id']); local.mkdir(exist_ok=False)
        log = (self.report_dir / (identity(node['id']) + '-' + str(row['attempt']) + '.log')).open('w')
        python = self.config.get('commands', {}).get('python') or __import__('sys').executable
        argv = [python, '-B', '-m', 'omiclass_runtime.pool_worker',
                '--cpus', ','.join(map(str, row['cpus'])), '--claim-fd', str(journal.fileno()),
                '--manifest', str(self.manifest), '--node', node['id']]
        env = dict(os.environ, OMICLASS_POOL_SCRATCH=str(local),
                   CUDA_VISIBLE_DEVICES=','.join(row['gpus']), PYTHONDONTWRITEBYTECODE='1')
        # Each worker is a fresh process. Its affinity and SLURM CPU count cap
        # existing nested parallelism; allocation-level thread settings cannot leak.
        try:
            process = self.popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, pass_fds=(journal.fileno(),))
        except BaseException:
            log.close(); shutil.rmtree(local); self.queue.finish(node, journal, 'failed', {})
            raise
        row.update(pid=process.pid, status='running')
        atomic(self.queue.path(node).with_suffix('.json'), row)
        self.running[node['id']] = dict(node=node, process=process, journal=journal,
            row=row, log=log, scratch=local, metrics=dict(samples=0,
            peak_worker_tree_rss_bytes=0, peak_worker_tree_pss_bytes=0,
            peak_scratch_bytes=0, peak_persistent_bytes=0, cpu_seconds=0,
            peak_gpu_vram_bytes=None, gpu_utilization_sum=0, gpu_samples=0,
            measurement_errors=0), stop_reason=None, signalled_at=None)
        self.last_activity = time.time()

    def warn(self, item, reason):
        if item['signalled_at'] is not None:
            return
        item['signalled_at'] = time.time(); item['stop_reason'] = reason
        try:
            os.kill(item['process'].pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass

    def sample(self, item):
        observed = usage(item['process'].pid, item['row']['gpus']); m = item['metrics']
        m['samples'] += 1; m['measurement_errors'] += observed['measurement_errors']
        for source, target in [('rss_bytes', 'peak_worker_tree_rss_bytes'),
                               ('pss_bytes', 'peak_worker_tree_pss_bytes'), ('cpu_seconds', 'cpu_seconds')]:
            m[target] = max(m[target], observed[source])
        scratch = measure_paths([item['scratch']])['allocated_bytes']
        m['peak_scratch_bytes'] = max(m['peak_scratch_bytes'], scratch)
        paths = [node_directory(self.config, item['node'])]
        life = paths[0] / 'lifecycle.json'
        if life.is_file():
            record = read(life); paths.extend(record[k] for k in ('checkpoint', 'cache','logs'))
        attributed=paths[0]/'resource_paths.json'
        if attributed.is_file():
            paths.extend(read(attributed).get('paths',[]))
        if item['node'].get('seed_root') and item['node'].get('job'):
            paths.append(Path(item['node']['seed_root']) / item['node'].get('lane', 'gpu') / item['node']['job']['id'])
        if item['node']['stage']=='prepare' and item['node'].get('seed_root'):
            paths.append(Path(item['node']['seed_root'])/'shared')
        if item['node']['stage'].startswith('predict'):
            n=item['node']
            parent=Path(self.config['roots']['results'])/n['task']/'predictions_v1'/self.config['run_tag']/('seed_'+str(n['seed']))/n.get('lane','gpu')
            paths.append(parent/n['key'])
            paths.extend(parent.glob(n['key']+'.interrupted-*'))
        m['peak_persistent_bytes'] = max(m['peak_persistent_bytes'], measure_paths(paths)['allocated_bytes'])
        vram = observed['gpu_vram_bytes']
        if vram is not None:
            m['peak_gpu_vram_bytes'] = max(m['peak_gpu_vram_bytes'] or 0, vram)
        util = observed['gpu_utilization_percent']
        if util is not None:
            m['gpu_samples'] += 1; m['gpu_utilization_sum'] += util
        request = item['row']['reservation']
        if observed['rss_bytes'] > request['memory']:
            self.warn(item, 'worker_memory_reservation_exceeded')
        if request['scratch'] and scratch > request['scratch']:
            self.warn(item, 'worker_scratch_reservation_exceeded')

    def reap(self):
        now = time.time()
        for key, item in list(self.running.items()):
            process = item['process']; code = process.poll()
            if code is None:
                if item['signalled_at'] is not None and now - item['signalled_at'] > self.options['terminate_seconds']:
                    try:
                        os.killpg(process.pid, signal.SIGKILL if now - item['signalled_at'] > 2 * self.options['terminate_seconds'] else signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                continue
            # The worker may already have reaped its native children; preserve
            # its existing high-water measurements alongside dispatcher samples.
            measurement = node_directory(self.config, item['node']) / 'measurements.json'
            self.sample(item)  # include published products of short-lived stages
            m = item['metrics']
            if measurement.is_file():
                stage = read(measurement); m['stage_measurements'] = stage
                m['cpu_seconds'] = max(m['cpu_seconds'], stage.get('worker_tree_cpu_seconds',stage.get('process_cpu_seconds', 0)))
                sampled = stage.get('sampled', {})
                m['peak_worker_tree_rss_bytes'] = max(m['peak_worker_tree_rss_bytes'], sampled.get('peak_owned_tree_rss_bytes', 0))
                m['peak_scratch_bytes'] = max(m['peak_scratch_bytes'], sampled.get('peak_local_scratch_allocated_bytes', 0))
            m.update(wall_seconds=now-item['row']['started_at'], returncode=code,
                     stop_reason=item['stop_reason'], cpu_capacity=item['row']['reservation']['cpus'])
            m['cpu_utilization_percent'] = 100*m['cpu_seconds']/max(.001,m['wall_seconds'])/m['cpu_capacity']
            m['mean_gpu_utilization_percent'] = m['gpu_utilization_sum']/m['gpu_samples'] if m['gpu_samples'] else None
            valid = self.verified(item['node'])
            state_path=node_directory(self.config,item['node'])/'state.json'
            state=read(state_path) if state_path.is_file() else {}
            m['product_cache_hits']=sum(bool(p.get('reused')) for p in state.get('result',{}).get('products',[]))
            m['checkpoint_cache_hits']=0
            lifecycle=node_directory(self.config,item['node'])/'lifecycle.json'
            if lifecycle.is_file():
                progress=Path(read(lifecycle)['logs'])/'progress.jsonl'
                if progress.is_file():
                    import json
                    for line in progress.read_text().splitlines():
                        try:m['checkpoint_cache_hits']+=json.loads(line).get('event')=='cache_hit'
                        except ValueError:pass  # an interrupted final log line is not a receipt
            m['cache_hits']=m['product_cache_hits']+m['checkpoint_cache_hits']
            exceeded=item['stop_reason'] in {'worker_memory_reservation_exceeded','worker_scratch_reservation_exceeded'}
            status = 'complete' if valid else 'failed' if exceeded else 'interrupted' if code == 75 or item['stop_reason'] else 'failed'
            # A dead main process can leave native children alive. Kill its own
            # session before releasing reservations or deleting local scratch.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            item['log'].close()
            self.queue.finish(item['node'], item['journal'], status, m)
            shutil.rmtree(item['scratch'])
            del self.running[key]; self.last_activity = now
            if valid:
                key=item['row']['history_key']
                self.history[key] = max(self.history.get(key, 0), m['wall_seconds'])

    def run(self):
        if any(n.get('consume_only') and not self.verified(n) for n in self.graph['nodes']):
            raise ValueError('Prediction-only source prerequisites are not certified; no source training was scheduled')
        initialize(self.config)
        from omiclass.utils.scratch import validate_root
        validate_root(self.config['roots']['scratch'])
        self.queue = Queue(self.graph)
        self.capacity = detect(self.pool, self.config['roots']['scratch'])
        if self.pool['kind'] == 'gpu' and not self.capacity['gpus']:
            raise ValueError('GPU pool requires an actual CUDA_VISIBLE_DEVICES allocation')
        self.history = self.history_values()
        self.local = Path(tempfile.mkdtemp(prefix='allocation-', dir=self.config['roots']['scratch']))
        self.report_dir = self.queue.root / 'allocations' / self.id
        try:
            self.report_dir.mkdir(parents=True)
            atomic(self.report_dir/'capacity.json', self.capacity)
        except BaseException:
            shutil.rmtree(self.local)
            raise
        previous = {}
        def stop(number, frame):
            self.stopping = True
            if self.interrupt_at is None:
                self.interrupt_at = time.time()
        for number in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            previous[number] = signal.signal(number, stop)
        outcome = 'drained'
        try:
            while True:
                self.reap()
                now = time.time()
                if now-self.last_sample >= self.options['sample_seconds']:
                    for item in self.running.values():
                        self.sample(item)
                    if measure_paths([self.local])['allocated_bytes']>self.capacity['scratch']:
                        self.wait_reason='allocation_scratch_limit'
                        for item in self.running.values():self.warn(item,'worker_scratch_reservation_exceeded')
                    self.last_sample = now
                with lock(self.queue.root/'admission.lock'):
                    room, reason, storage = self.queue.storage_room([], force=False)
                if not room:
                    self.wait_reason = reason
                    for item in self.running.values():
                        self.warn(item, reason)
                cancelled = cancel_path(self.graph).exists()
                if cancelled or now >= self.deadline-self.options['drain_seconds']:
                    self.stopping = True
                if cancelled or self.interrupt_at is not None or now >= self.deadline-2*self.options['terminate_seconds']:
                    for item in self.running.values():
                        self.warn(item, 'cancelled' if cancelled else 'deadline_or_signal')
                pending = self.unfinished()
                if not pending and not self.running:
                    outcome = 'complete'; break
                if self.stopping and not self.running:
                    outcome = 'cancelled' if cancelled else 'drained'; break
                if not self.stopping and room:
                    for node in self.ready(pending):
                        if node['id'] in self.running:
                            continue
                        claimed = self.claim(node)
                        if claimed:
                            self.launch(node, *claimed)
                if not self.running:
                    # GPU allocations are released when every GPU stage is done,
                    # even while CPU consumers remain. Until then they must wait
                    # for CPU prerequisites, including third-cohort source fits.
                    timeout = self.options['idle_timeout_seconds']
                    if timeout and now-self.last_activity >= timeout:
                        outcome = 'idle_timeout'; break
                    if not room:
                        outcome = self.wait_reason; break
                    ready = self.ready(pending)
                    if ready and all(reservation(self.config,n)['memory'] > self.capacity['memory'] or
                            reservation(self.config,n)['cpus'] > len(self.capacity['cpus']) or
                            reservation(self.config,n)['scratch'] > self.capacity['scratch'] or
                            reservation(self.config,n)['gpus'] > len(self.capacity['gpus']) for n in ready):
                        outcome = 'unschedulable'; break
                    if ready and not self.queue.live():
                        exhausted=[]
                        for n in ready:
                            path=self.queue.path(n).with_suffix('.json')
                            exhausted.append(path.is_file() and read(path).get('failures',0)>=int(self.options['max_attempts']))
                        if all(exhausted):
                            outcome='retry_limit';break
                        remaining=self.deadline-now-self.options['drain_seconds']
                        estimates=[reservation(self.config,n)['estimated_seconds'] or self.history.get(history_key(n),0) for n in ready]
                        if all(estimate and estimate>remaining for estimate in estimates):
                            outcome='drained';break
                        if self.wait_reason in ('persistent_budget','persistent_free_space'):
                            outcome=self.wait_reason;break
                atomic(self.report_dir/'status.json', dict(pool=self.name, dispatcher=self.id,
                    allocation_id=self.allocation_id, hostname=self.hostname, running=list(self.running),
                    capacity=self.capacity,
                    pending=len(pending), status='draining' if self.stopping else 'running',
                    wait_reason=self.wait_reason, storage=storage, updated_at=now))
                time.sleep(self.options['poll_seconds'])
        finally:
            # On an unexpected controller error, leave no untracked work. On
            # SIGKILL the inherited claim still protects any surviving worker.
            for item in self.running.values():
                try:
                    os.killpg(item['process'].pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            for item in self.running.values():
                try:
                    item['process'].wait(timeout=self.options['terminate_seconds'])
                except subprocess.TimeoutExpired:
                    os.killpg(item['process'].pid, signal.SIGKILL); item['process'].wait()
            self.reap()
            for number, old in previous.items():
                signal.signal(number, old)
            shutil.rmtree(self.local)
        result = dict(status=outcome, pool=self.name, dispatcher=self.id,
                      remaining=len(self.unfinished()), verified_completed=len(self.done),capacity=self.capacity, wait_reason=self.wait_reason)
        atomic(self.report_dir/'status.json', result)
        return result
