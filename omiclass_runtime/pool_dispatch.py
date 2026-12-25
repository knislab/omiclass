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
from .pool_queue import Queue, cancel_path, complete, directory, measure_paths, try_lock, validate_dag, execution_identity
from .profiles import GIB,seconds
from .pool_index import Index,scope,current,profile,reservation
from .stages import initialize, node_directory
from .pool_policy import terminal, fair_order, memory_charge, estimate_remaining
from .shared_fs import paths,exists,is_file,disk_usage
from .verification_cache import VerificationBusy


def gpu_key(device,namespace):
    return ('uuid',device) if device.startswith(('GPU-','MIG-')) else (namespace,device)


def reservation_signature(rows,hostname):
    return identity(sorted((r['node'],r.get('allocation_id'),r.get('cpus',[]),r.get('gpus',[]),
        r.get('gpu_namespace','host')) for r in rows if r.get('hostname')==hostname))


def accepts(pool_name, pool, node, resource):
    kind = 'gpu' if node.get('requires_gpu') else 'cpu'
    requested = resource.get('pool')
    gpu_type = resource.get('gpu_type')
    candidates=[requested] if isinstance(requested,str) else requested
    return (pool['kind'] == kind and (not candidates or pool_name in candidates) and
            (not gpu_type or gpu_type == pool.get('allocation', {}).get('gpu_type')))


def history_key(node):
    job = node.get('job') or node.get('source_job') or {}
    return '/'.join((node['task'], node['stage'], job.get('id', node['backend'])))


def fits(capacity, live, request, *, hostname, allocation_id):
    local = [r for r in live if r.get('hostname') == hostname]
    same = [r for r in local if r.get('allocation_id') == allocation_id]
    busy_cpus = {c for r in local for c in r.get('cpus', [])}
    busy_gpus = {gpu_key(g,r.get('gpu_namespace',capacity.get('gpu_namespace','host')
        if r.get('allocation_id')==allocation_id else 'host')) for r in local for g in r.get('gpus', [])}
    cpus = [c for c in capacity['cpus'] if c not in busy_cpus]
    gpus = [g for g in capacity['gpus'] if gpu_key(g,capacity.get('gpu_namespace','host')) not in busy_gpus]
    if len(cpus) < request['cpus'] or len(gpus) < request['gpus']:
        return None
    for key in ('memory', 'scratch'):
        if sum(memory_charge(r) if key=='memory' else max(r['reservation'][key],
                int(r.get('observed_scratch',0)*1.2)) for r in same) + request[key] > capacity[key]:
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
        self.runtime_identity=None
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
        self.served = {}; self.blocked = {}; self.pressure_since = None
        self.record_snapshot=None
        self.ready_since={}
        validate_dag(graph)
        self._index=None
        self.cpu_time_total=0;self.util_at=time.monotonic();self.util_total=0
        self.utilization={};self.scratch_history={}
        self.initializing=True;self._released=False;self.budget_acquired=False
        self.started_at=time.time();self.last_startup_report=0

    @property
    def index(self):
        if self._index is None:self._index=Index(self.graph)
        return self._index

    def initializing_status(self,phase):
        self.phase=phase;self.last_startup_report=time.monotonic()
        verifier=self._index.verification if self._index else None
        atomic(self.report_dir/'status.json',dict(status='initializing',pool=self.name,dispatcher=self.id,
            hostname=self.hostname,allocation_id=self.allocation_id,graph_identity=self.graph['identity'],
            initialization_phase=phase,updated_at=time.time(),elapsed_seconds=time.time()-self.started_at,
            verification=dict(payload_hashes=verifier.hashes if verifier else 0,
                payload_bytes_hashed=verifier.bytes_hashed if verifier else 0,
                shared_completion_hits=verifier.shared_stage_hits if verifier else 0),
            cpu_utilization=dict(allocated_cpus=len(os.sched_getaffinity(0)),reserved_cpus=0,
                busy_cpu_equivalents=0,worker_cpu_utilization_percent=0,sample_window_seconds=0)))

    def service(self):
        self.leases()
        if self.initializing:
            if self.stopping:
                from .signals import InterruptedRun
                raise InterruptedRun('Allocation stopped during initialization')
            if time.monotonic()-self.last_startup_report>=2:self.initializing_status(self.phase)

    def verified(self, node,*,fresh=False):
        if self.runtime_identity is None:
            from .provenance import runtime_identity
            self.runtime_identity=runtime_identity(self.config)
        value=self.index.verification.check(node,self.runtime_identity,fresh=fresh)
        if value:
            self.done.add(node['id'])
        else:self.done.discard(node['id'])
        return value

    def unfinished(self):
        if current(self.graph) is not None and self.index._snapshot is not None:
            return [n for n in self.allowed if n['id'] not in self.index.snapshot.done]
        return [n for n in self.graph['nodes'] if n['availability'] != 'blocked' and
                accepts(self.name, self.pool, n, profile(self.config, n)) and not self.verified(n)]

    def ready(self, pending):
        ready = []
        devices=sum(p.get('allocation',{}).get('gpus',0)*p.get('allocations',1)
                    for p in self.options['pools'].values() if p['kind']=='gpu')
        prefetched=(sum(bool(self.nodes[key].get('requires_gpu')) for key in self.index.snapshot.ready
                        if key not in self.blocked) if current(self.graph) is not None else 0)
        compute_first=bool(devices and prefetched>=2*devices)
        for node in pending:
            if node.get('consume_only'):
                continue  # never manufacture a prediction-only source fit
            eligible=(node['id'] in self.index.snapshot.ready and node['id'] not in self.index.snapshot.claimed if current(self.graph) is not None else
                      all(self.verified(self.nodes[dep]) for dep in node['dependencies']))
            if eligible:
                if node['id'] not in self.blocked:ready.append(node)
        now=time.time()
        if hasattr(self,'queue') and any(n['id'] not in self.ready_since for n in ready):
            path=self.queue.root/'ready-times.json'
            with lock(path.with_suffix('.lock')):
                self.ready_since=read(path) if path.exists() else {}
                for n in ready:self.ready_since.setdefault(n['id'],now)
                atomic(path,self.ready_since)
        else:
            for node in ready:self.ready_since.setdefault(node['id'],now)
        return fair_order(ready,self.records(),self.served,
            lambda n:(min(-1,reservation(self.config,n)['priority']) if compute_first and
                      n['stage'] in {'normalize','predict-normalize'} else reservation(self.config,n)['priority'])+
                int((now-self.ready_since[n['id']])/
                max(1,self.options['fairness_seconds']))*self.options['fairness_priority_step'],
            lambda n:reservation(self.config,n)['estimated_seconds'] or self.history.get(history_key(n),0))

    def records(self,refresh=False):
        if not hasattr(self,'queue'):return {}
        if current(self.graph) is not None:
            self.record_snapshot=self.index.snapshot.records() if refresh or self.record_snapshot is None else self.record_snapshot
            return self.record_snapshot
        if refresh or self.record_snapshot is None:
            self.record_snapshot={n['id']:read(self.queue.path(n).with_suffix('.json')) for n in self.graph['nodes']
                if n['id'] not in self.done and self.queue.path(n).with_suffix('.json').is_file()}
            if self.config.get('recovery'):
                from .stage_adoption import history
                for n in self.graph['nodes']:
                    if n['id'] not in self.record_snapshot:self.record_snapshot[n['id']]=history(self.graph,n)
        return self.record_snapshot

    def history_values(self):
        values = {}
        self.memory_history={}
        for number,path in enumerate(paths(directory(self.graph)/'claims','*.json')):
            if number%32==0 and hasattr(self,'report_dir'):self.service()
            record = read(path)
            metrics=record.get('metrics',{})
            peak=max(metrics.get('peak_worker_tree_pss_bytes',0),metrics.get('peak_worker_tree_rss_bytes',0))
            group=record.get('history_key')
            if group and record.get('status')=='complete':
                self.memory_history[group]=max(self.memory_history.get(group,0),int(peak*1.5))
                self.scratch_history[group]=max(self.scratch_history.get(group,0),int(metrics.get('peak_scratch_bytes',0)*2))
            if record.get('status') == 'complete':
                group = record.get('history_key')
                values[group] = max(values.get(group, 0), record.get('metrics', {}).get('wall_seconds', 0))
        return values

    def resource_estimate(self,node,resource):
        row=self.records().get(node['id'],{})
        metric='peak_worker_tree_pss_bytes' if resource=='memory' else 'peak_scratch_bytes'
        baseline=reservation(self.config,node)[resource]
        history=getattr(self,'memory_history' if resource=='memory' else 'scratch_history',{})
        learned=history.get(history_key(node))
        if learned is not None:
            # Only a successful identical task/configuration may refine a guess.
            # Larger observed peaks always win; allocation pressure guards remain.
            floor=max(GIB,baseline//4) if resource=='memory' else max(GIB//4,baseline//8)
            floor=min(baseline,floor)
            baseline=max(floor,learned)
        return max(baseline,int(row.get('metrics',{}).get(metric,0)*1.5))

    def verify_dependencies(self,node):
        ancestors=set();todo=list(node['dependencies'])
        while todo:
            key=todo.pop()
            if key in ancestors:continue
            ancestors.add(key);parent=self.nodes[key]
            if not self.verified(parent):raise ValueError('Verified upstream dependency changed: '+key)
            todo.extend(parent['dependencies'])
        for path,digest in node.get('inputs',{}).items():
            if self.index.verification.checksum(path)!=digest:raise ValueError('Scientific input changed: '+path)

    def claim(self, node):
        try:return self._claim(node)
        except VerificationBusy:
            self.wait_reason='verification_pending'
            return None

    def _claim(self, node):
        if self.deadline-time.time()-self.options['drain_seconds']<=0:
            self.wait_reason='deadline';return None
        request = dict(reservation(self.config, node))
        request['memory']=self.resource_estimate(node,'memory')
        request['scratch']=self.resource_estimate(node,'scratch')
        if request['cpus']>len(self.capacity['cpus']):
            self.wait_reason='resource_reservations';return None
        request = dict(request, maximum_cpus=request['cpus'], cpus=1)
        # A rejection using our own current reservations is safe without taking
        # the shared lock. Cross-allocation ownership is rechecked under lock.
        own=[item['row'] for item in self.running.values()]
        if fits(self.capacity,own,request,hostname=self.hostname,allocation_id=self.allocation_id) is None:
            self.wait_reason='resource_reservations';return None
        cancelled=cancel_path(self.graph)
        if self.stopping or exists(cancelled) or self.verified(node):return None
        prior=node_directory(self.config,node)/'state.json'
        if prior.is_file() and read(prior).get('status')=='complete':
            # The worker can publish completion after the readiness snapshot or
            # a cached negative lookup. Verify a fresh snapshot before calling
            # that normal transition corruption. Never retrain completed work.
            if self.verified(node,fresh=True):
                self.index.snapshot.change(node['id'],True)
                return None
            if read(prior).get('status')!='complete':return None
            reason=self.index.verification.errors.get(node['id'],'receipt/state/input verification failed')
            raise ValueError('Completed scientific stage failed verification; preserve its outputs: '+node['id']+'; '+reason)
        # Readiness can reuse historical proofs without a global payload walk.
        # Before consumption, validate only this candidate's actual ancestry.
        self.verify_dependencies(node)
        state_path=node_directory(self.config,node)/'state.json'
        from .pool_verify import generation
        before=generation(state_path) if exists(state_path) else None
        available=memory_bounds()[1];scratch_free=disk_usage(self.local).free
        storage=self.queue.storage()
        free=min(disk_usage(self.config['roots'][key]).free for key in
                 ('results','intermediates','artifacts','cache','checkpoints','logs'))
        with lock(self.queue.root / 'admission.lock'):
            if self.stopping or exists(cancelled):
                return None
            journal = try_lock(self.queue.path(node).with_suffix('.lock'))
            if journal is None:
                return None
            admitted = False
            try:
                after=generation(state_path) if exists(state_path) else None
                if after!=before:return None  # Reverify outside the lock next pass.
                if state_path.is_file() and read(state_path).get('status')=='complete':
                    self.wait_reason='completion_published'
                    return None  # Fresh content verification happens outside admission.lock.
                path = self.queue.path(node).with_suffix('.json')
                previous = read(path) if is_file(path) else self.records().get(node['id'],{})
                prior_memory=previous.get('metrics',{}).get('peak_worker_tree_pss_bytes',0)
                request['memory']=max(request['memory'],int(prior_memory*1.2))
                from .pool_continuation import failures
                if failures(self.graph,previous,node['id']) >= int(self.options['max_attempts']):
                    self.wait_reason = 'retry_limit'; return None
                if previous.get('status') == 'failed' and time.time() - previous.get('finished_at', 0) < self.options['retry_delay_seconds']:
                    return None
                live = self.queue.live()
                # Our newly acquired empty claim is not published yet; live()
                # sees it only on later polls, after the journal is atomic.
                live = [r for r in live if r.get('node') != node['id']]
                same = [r for r in live if r.get('allocation_id') == self.allocation_id]
                if len(same) >= self.pool.get('limits', {}).get('max_concurrent', len(self.capacity['cpus'])):
                    return None
                slot = fits(self.capacity, live, request, hostname=self.hostname, allocation_id=self.allocation_id)
                if slot is None:
                    self.wait_reason = 'resource_reservations'; return None
                if request['memory'] > available:
                    self.wait_reason = 'live_memory'; return None
                minimum_scratch = float(self.pool.get('limits', {}).get('minimum_scratch_free_gib', 0)) * GIB
                promised=sum(max(0,r['reservation']['scratch']-r.get('observed_scratch',0))
                    for r in live if r.get('hostname')==self.hostname)
                if scratch_free-promised < request['scratch'] + minimum_scratch:
                    self.wait_reason = 'live_scratch'; return None
                room, why, _ = self.queue.storage_room(live, request['persistent'],current=storage,free=free)
                if not room:
                    self.wait_reason = why; return None
                remaining = self.deadline - time.time() - self.options['drain_seconds']
                if remaining<=0 or self.stopping:
                    self.wait_reason='deadline';return None
                estimate = estimate_remaining(request,self.history.get(history_key(node),0),previous,
                                               self.options['checkpoint_quantum_seconds'])
                if estimate and estimate > remaining:
                    self.wait_reason = 'deadline_estimate'; return None
                cpus, gpus = slot
                row = dict(version=1, node=node['id'], node_identity=identity(node),
                    pool=self.name, dispatcher=self.id, allocation_id=self.allocation_id,
                    hostname=self.hostname, cpus=cpus, gpus=gpus, reservation=request,
                    gpu_namespace=self.capacity.get('gpu_namespace','host'),
                    group=request['group'], status='claimed', started_at=time.time(),
                    concurrency_tags=request['concurrency_tags'],
                    history_key=history_key(node),task=node['task'],stage=node['stage'],
                    backend=node['backend'],seed=node['seed'],configuration=node['key'],
                    attempt=previous.get('attempt', 0) + 1, failures=previous.get('failures', 0))
                historical=previous.get('recovery_history') or previous.get('history')
                if historical:row['recovery_history']=historical
                atomic(path, row)
                self.queue.register(node)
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
        import json
        from .pool_queue import DURABLE
        env.update(OMICLASS_PHASE_DIRECTORY=str(local),
            OMICLASS_POOL_MAX_CPUS=str(row['reservation']['maximum_cpus']),
            OMICLASS_PHASE_TIMEOUT=str(max(self.options['phase_lease_seconds'],3*self.options['poll_seconds'])),
            OMICLASS_STORAGE_EVENTS=str(self.queue.root/'storage-events.jsonl'),
            OMICLASS_STORAGE_ROOTS=json.dumps([self.config['roots'][k] for k in DURABLE]))
        cache_mb=min(max(0,int(env.get('OMICLASS_MEMORY_CACHE_MB','128'))),
                     int(row['reservation']['memory']*.05/(row['reservation']['maximum_cpus']+2)/1024**2))
        env['OMICLASS_MEMORY_CACHE_MB']=str(cache_mb)
        row['cache_limit_bytes_per_process']=cache_mb*1024**2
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
            peak_scratch_bytes=0, peak_persistent_bytes=None, cpu_seconds=0,
            peak_gpu_vram_bytes=None, gpu_utilization_sum=0, gpu_samples=0,
            measurement_errors=0,leased_core_seconds=0), stop_reason=None, signalled_at=None,
            lease_at=time.time())
        self.last_activity = time.time()
        lane=(node['task'],node['seed']);self.served[lane]=self.served.get(lane,0)+1

    def leases(self):
        """Workers are blocked at a declared safe boundary until this ACK."""
        if not any((item['scratch']/'phase-request.json').exists() and
                   read(item['scratch']/'phase-request.json')['nonce']!=item.get('lease_nonce')
                   for item in self.running.values()):return
        with lock(self.queue.root/'admission.lock'):
            grants=self._leases()
        # Ownership is committed before affinity changes and ACK. Producers
        # are quiescent at this boundary; new cores cannot be taken elsewhere.
        from .metrics import process_tree
        for item,request,cpus in grants:
            for pid in process_tree(item['process'].pid):
                try:
                    for task in Path(f'/proc/{pid}/task').iterdir():
                        try:os.sched_setaffinity(int(task.name),cpus)
                        except ProcessLookupError:pass
                except FileNotFoundError:pass
            context=item['scratch']/'phase-context.json'
            if context.exists():atomic(read(context)['allocation_file'],dict(jobs=len(cpus)))
            atomic(item['scratch']/'phase-grant.json',dict(nonce=request['nonce'],jobs=len(cpus),cpus=cpus))
            item['lease_nonce']=request['nonce']

    def _leases(self):
        grants=[];live=self.queue.live()
        for item in self.running.values():
            path=item['scratch']/'phase-request.json'
            if not path.exists():continue
            request=read(path)
            if request['nonce']==item.get('lease_nonce'):continue
            if request['pid']!=item['process'].pid:raise ValueError('CPU lease owner differs')
            busy={c for row in live if row.get('hostname')==self.hostname and
                  row.get('node')!=item['node']['id'] for c in row.get('cpus',[])}
            available=[c for c in self.capacity['cpus'] if c not in busy]
            count=min(max(1,int(request['jobs'])),item['row']['reservation']['maximum_cpus'],len(available))
            cpus=available[:count]
            if not cpus:continue
            now=time.time()
            item['metrics']['leased_core_seconds']+=(now-item['lease_at'])*len(item['row']['cpus'])
            item['lease_at']=now
            item['row'].update(cpus=cpus,phase=request['phase'])
            atomic(self.queue.path(item['node']).with_suffix('.json'),item['row'])
            for row in live:
                if row.get('node')==item['node']['id']:row['cpus']=cpus
            grants.append((item,request,cpus))
        return grants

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
        self.cpu_time_total+=max(0,m['cpu_seconds']-item.get('accounted_cpu',0))
        item['accounted_cpu']=m['cpu_seconds']
        item['row']['observed_memory']=observed['pss_bytes'] or observed['rss_bytes']
        # Fast monitoring does not recursively traverse persistent outputs.
        # Local scratch reconciliation is separately throttled.
        scratch=item['row'].get('observed_scratch',0)
        if time.time()-item.get('disk_sample_at',0)>=max(30,self.options['storage_sample_seconds']):
            scratch=measure_paths([item['scratch']])['allocated_bytes'];item['disk_sample_at']=time.time()
        m['peak_scratch_bytes'] = max(m['peak_scratch_bytes'], scratch)
        item['row']['observed_scratch']=scratch
        atomic(self.queue.path(item['node']).with_suffix('.json'),item['row'])
        # Persistent accounting is allocation-wide in the background ledger;
        # shared cache bytes must not be charged repeatedly to every worker.
        vram = observed['gpu_vram_bytes']
        if vram is not None:
            m['peak_gpu_vram_bytes'] = max(m['peak_gpu_vram_bytes'] or 0, vram)
        util = observed['gpu_utilization_percent']
        if util is not None:
            m['gpu_samples'] += 1; m['gpu_utilization_sum'] += util
        # Estimates guide admission. Only whole-allocation pressure may stop a
        # healthy worker; exceeding an initial reservation is not a failure.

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
            self.index.verification.memo.pop(item['node']['id'],None)
            self.index.verification.versions.pop(str(node_directory(self.config,item['node'])/'state.json'),None)
            try:valid=self.verified(item['node'])
            except VerificationBusy:
                self.wait_reason='verification_pending'
                continue  # Keep the existing claim and reap after a stable read.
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
            self.cpu_time_total+=max(0,m['cpu_seconds']-item.get('accounted_cpu',0))
            item['accounted_cpu']=m['cpu_seconds']
            m.update(wall_seconds=now-item['row']['started_at'], returncode=code,
                     stop_reason=item['stop_reason'], cpu_capacity=item['row']['reservation']['maximum_cpus'])
            m['leased_core_seconds']+=(now-item['lease_at'])*len(item['row']['cpus'])
            m['cpu_utilization_percent'] = 100*m['cpu_seconds']/max(.001,m['leased_core_seconds'])
            m['mean_gpu_utilization_percent'] = m['gpu_utilization_sum']/m['gpu_samples'] if m['gpu_samples'] else None
            state_path=node_directory(self.config,item['node'])/'state.json'
            state=read(state_path) if state_path.is_file() else {}
            m['product_cache_hits']=sum(bool(p.get('reused')) for p in state.get('result',{}).get('products',[]))
            m['checkpoint_cache_hits']=0
            lifecycle=node_directory(self.config,item['node'])/'lifecycle.json'
            if lifecycle.is_file():
                log_directory=Path(read(lifecycle)['logs'])
                summary_path=log_directory/'progress_summary.json'
                progress=log_directory/'progress.jsonl'
                if summary_path.is_file():
                    summary=read(summary_path);execution=summary.get('execution',{})
                    fallback=sum(v for k,v in summary.get('counts',{}).items() if k=='cache_hit' or k.startswith('cache_hit:'))
                    m['checkpoint_cache_hits']=execution.get('total:cache_hit',fallback)
                    m['legacy_cache_hits']=execution.get('total:verified_legacy_cache_hit',0)
                    m['optimizer_fold_reuse']=execution.get('total:optimizer_fold_reused',0)
                    m['execution_telemetry']=execution
                elif progress.is_file():
                    import json
                    for line in progress.read_text().splitlines():
                        try:m['checkpoint_cache_hits']+=json.loads(line).get('event')=='cache_hit'
                        except ValueError:pass  # an interrupted final log line is not a receipt
            m['cache_hits']=m['product_cache_hits']+m['checkpoint_cache_hits']+m.get('legacy_cache_hits',0)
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
                self.scratch_history[key]=max(self.scratch_history.get(key,0),int(m['peak_scratch_bytes']*2))
            key=item['row']['history_key']
            if valid:self.memory_history[key]=max(self.memory_history.get(key,0),int(max(m['peak_worker_tree_pss_bytes'],m['peak_worker_tree_rss_bytes'])*1.5))

    def run(self):
        from .signals import InterruptedRun
        self.report_dir=directory(self.graph)/'allocations'/self.id
        report_ready=False
        previous={}
        def stop(number,frame):
            self.stopping=True
            if self.interrupt_at is None:self.interrupt_at=time.time()
        for number in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):previous[number]=signal.signal(number,stop)
        try:
            initialize(self.config)
            self.report_dir.mkdir(parents=True,exist_ok=True);report_ready=True
            self.initializing_status('source_and_runtime')
            print('Allocation '+self.allocation_id+': initializing source/runtime and shared verification evidence',flush=True)
            from .stage_adoption import guard
            guard(self.graph)
            from .provenance import runtime_identity,source_inventory
            self.runtime_identity=runtime_identity(self.config)
            if self.graph.get('source_manifest') and source_inventory(self.config['source_root'])!=self.graph['source_manifest']:
                raise ValueError('Source changed since planning; create a new plan before dispatch')
            self.service()
            self.index.verification.service=self.service
            self.index.verification.cancelled=lambda:self.initializing and self.stopping
            with scope(self.graph,self.index):return self._run()
        except VerificationBusy as error:
            result=dict(status='verification_deferred',pool=self.name,dispatcher=self.id,hostname=self.hostname,
                allocation_id=self.allocation_id,graph_identity=self.graph['identity'],
                wait_reason='verification_pending',reason=str(error),updated_at=time.time())
            atomic(self.report_dir/'status.json',result)
            return result
        except InterruptedRun:
            result=dict(status='drained',pool=self.name,dispatcher=self.id,hostname=self.hostname,
                allocation_id=self.allocation_id,graph_identity=self.graph['identity'],
                wait_reason='startup_signal',updated_at=time.time())
            atomic(self.report_dir/'status.json',result)
            return result
        except BaseException as error:
            if report_ready:
                atomic(self.report_dir/'status.json',dict(status='failed',pool=self.name,dispatcher=self.id,
                    allocation_id=self.allocation_id,hostname=self.hostname,graph_identity=self.graph['identity'],
                    reason=str(error),updated_at=time.time()))
            raise
        finally:
            if not self._released:
                if hasattr(self,'ledger'):self.ledger.close()
                if self.budget_acquired:self.budget.finish()
                if hasattr(self,'local'):shutil.rmtree(self.local,ignore_errors=True)
            for number,handler in previous.items():signal.signal(number,handler)

    def _run(self):
        if self.config.get('continuation'):
            from .pool_continuation import guard
            guard(self.graph,full=False)
        self.service()
        if any(n.get('consume_only') and not self.verified(n) for n in self.graph['nodes']):
            raise ValueError('Prediction-only source prerequisites are not certified; no source training was scheduled')
        from omiclass.utils.scratch import validate_root
        validate_root(self.config['roots']['scratch'])
        self.queue = Queue(self.graph)
        from .storage_ledger import Ledger
        from .allocation_budget import Budget
        self.budget=Budget(self.graph,self.name,self.allocation_id);self.budget.acquire();self.budget_acquired=True
        self.ledger=Ledger(self.queue)
        self.capacity = detect(self.pool, self.config['roots']['scratch'])
        if self.pool['kind'] == 'gpu' and not self.capacity['gpus']:
            raise ValueError('GPU pool requires an actual CUDA_VISIBLE_DEVICES allocation')
        self.history = self.history_values()
        self.allowed=[n for n in self.graph['nodes'] if n['availability']!='blocked' and
                      accepts(self.name,self.pool,n,profile(self.config,n))]
        self.local = Path(tempfile.mkdtemp(prefix='allocation-', dir=self.config['roots']['scratch']))
        try:
            atomic(self.report_dir/'capacity.json', self.capacity)
        except BaseException:
            shutil.rmtree(self.local)
            raise
        outcome = 'drained'
        self.initializing_status('dependency_frontier')
        self.last_activity=time.time()  # Startup verification is not an idle-work interval.
        try:
            while True:
                self.reap()
                self.leases()
                self.index.verification.service=self.service
                now = time.time()
                if now-self.last_sample >= self.options['sample_seconds']:
                    for item in self.running.values():
                        self.sample(item)
                    if sum(i['row'].get('observed_scratch',0) for i in self.running.values())>self.capacity['scratch']:
                        self.wait_reason='allocation_scratch_limit'
                        if self.running:
                            victim=max(self.running.values(),key=lambda i:i['row'].get('observed_scratch',0))
                            self.warn(victim,'allocation_scratch_pressure')
                    self.last_sample = now
                    owned=sum(i['row'].get('observed_memory',0) for i in self.running.values())
                    pressure=owned>self.capacity['memory'] or memory_bounds()[1]<max(GIB,int(self.capacity['memory']*.02))
                    self.pressure_since=(self.pressure_since or now) if pressure else None
                    if self.pressure_since and now-self.pressure_since>=self.options['memory_pressure_seconds'] and self.running:
                        victim=max(self.running.values(),key=lambda i:i['row'].get('observed_memory',0))
                        self.warn(victim,'allocation_memory_pressure')
                with lock(self.queue.root/'admission.lock'):
                    room, reason, storage = self.queue.storage_room([], force=False)
                if not room:
                    self.wait_reason = reason
                    for item in self.running.values():
                        self.warn(item, reason)
                cancelled = exists(cancel_path(self.graph))
                if cancelled or now >= self.deadline-self.options['drain_seconds']:
                    self.stopping = True
                if cancelled or self.interrupt_at is not None or now >= self.deadline-2*self.options['terminate_seconds']:
                    for item in self.running.values():
                        self.warn(item, 'cancelled' if cancelled else 'deadline_or_signal')
                snapshot=self.index.snapshot.refresh();self.done=set(snapshot.done)
                if self.initializing:
                    self.service();self.initializing=False
                    print('Allocation '+self.allocation_id+': verification frontier ready; admitting useful work',flush=True)
                for row in snapshot.changed_claims:
                    if row.get('status')!='complete' or not row.get('history_key'):continue
                    key=row['history_key'];metric=row.get('metrics',{})
                    peak=max(metric.get('peak_worker_tree_pss_bytes',0),metric.get('peak_worker_tree_rss_bytes',0))
                    self.memory_history[key]=max(self.memory_history.get(key,0),int(peak*1.5))
                    self.scratch_history[key]=max(self.scratch_history.get(key,0),int(metric.get('peak_scratch_bytes',0)*2))
                    self.history[key]=max(self.history.get(key,0),metric.get('wall_seconds',0))
                snapshot.changed_claims.clear()
                pending = self.unfinished()
                self.record_snapshot=snapshot.claims
                self.blocked=snapshot.blocked(int(self.options['max_attempts']))
                if not pending and not self.running:
                    outcome = 'complete'; break
                if self.stopping and not self.running:
                    outcome = 'cancelled' if cancelled else 'drained'; break
                if not self.stopping and room:
                    serviced=time.monotonic()
                    for node in self.ready(pending):
                        if time.monotonic()-serviced>=.05:
                            self.reap();self.leases();serviced=time.monotonic()
                        if len(self.running)>=self.pool.get('limits',{}).get('max_concurrent',len(self.capacity['cpus'])):break
                        if node['id'] in self.running:
                            continue
                        claimed = self.claim(node)
                        if claimed:
                            self.launch(node, *claimed)
                if not self.running:
                    if pending and all(n['id'] in self.blocked for n in pending):
                        outcome=('retry_limit' if all(self.blocked[n['id']]=='retry_limit' for n in pending)
                                 else 'terminal_dependencies');break
                    # GPU allocations are released when every GPU stage is done,
                    # even while CPU consumers remain. Until then they must wait
                    # for CPU prerequisites, including third-cohort source fits.
                    if not room and self.wait_reason!='storage_initializing':
                        outcome = self.wait_reason; break
                    ready = self.ready(pending)
                    if ready and all(self.resource_estimate(n,'memory') > self.capacity['memory'] or
                            reservation(self.config,n)['cpus'] > len(self.capacity['cpus']) or
                            self.resource_estimate(n,'scratch') > self.capacity['scratch'] or
                            reservation(self.config,n)['gpus'] > len(self.capacity['gpus']) for n in ready):
                        outcome = 'unschedulable'; break
                    timeout = self.options['idle_timeout_seconds']
                    if timeout and now-self.last_activity >= timeout:
                        outcome='resource_blocked' if ready and self.wait_reason in {
                            'resource_reservations','live_memory','live_scratch'} else 'idle_timeout'
                        break
                    if ready and not any(r.get('node') in {n['id'] for n in pending} for r in self.queue.live()):
                        exhausted=[]
                        for n in ready:
                            path=self.queue.path(n).with_suffix('.json')
                            from .pool_continuation import failures
                            exhausted.append(path.is_file() and failures(self.graph,read(path),n['id'])>=int(self.options['max_attempts']))
                        if all(exhausted):
                            outcome='retry_limit';break
                        remaining=self.deadline-now-self.options['drain_seconds']
                        estimates=[estimate_remaining(reservation(self.config,n),self.history.get(history_key(n),0),
                            self.records().get(n['id'],{}),self.options['checkpoint_quantum_seconds']) for n in ready]
                        if all(estimate and estimate>remaining for estimate in estimates):
                            outcome='drained';break
                        if self.wait_reason in ('persistent_budget','persistent_free_space'):
                            outcome=self.wait_reason;break
                stamp=time.monotonic();window=stamp-self.util_at
                busy=max(0,self.cpu_time_total-self.util_total)/max(.001,window)
                self.util_at=stamp;self.util_total=self.cpu_time_total
                self.utilization=dict(allocated_cpus=len(self.capacity['cpus']),
                    reserved_cpus=sum(len(i['row']['cpus']) for i in self.running.values()),
                    requested_maximum_cpus=sum(i['row']['reservation']['maximum_cpus'] for i in self.running.values()),
                    busy_cpu_equivalents=busy,worker_cpu_utilization_percent=100*busy/max(1,len(self.capacity['cpus'])),
                    running_by_stage={stage:sum(i['node']['stage']==stage for i in self.running.values())
                        for stage in {i['node']['stage'] for i in self.running.values()}},
                    memory_reserved_bytes=sum(memory_charge(i['row']) for i in self.running.values()),
                    memory_observed_bytes=sum(i['row'].get('observed_memory',0) for i in self.running.values()),
                    memory_limit_bytes=self.capacity['memory'],
                    scratch_reserved_bytes=sum(i['row']['reservation']['scratch'] for i in self.running.values()),
                    scratch_observed_bytes=sum(i['row'].get('observed_scratch',0) for i in self.running.values()),
                    scratch_limit_bytes=self.capacity['scratch'],
                    sample_window_seconds=window,scope='owned worker trees, including pipeline overhead; not host-wide utilization')
                atomic(self.report_dir/'status.json', dict(pool=self.name, dispatcher=self.id,
                    allocation_id=self.allocation_id, hostname=self.hostname, running=list(self.running),
                    capacity=self.capacity,
                    pending=len(pending), status='draining' if self.stopping else 'running',
                    wait_reason=self.wait_reason, storage=storage, updated_at=time.time(),cpu_utilization=self.utilization))
                until=time.monotonic()+self.options['poll_seconds']
                while time.monotonic()<until:
                    self.leases()  # local request files; no admission/NFS work without a request
                    time.sleep(min(.05,max(0,until-time.monotonic())))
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
            shutil.rmtree(self.local)
            self.ledger.close();self.budget.finish()
            self._released=True
        result = dict(status=outcome, pool=self.name, dispatcher=self.id,
                      execution_identity=execution_identity(self.graph),graph_identity=self.graph['identity'],
                      remaining=len(self.unfinished()), verified_completed=len(self.done),capacity=self.capacity,
                      terminal_dependencies=self.blocked,wait_reason=self.wait_reason)
        if outcome=='resource_blocked':
            result.update(hostname=self.hostname,reservation_signature=reservation_signature(self.queue.live(),self.hostname),
                blocked_ready=sorted(n['id'] for n in self.ready(self.unfinished())))
        atomic(self.report_dir/'status.json', result)
        return result
