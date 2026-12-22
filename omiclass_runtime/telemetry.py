"""Opt-in operational policy for isolated CPU replacements, never model code.

The bootstrap is inherited by Python/joblib descendants only. In particular it
does not change native source identities, production launchers or GPU processes.
"""
from collections import Counter
from contextlib import contextmanager
import atexit
import fcntl
import json
import logging
import os
from pathlib import Path
import select
import shutil
import sys
import tempfile
import threading
import time
import warnings

MIB = 1024 ** 2
GIB = 1024 ** 3
LOG_CAP_BYTES = 8 * MIB
SUMMARY_BYTES = 64 * 1024
LIMITS = {'progress.jsonl': 6 * MIB, 'diagnostics.jsonl': 896 * 1024,
          'run.log': MIB, 'progress_summary.json': 2 * SUMMARY_BYTES}
assert sum(LIMITS.values()) == LOG_CAP_BYTES
MAJOR_STAGES = {'candidate', 'outer_cv', 'fixed_six_outer', 'stacking_outer_cv',
                'stacking_base_selection', 'stacking_oof'}
_writer = None
_installed_pid = None


def _small(value, limit=4000):
    if isinstance(value, dict):
        return {str(k)[:100]: _small(v) for k, v in list(value.items())[:24]}
    if isinstance(value, (list, tuple)):
        return [_small(v) for v in value[:8]] + (['...'] if len(value) > 8 else [])
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:limit]


def _record(value):
    clean = _small(value)
    raw = (json.dumps(clean, default=str, sort_keys=True) + '\n').encode()
    if len(raw) > 12000:
        clean = dict(event=str(value.get('event', 'event'))[:80], time=value.get('time'),
                     pid=value.get('pid'), detail=raw[:2000].decode('ascii'))
        raw = (json.dumps(clean, sort_keys=True) + '\n').encode()
    return clean, raw


class JobLog:
    """One shared, flock-protected budget; bounded summaries, no per-fit I/O."""
    def __init__(self, directory, lock_path):
        self.directory = Path(directory)
        self.lock_path = Path(lock_path)
        self.pending = Counter()
        self.execution = Counter()
        self.seen_diagnostics = set()
        self.last_flush = time.monotonic()
        self.mutex = threading.RLock()

    def _commit(self, filename=None, payload=b'', counts=None, latest=None, execution=None):
        with self.mutex, self.lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            summary_path = self.directory / 'progress_summary.json'
            if summary_path.exists():
                summary = json.loads(summary_path.read_text())
            else:
                summary = dict(log_cap_bytes=LOG_CAP_BYTES, counts={}, saved_work_loaded={},
                               dropped_log_records=0)
            # Counter labels come from a finite event/stage vocabulary. Bound
            # unexpected labels too, so the summary cannot grow with fit count.
            for key, count in (counts or {}).items():
                target = key if key in summary['counts'] or len(summary['counts']) < 128 else 'other'
                summary['counts'][target] = summary['counts'].get(target, 0) + count
                if key.startswith('reuse:'):
                    label = key.removeprefix('reuse:')
                    if label not in summary['saved_work_loaded'] and len(summary['saved_work_loaded']) >= 32:
                        label = 'other'
                    summary['saved_work_loaded'][label] = summary['saved_work_loaded'].get(label, 0) + count
            # Separate namespaces/tiers from inherited stage labels. Durations
            # are inclusive wall seconds and must not be added as CPU hours.
            totals = summary.setdefault('execution', {})
            for key, count in (execution or {}).items():
                target = key if key.startswith('total:') or key in totals or len(totals) < 256 else 'other'
                totals[target] = totals.get(target, 0) + count
            if latest:
                summary['latest_milestone'] = _small(latest)
                if latest.get('event') in {'exception', 'error', 'candidate_failed', 'job_failed'}:
                    summary['last_error'] = _small(latest)
            summary['updated_at'] = time.time()
            if filename and payload:
                path = self.directory / filename
                size = path.stat().st_size if path.exists() else 0
                if size + len(payload) <= LIMITS[filename]:
                    with path.open('ab') as stream:
                        stream.write(payload)
                else:
                    summary['dropped_log_records'] += 1
                    if filename == 'diagnostics.jsonl':
                        summary['latest_diagnostic'] = payload.decode(errors='replace')[:16000]
            encoded = (json.dumps(summary, sort_keys=True) + '\n').encode()
            if len(encoded) > SUMMARY_BYTES:
                # Diagnostic text may contain heavily escaped Unicode. Keep the
                # counters and last error rather than letting logging stop work.
                for field in ('latest_diagnostic', 'latest_milestone', 'last_error'):
                    if field in summary:
                        summary[field] = json.dumps(summary[field], ensure_ascii=True)[:2000]
                encoded = (json.dumps(summary, sort_keys=True) + '\n').encode()
            # Two 64 KiB slots are reserved within the total 8 MiB allowance,
            # so even atomic replacement never exceeds the job's log budget.
            temporary = summary_path.with_suffix('.tmp')
            temporary.write_bytes(encoded)
            os.replace(temporary, summary_path)

    def flush(self):
        with self.mutex:
            counts = dict(self.pending)
            execution = dict(self.execution)
            if not counts and not execution:
                return
            self.pending.clear()
            self.execution.clear()
            self.last_flush = time.monotonic()
            self._commit(counts=counts, execution=execution)

    def emit(self, event, **fields):
        from omiclass.train import execution as ex
        context = dict(ex.current_context())
        record = dict(time=time.time(), pid=os.getpid(), **context, event=event)
        record.update(fields)
        if event != 'heartbeat':
            ex._last_event = record
        stage = str(record.get('stage', ''))[:80]
        label = (str(event)[:80] + (':' + stage if stage else '')).encode('ascii', 'replace').decode()
        with self.mutex:
            if event in {'cache_hit','cache_miss','verified_legacy_cache_hit','optimizer_fold_committed',
                         'optimizer_fold_reused','search_started','search_completed',
                         'estimator_fit_started','estimator_fit_completed','estimator_fit_failed'}:
                self.execution['total:'+event]+=1
            if event=='bayesian_iteration':
                self.execution['total:bayesian_trials_completed']+=fields.get('completed_trials',1)
            detail = None
            if event in {'cache_hit', 'cache_miss'}:
                detail = ':'.join((event, str(fields.get('cache', 'unknown'))[:60],
                                   str(fields.get('tier', 'disk'))[:12]))
            elif event == 'execution_measurement':
                detail = 'operation:' + str(fields.get('operation', 'unknown'))[:80]
            elif event in {'search_started', 'search_completed', 'estimator_fit_started',
                           'estimator_fit_completed', 'estimator_fit_failed'}:
                detail = event + ':' + str(fields.get('kind', 'unknown'))[:40]
            if detail:
                if len(self.execution) >= 256 and detail + ':count' not in self.execution:
                    detail = 'other'
                self.execution[detail + ':count'] += 1
                if 'seconds' in fields:
                    self.execution[detail + ':seconds'] += fields['seconds']
            if label not in self.pending and len(self.pending) >= 128:
                label = 'other'
            self.pending[label] += 1
            if event == 'compatible_saved_work_loaded':
                namespace = str(fields.get('namespace', 'unknown'))[:80].encode('ascii', 'replace').decode()
                kind = 'verified' if fields.get('verified_manifest') else 'exact'
                self.pending['reuse:' + namespace + ':' + kind] += 1
            diagnostic = event in {'exception', 'candidate_failed', 'job_failed', 'warning', 'error', 'cleanup_deferred'}
            milestone = (event in {'job_started', 'job_complete', 'job_failed', 'candidate_resumed'} or
                         event in {'stage_start', 'stage_end'} and stage in MAJOR_STAGES)
            if diagnostic or milestone:
                self.flush()
                clean, raw = _record(record)
                if diagnostic:
                    # Keep the first occurrence, aggregate repeated warnings.
                    signature = (event, str(fields.get('message', fields.get('traceback', '')))[:500])
                    if signature in self.seen_diagnostics:
                        return
                    if len(self.seen_diagnostics) < 256:
                        self.seen_diagnostics.add(signature)
                    self._commit('diagnostics.jsonl', raw, latest=clean)
                else:
                    self._commit('progress.jsonl', raw, latest=clean)
            elif sum(self.pending.values()) >= 10000 or time.monotonic() - self.last_flush >= 60:
                self.flush()

    def stdout(self, payload):
        # A shared budget applies even to native writes inherited from workers.
        self._commit('run.log', payload, counts={'stdout_bytes_seen': len(payload)})


def emit(event, **fields):
    """Picklable dispatcher; resolve the process-local writer only when called.

    Read-through CV cloudpickles native Store methods after patching their class
    attributes. Their global emitter must not be a bound JobLog method: that
    would serialize the parent writer and its RLock with every deferred fold.
    """
    if _installed_pid != os.getpid():
        install()
    if _writer is None:
        raise RuntimeError('CPU telemetry dispatcher has no process-local writer')
    return _writer.emit(event, **fields)


def install():
    """Install in parent and fresh Python descendants, only with opt-in env."""
    global _writer, _installed_pid
    directory = os.environ.get('OMICLASS_CPU_LOG_DIR')
    if not directory or _installed_pid == os.getpid():
        return
    from omiclass.train import execution as ex
    _writer = JobLog(directory, os.environ['OMICLASS_CPU_LOG_LOCK'])
    ex.emit = emit
    _installed_pid = os.getpid()

    def warning(message, category, filename, lineno, file=None, line=None):
        _writer.emit('warning', message=str(message), category=category.__name__,
                     filename=filename, lineno=lineno)
    warnings.showwarning = warning
    original_handle = logging.Logger.handle

    def handle(logger, record):
        if record.levelno >= logging.WARNING:
            _writer.emit('error' if record.levelno >= logging.ERROR else 'warning',
                         message=record.getMessage(), logger=record.name)
        return original_handle(logger, record)
    logging.Logger.handle = handle
    atexit.register(_writer.flush)
    # Loky uses multiprocessing finalizers rather than Python's atexit path.
    from multiprocessing.util import Finalize
    Finalize(None, _writer.flush, exitpriority=10)


def scratch_info(root, minimum_free_bytes=16 * GIB):
    root = Path(root).resolve(strict=True)
    if not root.is_dir() or not os.access(root, os.W_OK | os.X_OK):
        raise ValueError('Scratch root must be an existing writable local directory: ' + str(root))
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        before, after = line.split(' - ', 1)
        mount = Path(before.split()[4].replace('\\040', ' '))
        if root == mount or mount in root.parents:
            mounts.append((len(str(mount)), after.split()[0]))
    filesystem = max(mounts)[1] if mounts else 'unknown'
    if filesystem not in {'xfs', 'ext2', 'ext3', 'ext4', 'btrfs', 'zfs', 'overlay'}:
        raise ValueError('Scratch must be node-local disk, not ' + filesystem + ': ' + str(root))
    free = shutil.disk_usage(root).free
    if free < minimum_free_bytes:
        raise ValueError(f'Insufficient local scratch: {free / GIB:.2f} GiB free; '
                         f'{minimum_free_bytes / GIB:.2f} GiB required')
    return dict(root=str(root), filesystem=filesystem, available_bytes=free,
                minimum_free_bytes=minimum_free_bytes)


def shutdown_workers():
    """Wait for this isolated runner's reusable pool before removing its files."""
    from joblib.externals.loky import reusable_executor
    executor = reusable_executor._executor
    if executor is not None:
        executor.shutdown(wait=True, kill_workers=False)
    import multiprocessing
    for process in multiprocessing.active_children():
        process.join(timeout=10)
    live = [p.pid for p in multiprocessing.active_children() if p.is_alive()]
    if live:
        raise RuntimeError('Own workers remain alive; preserving scratch: ' + str(live))


@contextmanager
def capture_output(writer):
    """Drain inherited stdout/stderr without ever writing an unbounded spool."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    reader, sender = os.pipe()
    stop = threading.Event()
    failures = []

    def drain():
        try:
            while True:
                ready, _, _ = select.select([reader], [], [], .1)
                if ready:
                    data = os.read(reader, 65536)
                    if not data:
                        break
                    writer.stdout(data)
                elif stop.is_set():
                    break
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=drain, name='bounded-job-output', daemon=True)
    thread.start()
    os.dup2(sender, 1)
    os.dup2(sender, 2)
    os.close(sender)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for destination, original in zip((1, 2), saved):
            os.dup2(original, destination)
            os.close(original)
        stop.set()
        thread.join(timeout=30)
        if thread.is_alive():
            raise RuntimeError('Output collector did not drain')
        os.close(reader)
        if failures:
            raise RuntimeError('Bounded output collector failed') from failures[0]


@contextmanager
def job_runtime(output, *, scratch_root=Path('/tmp'), minimum_free_bytes=16 * GIB):
    """Local scratch and inherited worker policy; durable data stay in output."""
    output = Path(output)
    info = scratch_info(scratch_root, minimum_free_bytes)
    runtime = Path(tempfile.mkdtemp(prefix='omiclass-' + output.name[:50] + '-', dir=info['root']))
    old_environment = os.environ.copy()
    old_tempdir = tempfile.tempdir
    old_showwarning = warnings.showwarning
    old_logging_handle = logging.Logger.handle
    global _writer, _installed_pid
    old_writer, old_pid = _writer, _installed_pid
    from omiclass.train import execution as ex
    old_emit = ex.emit
    clean = False
    try:
        bootstrap = runtime / 'bootstrap'
        bootstrap.mkdir()
        (bootstrap / 'sitecustomize.py').write_text(
            'import os\nif os.environ.get("OMICLASS_CPU_LOG_DIR"):\n'
            '    try:\n        from omiclass_runtime.telemetry import install\n        install()\n'
            '    except BaseException:\n        import traceback\n        traceback.print_exc()\n        os._exit(78)\n')
        repo = str(Path(__file__).resolve().parents[1])
        pythonpath = os.pathsep.join([str(bootstrap), repo, str(Path(repo) / 'full_runs'),
                                     old_environment.get('PYTHONPATH', '')])
        os.environ.update(OMICLASS_SCRATCH_ROOT=str(runtime), TMPDIR=str(runtime),
            TMP=str(runtime), TEMP=str(runtime), JOBLIB_TEMP_FOLDER=str(runtime / 'joblib'),
            MPLCONFIGDIR=str(runtime / 'matplotlib'), XDG_CACHE_HOME=str(runtime / 'cache'),
            NUMBA_CACHE_DIR=str(runtime / 'numba'), PYTHONPATH=pythonpath,
            PYTHONDONTWRITEBYTECODE='1', OMICLASS_CPU_LOG_DIR=str(output / 'attempt_0001'),
            OMICLASS_CPU_LOG_LOCK=str(runtime / 'log.lock'))
        # Suppress native per-search progress files; our emitter does not need
        # this variable. No model/search inputs or fitting decisions change.
        os.environ.pop('OMICLASS_PROGRESS_FILE', None)
        tempfile.tempdir = None
        install()
        info.update(directory=str(runtime), cleaned=False)
        (output / 'runtime_policy.json').write_text(json.dumps(info, indent=2))
        with capture_output(_writer):
            try:
                _writer.emit('job_started', scratch=str(runtime), log_cap_bytes=LOG_CAP_BYTES)
                yield _writer
            except BaseException:
                import traceback
                _writer.emit('job_failed', traceback=traceback.format_exc())
                raise
            else:
                _writer.emit('job_complete')
            finally:
                shutdown_workers()
                _writer.flush()
                clean = True
    finally:
        ex.emit = old_emit
        warnings.showwarning = old_showwarning
        logging.Logger.handle = old_logging_handle
        _writer, _installed_pid = old_writer, old_pid
        tempfile.tempdir = old_tempdir
        os.environ.clear()
        os.environ.update(old_environment)
        if clean:
            shutil.rmtree(runtime)
            info['cleaned'] = True
        else:
            info['cleanup_deferred'] = 'Initialization or worker shutdown did not complete safely'
        (output / 'runtime_policy.json').write_text(json.dumps(info, indent=2))
