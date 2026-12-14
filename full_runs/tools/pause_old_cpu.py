#!/usr/bin/env python3
"""Host-local, checkpoint-triggered OS pause for the two existing CPU runs.

No scientific imports, fits, searches, production-file writes, process-group
signals, termination, or automatic resumption. SIGSTOP retains RAM and in-flight
work. Already-loaded launchers have no shared-file cancellation protocol.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

REPO = Path(__file__).resolve().parents[2]


def say(*items):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *items, flush=True)


def process(pid):
    p = Path('/proc') / str(pid)
    try:
        if p.stat().st_uid != os.getuid():
            return None
        fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=int(pid), ppid=int(fields[1]), state=fields[0],
                    start=fields[19], argv=[a.decode(errors='replace') for a in
                    (p / 'cmdline').read_bytes().split(b'\0') if a],
                    cwd=os.readlink(p / 'cwd') if fields[0] != 'Z' else '')
    except (OSError, ValueError, IndexError):
        return None


def snapshot():
    return {p['pid']: p for name in os.listdir('/proc') if name.isdigit()
            for p in [process(int(name))] if p}


def descendants(procs, root):
    found = {root}
    while True:
        new = found | {p['pid'] for p in procs.values() if p['ppid'] in found}
        if new == found:
            return found
        found = new


def live(p):
    current = process(p['pid'])
    return current if current and current['start'] == p['start'] else None


def send(p, sig):
    # starttime validation plus pidfd, where supported, avoids signalling a
    # recycled PID. All callers pass an independently discovered owned process.
    fd = None
    try:
        fd = os.pidfd_open(p['pid']) if hasattr(os, 'pidfd_open') else None
        if not live(p):
            return False
        if fd is not None and hasattr(signal, 'pidfd_send_signal'):
            signal.pidfd_send_signal(fd, sig)
        else:
            os.kill(p['pid'], sig)
        return True
    except ProcessLookupError:
        return False
    finally:
        if fd is not None:
            os.close(fd)


def stopped(p, seconds=20):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        current = live(p)
        if current is None or current['state'] in ('T', 't', 'Z'):
            return True
        time.sleep(.1)
    return False


def script_argument(p, filename):
    if not p['argv'] or not Path(p['argv'][0]).name.startswith(('python', 'pypy')):
        return None
    for i, arg in enumerate(p['argv'][1:], 1):
        if Path(arg).name == filename:
            return i, (Path(p['cwd']) / arg).resolve()
    return None


def seeds(argv):
    values = []
    for i, arg in enumerate(argv):
        if arg.startswith('--seed='):
            values.append(int(arg.split('=', 1)[1]))
        elif arg == '--seed':
            for value in argv[i + 1:]:
                if value.startswith('--'):
                    break
                values.append(int(value))
    return values


def write_fds(p, below):
    """Only inspect descriptor names/flags; never open an output for writing."""
    root = '/proc/' + str(p['pid'])
    try:
        for fd in os.listdir(root + '/fd'):
            try:
                target = os.readlink(root + '/fd/' + fd)
                if not target.startswith(str(below) + '/'):
                    continue
                flags = next(line.split()[1] for line in
                             Path(root + '/fdinfo/' + fd).read_text().splitlines()
                             if line.startswith('flags:'))
                if (int(flags, 8) & os.O_ACCMODE) in (os.O_WRONLY, os.O_RDWR):
                    return True
            except (OSError, StopIteration):
                continue
    except OSError:
        pass
    return False


def pause_launcher(p, results):
    for _ in range(100):
        current = live(p)
        if not current or current['state'] == 'Z':
            raise RuntimeError('Launcher exited before its queue could be paused')
        if current['state'] in ('T', 't'):
            say('Launcher already paused:', p['pid'])
            return
        send(p, signal.SIGSTOP)
        if not stopped(p):
            raise RuntimeError('Launcher stop is pending in the kernel; no workers paused')
        if not write_fds(p, results):
            say('PAUSED CPU launcher PID', p['pid'], '; no next seed can start from it')
            return
        # Finish an already-open state/receipt write before holding the queue.
        send(p, signal.SIGCONT)
        time.sleep(.1)
    raise RuntimeError('Launcher remained busy writing; no workers paused')


def finishing(job):
    attempt = job['attempt']
    if (attempt / 'worker_result.json').is_file():
        return True
    out = attempt / 'output'
    if write_fds(job['proc'], out):
        return True
    if out.is_dir():
        for run in out.iterdir():
            if not run.is_dir():
                continue
            if any((run / name).exists() for name in
                   ('leaderboard.csv', 'test_metrics.csv', 'final_report.html',
                    'train_artifacts/stacked_ensemble.joblib')):
                return True
    return False


def verified_checkpoint(directory):
    manifest = directory / 'complete.json'
    try:
        metadata = json.loads(manifest.read_text())
        digest = hashlib.sha256()
        with (directory / 'value.joblib').open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest() == metadata['sha256']
    except (OSError, ValueError, KeyError):
        return False


def initial_keys(job):
    # Store.obtain holds this lock FD throughout a search. This avoids scanning
    # large cache directories or gigabytes of historical progress logs.
    procs = snapshot()
    prefix = str(job['checkpoints'] / 'searches') + '/'
    for pid in descendants(procs, job['proc']['pid']):
        try:
            for fd in os.listdir('/proc/' + str(pid) + '/fd'):
                try:
                    target = os.readlink('/proc/' + str(pid) + '/fd/' + fd)
                    if target.startswith(prefix) and target.endswith('/lock'):
                        directory = Path(target).parent
                        if not (directory / 'complete.json').exists():
                            job['keys'][pid] = directory.name
                except OSError:
                    pass
        except OSError:
            pass


def new_checkpoints(job):
    found = []
    if not job['progress'].exists():
        return found
    with job['progress'].open('rb') as f:
        f.seek(job['offset'])
        raw = job['buffer'] + f.read(16 * 1024 * 1024)
        job['offset'] = f.tell()
    lines = raw.split(b'\n')
    job['buffer'] = lines.pop()
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        pid = event.get('pid')
        if event.get('event') == 'exception' and event.get('stage') == 'bayesian_search':
            job['keys'].pop(pid, None)
        if event.get('cache') == 'searches' and event.get('key'):
            if event.get('event') == 'cache_miss':
                job['keys'][pid] = event['key']
            elif event.get('event') == 'cache_hit':
                job['keys'].pop(pid, None)
        if event.get('event') == 'stage_end' and event.get('stage') == 'bayesian_search':
            key = job['keys'].pop(pid, None)
            if key:
                directory = job['checkpoints'] / 'searches' / key
                if verified_checkpoint(directory):
                    found.append(directory)
    return found


def pause_worker(job):
    root = job['proc']
    before = live(root)
    if not before or before['state'] == 'Z':
        return 'exited'
    send(root, signal.SIGSTOP)
    if not stopped(root):
        raise RuntimeError('Worker stop pending in kernel: ' + str(root['pid']))
    # Recheck after holding the coordinator: do not strand a final-output writer.
    if finishing(job):
        if before['state'] not in ('T', 't'):
            send(root, signal.SIGCONT)
        return 'draining final output'
    tracked = {root['pid']: root}
    for _ in range(20):
        procs = snapshot()
        for pid in descendants(procs, root['pid']):
            if pid in procs:
                tracked[pid] = procs[pid]
        # Parents before children; subsequent passes catch concurrent forks.
        for p in tracked.values():
            if live(p):
                send(p, signal.SIGSTOP)
        active = [current for p in tracked.values() for current in [live(p)]
                  if current and current['state'] not in ('T', 't', 'Z')]
        if not active:
            again = snapshot()
            if descendants(again, root['pid']).issubset(tracked):
                job['paused_processes'] = tracked
                return 'paused'
        time.sleep(.2)
    raise RuntimeError('Some descendants have not acknowledged SIGSTOP; inspect report')


def report(controller, jobs, task):
    procs = snapshot()
    say('CPU launcher:', live(controller))
    any_active = False
    for job in jobs:
        members = descendants(procs, job['proc']['pid']) if live(job['proc']) else set()
        members |= {pid for pid, token in job.get('paused_processes', {}).items()
                    if pid in procs and procs[pid]['start'] == token['start']}
        states = {pid: procs[pid]['state'] for pid in sorted(members) if pid in procs}
        active = {pid: state for pid, state in states.items() if state not in ('T', 't', 'Z')}
        any_active |= bool(active)
        say(job['name'], 'result=', job.get('result', 'waiting'),
            'worker_result=', (job['attempt'] / 'worker_result.json').is_file(),
            'matching process states=', states, 'ACTIVE=', active)
    say('Paused processes remain in ps and retain RAM. T/t=paused; Z=exited zombie.')
    say('No GPU or unrelated process was signalled by this tool.')
    return any_active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--task', required=True, choices=['aml/internal', 'als/internal'])
    parser.add_argument('--expected-seed', required=True, type=int)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--wait-seconds', type=int, default=21600)
    args = parser.parse_args()
    actual = socket.gethostname().split('.')[0]
    required = {'aml/internal': 'knislab03', 'als/internal': 'knislab04'}[args.task]
    if actual != args.host or actual != required:
        raise RuntimeError('WRONG HOST: actual=' + actual + '; required=' + required + '; no signals sent')
    lock = open('/tmp/omiclass-checkpoint-pause-' + args.task.replace('/', '-') + '.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    entry = REPO / 'full_runs' / args.task / 'run_cpu.py'
    results = entry.parent / 'results'
    procs = snapshot()
    controllers = []
    for p in procs.values():
        match = script_argument(p, 'run_cpu.py')
        if match and match[1] == entry and args.expected_seed in seeds(p['argv']):
            controllers.append(p)
    if len(controllers) != 1:
        for p in procs.values():
            match = script_argument(p, 'model_worker.py')
            if match and match[0] + 1 < len(p['argv']):
                request = (Path(p['cwd']) / p['argv'][match[0] + 1]).resolve()
                if results in request.parents:
                    say('Matching worker still present:', p['pid'], p['state'], str(request))
        raise RuntimeError('Expected exactly one matching CPU launcher; found ' + str(len(controllers)) + '; no signals sent')
    controller = controllers[0]
    family = descendants(procs, controller['pid'])
    jobs, unrelated = [], []
    for pid in sorted(family):
        p = procs.get(pid)
        match = script_argument(p, 'model_worker.py') if p else None
        if not match:
            continue
        index, script = match
        if script != REPO / 'full_runs/model_worker.py' or index + 1 >= len(p['argv']):
            raise RuntimeError('Unexpected worker under launcher; no signals sent')
        request = (Path(p['cwd']) / p['argv'][index + 1]).resolve()
        if results not in request.parents:
            raise RuntimeError('Launcher also owns a different run; no signals sent')
        data = json.loads(request.read_text())
        job = data['job']
        if job['lane'] != 'cpu':
            raise RuntimeError('Launcher also owns non-CPU work; no signals sent')
        if job.get('classifier') != 'omiclass' and 'omiclass' not in job.get('classifiers', []):
            unrelated.append(dict(pid=pid, job=job['id']))
            continue
        attempt = request.parent
        progress = attempt / 'progress.jsonl'
        jobs.append(dict(proc=p, attempt=attempt, name=job['id'], progress=progress,
                         checkpoints=attempt.parent / 'checkpoints_v2',
                         offset=progress.stat().st_size if progress.exists() else 0,
                         buffer=b'', keys={}))
    say('VERIFIED HOST', actual, 'CPU launcher', controller['pid'], controller['argv'])
    say('Target Omiclass workers:', [(j['proc']['pid'], str(j['attempt'])) for j in jobs])
    say('Other classifier workers left running:', unrelated,
        '; their parent will be paused, so completion receipts may wait')
    if not args.apply:
        say('Inspection only; add --apply to pause the queue and monitor checkpoints')
        return 0
    pause_launcher(controller, results)
    try:
        # Reconcile the discovery-to-stop interval. If a new worker appeared,
        # leave the queue held and fail visibly rather than silently omit it.
        after = snapshot()
        known = {j['proc']['pid'] for j in jobs} | {j['pid'] for j in unrelated}
        unexpected = [pid for pid in descendants(after, controller['pid'])
                      if pid in after and script_argument(after[pid], 'model_worker.py')
                      and pid not in known]
        if unexpected:
            raise RuntimeError('Additional workers appeared before queue pause: ' + str(unexpected) +
                               '; queue stays paused; rerun this command to include them')
        for job in jobs:
            initial_keys(job)
            current = snapshot()
            tree = [current[pid] for pid in descendants(current, job['proc']['pid']) if pid in current]
            if tree and all(p['state'] in ('T', 't', 'Z') for p in tree):
                job['result'] = 'paused'
                job['paused_processes'] = {p['pid']: p for p in tree}
        until, last_report = time.monotonic() + args.wait_seconds, 0
        while True:
            waiting = False
            for job in jobs:
                if job.get('result') in ('paused', 'exited'):
                    continue
                current = live(job['proc'])
                if current is None or current['state'] == 'Z':
                    job['result'] = 'exited'
                    continue
                if finishing(job):
                    if job.get('result') != 'draining final output':
                        say(job['name'], 'letting final output finish')
                    job['result'] = 'draining final output'
                    waiting = True
                    continue
                boundaries = new_checkpoints(job)
                if boundaries:
                    say(job['name'], 'NEW CHECKPOINT SHA256 VERIFIED:', str(boundaries[-1]))
                    job['result'] = pause_worker(job)
                    say(job['name'], job['result'])
                if job.get('result') not in ('paused', 'exited'):
                    waiting = True
            now = time.monotonic()
            if not waiting or now >= until:
                active = report(controller, jobs, args.task)
                if waiting:
                    say('TIMEOUT: launcher stays paused; listed active workers have NOT been stopped')
                return 2 if waiting or active else 0
            if now - last_report >= 30:
                say('Waiting for verified new checkpoints / final writers; launcher stays paused')
                last_report = now
            time.sleep(2)
    finally:
        # Never resume a queue on timeout, disconnect, Ctrl-C, or an error.
        report(controller, jobs, args.task)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        say('ACTION INCOMPLETE:', str(exc), '; no automatic resume or forced kill')
        raise SystemExit(2)
