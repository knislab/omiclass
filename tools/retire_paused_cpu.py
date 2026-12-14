#!/usr/bin/env python3
"""Prepare/inspect retirement of the exact reviewed stopped AML/ALS trees.

Default is read-only. --execute is for a later explicitly approved host-local
action. It uses pidfds and SIGKILL on stopped, start-time-verified processes;
it never continues a launcher, acquires a production lock, or removes files.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/'docs/source_dependency_audit'


def pidfd_open(pid):
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid)
    # The retained conda Python was built without these Python APIs, while
    # the host Linux kernel supports pidfds. Never fall back to numeric kill.
    libc = ctypes.CDLL(None, use_errno=True)
    function = getattr(libc, 'pidfd_open', None)
    if function is not None:
        result = function(ctypes.c_int(pid), ctypes.c_uint(0))
    elif os.uname().machine in {'x86_64','aarch64'}:
        result = libc.syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    else:
        raise RuntimeError('No supported race-safe pidfd API; no signals sent')
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def pidfd_send(fd, sig):
    if hasattr(signal, 'pidfd_send_signal'):
        return signal.pidfd_send_signal(fd, sig)
    libc = ctypes.CDLL(None, use_errno=True)
    function = getattr(libc, 'pidfd_send_signal', None)
    if function is not None:
        result = function(ctypes.c_int(fd), ctypes.c_int(sig), ctypes.c_void_p(), ctypes.c_uint(0))
    elif os.uname().machine in {'x86_64','aarch64'}:
        result = libc.syscall(ctypes.c_long(424), ctypes.c_int(fd), ctypes.c_int(sig),
                              ctypes.c_void_p(), ctypes.c_uint(0))
    else:
        raise RuntimeError('No supported race-safe pidfd API')
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def descendants(processes, root):
    found = {root}
    while True:
        expanded = found | {p['pid'] for p in processes.values() if p['ppid'] in found}
        if expanded == found:
            return found
        found = expanded


def process(pid):
    base = Path('/proc')/str(pid)
    try:
        if base.stat().st_uid != os.getuid():
            return None
        fields = (base/'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, ppid=int(fields[1]), state=fields[0], start_ticks=fields[19],
            argv=[v.decode(errors='replace') for v in (base/'cmdline').read_bytes().split(b'\0') if v])
    except (OSError, ValueError, IndexError):
        return None


def processes():
    return {p['pid']:p for e in Path('/proc').iterdir() if e.name.isdigit()
            for p in [process(int(e.name))] if p}


def validate_live(host_plan, observed):
    """Pure validation, so an unexpected identity/state aborts before all signals."""
    expected = {p['pid']:p for p in host_plan['processes']}
    for pid, original in expected.items():
        current = observed.get(pid)
        if current is None or current['start_ticks'] != original['start_ticks']:
            raise ValueError('Target absent/recycled; refresh the approved plan before signalling: '+str(pid))
        if current['state'] not in {'T', 't'}:
            raise ValueError('Target is not stopped; no signals sent: '+str(pid))
        if current['argv'] != original['argv'] or current['ppid'] != original['ppid']:
            raise ValueError('Target command/ancestry changed: '+str(pid))
    actual_tree = descendants(observed, host_plan['launcher_pid'])
    if actual_tree != set(expected):
        raise ValueError('Launcher tree membership changed; unrelated/new work may exist')
    return expected


def prepare():
    proof = AUDIT/'aml_replacement_verified_final.json'
    if json.loads(proof.read_text())['status'] != 'verified_complete':
        raise ValueError('AML replacement must verify before retirement preparation')
    bindings = {str(proof):digest(proof)}
    for name in ('source_snapshot.json', 'preserved_source_preflight.json',
                 'aml_scope_verification.json', 'als_expression_postintegration_workers.json',
                 'als_de_postintegration_workers.json', 'review_ready_guard_tests.log'):
        p = AUDIT/name
        bindings[str(p)] = digest(p)
    for name in ('retire_paused_cpu.py','run_preserved_als.py','preserve_legacy_source.py'):
        p = ROOT/'tools'/name
        bindings[str(p)] = digest(p)
    hosts = {}
    auditor_hash = digest(ROOT/'tools/audit_source_users.py')
    for host, disease in [('knislab03','aml'), ('knislab04','als')]:
        report_path = sorted(AUDIT.glob(host+'-20*.json'))[-1]
        report = json.loads(report_path.read_text())
        if (report['host'] != host or report['host_process_visibility'] != 'host'
                or report['tool_sha256'] != auditor_hash or report['root'] != str(ROOT)):
            raise ValueError('Host report identity differs: '+host)
        ps = {p['pid']:p for p in report['processes'] if p.get('blocks_integration')}
        launchers = [p for p in ps.values() if str(ROOT/f'full_runs/{disease}/internal/run_cpu.py') in p['argv']]
        if len(launchers) != 1:
            raise ValueError('Expected exactly one old CPU launcher: '+host)
        launcher = launchers[0]
        tree = descendants(ps, launcher['pid'])
        workers = [p for p in ps.values() if p['pid'] in tree and p.get('job')]
        configurations = {p['job']['configuration'] for p in workers}
        required = {'expression__none__omiclass'} | ({'de__none__omiclass'} if disease == 'als' else set())
        if configurations != required or any(p['state'] not in {'T','t'} for p in ps.values() if p['pid'] in tree):
            raise ValueError('Unexpected job coverage or active process: '+host)
        for worker in workers:
            if digest(worker['job']['request']) != worker['job']['request_sha256']:
                raise ValueError('Worker request changed')
        bindings[str(report_path)] = digest(report_path)
        records = [dict(pid=ps[pid]['pid'], ppid=ps[pid]['ppid'], argv=ps[pid]['argv'],
                        start_ticks=ps[pid]['start_ticks'], state=ps[pid]['state']) for pid in sorted(tree)]
        seed = 11 if disease == 'aml' else 61
        lock = ROOT/f'full_runs/{disease}/internal/results/seed_{seed}/.cpu.lock'
        st = lock.stat()
        hosts[host] = dict(disease=disease, launcher_pid=launcher['pid'],
            worker_roots={p['job']['configuration']:p['pid'] for p in workers},
            requests={p['job']['request']:p['job']['request_sha256'] for p in workers},
            processes=records, count=len(records),
            other_source_users=sorted(set(ps)-tree),
            lock_file=dict(path=str(lock), device=st.st_dev, inode=st.st_ino, bytes=st.st_size))
    plan = dict(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
        root=str(ROOT), uid=os.getuid(), approval_required=True, executed=False,
        operation='SIGKILL exact stopped trees, launcher first; never SIGCONT or process-group signals',
        loss='Uncheckpointed RAM/in-flight work is lost. Verified durable artifacts remain unchanged.',
        dependencies=bindings, hosts=hosts)
    path = AUDIT/'cpu_retirement_plan.json'
    with path.open('x') as stream:
        json.dump(plan, stream, indent=2)
    path.with_suffix('.sha256').write_text(digest(path)+'\n')
    print(json.dumps(dict(plan=str(path), sha256=digest(path),
                         hosts={k:dict(count=v['count'],launcher=v['launcher_pid'],workers=v['worker_roots']) for k,v in hosts.items()},
                         signals_sent=False), indent=2))
    return 0


def load_plan(path):
    expected = path.with_suffix('.sha256').read_text().strip()
    if digest(path) != expected:
        raise ValueError('Retirement plan checksum differs')
    plan = json.loads(path.read_text())
    if plan['root'] != str(ROOT) or plan['uid'] != os.getuid():
        raise ValueError('Plan belongs to another root/user')
    for p, sha in plan['dependencies'].items():
        if digest(p) != sha:
            raise ValueError('Retirement evidence changed: '+p)
    for host in plan['hosts'].values():
        for p, sha in host['requests'].items():
            if digest(p) != sha:
                raise ValueError('Source request changed: '+p)
    return plan, expected


def execute(plan, plan_sha, host):
    if socket.gethostname().split('.')[0] != host:
        raise ValueError('Run only in the '+host+' terminal')
    target = plan['hosts'][host]
    observed = processes()
    expected = validate_live(target, observed)
    parent = observed.get(expected[target['launcher_pid']]['ppid'])
    terminal = os.readlink('/proc/'+str(parent['pid'])+'/fd/0') if parent else ''
    if not (parent and parent['argv'] and Path(parent['argv'][0]).name.lstrip('-') in
            {'bash','zsh','sh','ksh','fish'} and
            all(a in {'-l','-i','-il','-li','--login'} for a in parent['argv'][1:]) and
            terminal.startswith('/dev/pts/')):
        raise ValueError('Launcher parent is not confirmed an interactive terminal shell; '
                         'inspect/disable any enclosing restart loop before retirement. No signals sent.')
    descriptors = {}
    sent = []
    try:
        for pid in expected:
            descriptors[pid] = pidfd_open(pid)
        validate_live(target, processes())
        worker_roots = list(target['worker_roots'].values())
        order = [target['launcher_pid']]+worker_roots+sorted(set(expected)-set(worker_roots)-{target['launcher_pid']})
        for pid in order:
            current = process(pid)
            if current is None or current['state'] == 'Z':
                continue
            if current['start_ticks'] != expected[pid]['start_ticks'] or current['state'] not in {'T','t'}:
                raise RuntimeError('Target changed during approved retirement; stopped before remaining signals')
            pidfd_send(descriptors[pid], signal.SIGKILL)
            sent.append(pid)
        until = time.monotonic()+10
        while True:
            remaining = [pid for pid, old in expected.items() for p in [process(pid)]
                         if p and p['start_ticks'] == old['start_ticks'] and p['state'] != 'Z']
            if not remaining or time.monotonic() >= until:
                break
            time.sleep(.1)
        if remaining:
            raise RuntimeError('Kernel has not finished retiring targets; integration remains blocked: '+str(remaining))
    except BaseException as error:
        if sent:
            path = AUDIT/(host+'-partial-retirement-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
            with path.open('x') as stream:
                json.dump(dict(status='partial_retirement',host=host,signals_sent=sent,
                    retirement_plan_sha256=plan_sha,error=str(error),integration_allowed=False),stream,indent=2)
        raise
    finally:
        for fd in descriptors.values():
            os.close(fd)
    lock = target['lock_file'];st = Path(lock['path']).stat()
    if (st.st_dev,st.st_ino,st.st_size) != (lock['device'],lock['inode'],lock['bytes']):
        raise RuntimeError('Stable seed-lock file changed; investigate before integration')
    report = dict(status='retired', host=host, retired_at_utc=datetime.now(timezone.utc).isoformat(),
        retirement_plan_sha256=plan_sha, root=str(ROOT), processes=target['processes'],
        signals_sent=sent, signal='SIGKILL', all_target_processes_exited=True,
        stable_lock_file_preserved=True, production_files_deleted=False,
        old_receipts_rewritten=False, uncheckpointed_RAM_lost=True,
        exit_dispositions={str(pid):('absent' if process(pid) is None else 'exited/zombie') for pid in expected})
    path = AUDIT/(host+'-retirement-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    with path.open('x') as stream:
        json.dump(report, stream, indent=2)
    path.with_suffix('.sha256').write_text(digest(path)+'\n')
    print(json.dumps(dict(certificate=str(path), retired=len(expected),explicit_signals=len(sent),remaining_targets=0,
                         seed_lock_file_preserved=True), indent=2))
    subprocess.run([sys.executable, '-B', str(ROOT/'tools/audit_source_users.py'),
        '--expected-host',host,'--output-dir',str(AUDIT)],check=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--plan', type=Path, default=AUDIT/'cpu_retirement_plan.json')
    parser.add_argument('--host', choices=['knislab03','knislab04'])
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approved-plan-sha256')
    args = parser.parse_args()
    if args.prepare:
        if args.execute:
            parser.error('--prepare cannot execute')
        return prepare()
    plan, sha = load_plan(args.plan)
    if not args.execute:
        print(json.dumps(dict(plan_sha256=sha, signals_sent=False, live_hosts_checked=False,
            hosts={k:dict(count=v['count'],launcher=v['launcher_pid'],workers=v['worker_roots']) for k,v in plan['hosts'].items()}),indent=2))
        return 0
    if not args.host or args.approved_plan_sha256 != sha:
        parser.error('Execution requires the host and explicitly approved plan checksum')
    return execute(plan, sha, args.host)


if __name__ == '__main__':
    raise SystemExit(main())
