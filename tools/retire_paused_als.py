#!/usr/bin/env python3
"""Retire only the approved 51 stopped ALS processes on knislab04.

Default: inspect the immutable plan only. Execution rechecks the complete
stopped tree, pins every PID, and kills children before parents. No SIGCONT,
process-group signals, file cleanup, launcher restart or source integration.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'docs/source_dependency_audit'
HOST = 'knislab04'
LAUNCHER = 2042534
WORKERS = {'de__none__omiclass': 1250228,
           'expression__none__omiclass': 1251395}
PLAN_SHA = '7d453cbb3e2575510056a676c508b4f9f51ad7268231d407e4053f63aeadbdd7'
REPORT = AUDIT / 'knislab04-20261213T135049.917307Z.json'
CONTEXT_KEYS = ('PYTHONPATH', 'OMICLASS_CHECKPOINT_ROOT', 'OMICLASS_CACHE_ROOT',
                'OMICLASS_ALLOCATION_FILE', 'OMICLASS_SCRATCH_ROOT')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def guard_module():
    path = ROOT / 'tools/retire_paused_cpu.py'
    spec = importlib.util.spec_from_file_location('approved_als_identity_guard', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_context(pid):
    base = Path('/proc') / str(pid)
    if base.stat().st_uid != os.getuid():
        raise ValueError('Target owner differs: ' + str(pid))
    env = dict(x.decode(errors='replace').split('=', 1)
               for x in (base / 'environ').read_bytes().split(b'\0') if b'=' in x)
    return dict(executable=os.readlink(base / 'exe'), cwd=os.readlink(base / 'cwd'),
                environment={k: env[k] for k in CONTEXT_KEYS if k in env})


def verify_context(pid, original, context_reader):
    current = context_reader(pid)
    expected_env = {k: original['environment'][k] for k in CONTEXT_KEYS
                    if k in original['environment']}
    if (current['executable'] != original['executable']
            or current['cwd'] != original['cwd']
            or current['environment'] != expected_env):
        raise ValueError('Executable, working directory or ALS environment changed: ' + str(pid))


def check_one(pid, original, current, context_reader, require_stopped=False):
    if current is None or current['state'] == 'Z':
        return False
    if current['start_ticks'] != original['start_ticks'] or current['argv'] != original['argv']:
        raise ValueError('Target identity changed; no signal permitted: ' + str(pid))
    if require_stopped and current['state'] not in {'T', 't'}:
        raise ValueError('Target is not stopped: ' + str(pid))
    verify_context(pid, original, context_reader)
    return True


def initial_inventory(target, original, observed, guard, context_reader):
    expected = guard.validate_live(target, observed)
    if set(expected) != set(original):
        raise ValueError('Approved target and original host report differ')
    for pid in expected:
        if not check_one(pid, original[pid], observed[pid], context_reader, require_stopped=True):
            raise ValueError('Target exited before the initial inventory: ' + str(pid))
    return expected


def children_first(expected):
    def depth(pid):
        seen = set()
        while pid in expected:
            if pid in seen:
                raise ValueError('Cycle in reviewed process ancestry')
            seen.add(pid)
            pid = expected[pid]['ppid']
        return len(seen)
    return sorted(expected, key=lambda pid: (-depth(pid), pid))


def check_parent(target, observed):
    parent = observed.get(observed[target['launcher_pid']]['ppid'])
    terminal = os.readlink('/proc/' + str(parent['pid']) + '/fd/0') if parent else ''
    if not (parent and parent['argv']
            and Path(parent['argv'][0]).name.lstrip('-') in {'bash', 'zsh', 'sh', 'ksh', 'fish'}
            and all(x in {'-l', '-i', '-il', '-li', '--login'} for x in parent['argv'][1:])
            and terminal.startswith('/dev/pts/')):
        raise ValueError('Enclosing parent is not a verified interactive shell; no signals sent')


def write_new(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
    path.with_suffix('.sha256').write_text(digest(path) + '\n')


def audit_host():
    subprocess.run([sys.executable, '-B', str(ROOT / 'tools/audit_source_users.py'),
                    '--expected-host', HOST, '--output-dir', str(AUDIT)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approved-plan-sha256')
    parser.add_argument('--reviewed-tool-sha256')
    args = parser.parse_args()
    if args.execute and (socket.gethostname().split('.')[0] != HOST
                         or args.approved_plan_sha256 != PLAN_SHA
                         or args.reviewed_tool_sha256 != digest(__file__)):
        raise ValueError('Execution requires knislab04 and the exact reviewed plan/tool checksums')
    guard = guard_module()
    plan, plan_sha = guard.load_plan(AUDIT / 'cpu_retirement_plan.json')
    target = plan['hosts'][HOST]
    if (plan_sha != PLAN_SHA or target['count'] != 51 or len(target['processes']) != 51
            or target['launcher_pid'] != LAUNCHER or target['worker_roots'] != WORKERS):
        raise ValueError('Only the approved original 51-process ALS tree is permitted')
    report = json.loads(REPORT.read_text())
    original = {p['pid']: p for p in report['processes'] if p.get('blocks_integration')}
    if (report['host'] != HOST or report['root'] != str(ROOT)
            or report['uid'] != os.getuid() or report['host_process_visibility'] != 'host'
            or report['tool_sha256'] != digest(ROOT / 'tools/audit_source_users.py')
            or set(original) != {p['pid'] for p in target['processes']}):
        raise ValueError('Original ALS host report identity or target coverage differs')
    order = children_first({p['pid']: p for p in target['processes']})
    if order[-1] != LAUNCHER:
        raise ValueError('Launcher must be last in the retirement order')
    if not args.execute:
        print(json.dumps(dict(host=HOST, targets=51, launcher=LAUNCHER, workers=WORKERS,
            plan_sha256=plan_sha, tool_sha256=digest(__file__), order='children before parents',
            launcher_is_last=True, signals_sent=False, production_writes=False), indent=2))
        return 0

    observed = guard.processes()
    expected = initial_inventory(target, original, observed, guard, read_context)
    check_parent(target, observed)
    lock = Path(target['lock_file']['path'])
    before = lock.stat()
    descriptors, sent = {}, []
    try:
        for pid in expected:
            descriptors[pid] = guard.pidfd_open(pid)
        initial_inventory(target, original, guard.processes(), guard, read_context)
        for pid in order:
            # Initial states must all be stopped. After the first kill, Linux
            # may change another approved process's state or parent. Keep its
            # pidfd and exact identity guards; do not abandon approved R/S
            # targets as happened in the earlier parent-first AML cleanup.
            if check_one(pid, original[pid], guard.process(pid), read_context):
                guard.pidfd_send(descriptors[pid], signal.SIGKILL)
                sent.append(pid)
        until = time.monotonic() + 10
        while True:
            remaining = [pid for pid, old in expected.items()
                for current in [guard.process(pid)]
                if current and current['start_ticks'] == old['start_ticks'] and current['state'] != 'Z']
            if not remaining or time.monotonic() >= until:
                break
            time.sleep(.1)
        if remaining:
            raise RuntimeError('Targets pending kernel exit; integration blocked: ' + str(remaining))
        after = lock.stat()
        if (before.st_dev, before.st_ino, before.st_size) != (after.st_dev, after.st_ino, after.st_size):
            raise RuntimeError('Stable seed-lock file changed; integration blocked')
    except BaseException as error:
        if sent:
            partial = AUDIT / ('knislab04-partial-retirement-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '.json')
            write_new(partial, dict(status='partial_retirement', host=HOST,
                retirement_plan_sha256=plan_sha, signals_sent=sent, error=str(error),
                integration_allowed=False, existing_files_deleted=False))
            audit_host()
        raise
    finally:
        for fd in descriptors.values():
            os.close(fd)
    path = AUDIT / ('knislab04-retirement-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '.json')
    write_new(path, dict(status='retired', host=HOST, root=str(ROOT),
        retired_at_utc=datetime.now(timezone.utc).isoformat(), retirement_plan_sha256=plan_sha,
        retirement_tool_sha256=digest(__file__), original_host_report=str(REPORT),
        processes=target['processes'], signals_sent=sent, signal='SIGKILL',
        signal_order='children before parents; launcher last', all_target_processes_exited=True,
        stable_lock_file_preserved=True, existing_files_deleted=False, old_receipts_rewritten=False,
        uncheckpointed_RAM_lost=True, GPU_processes_touched=False, AML_processes_touched=False,
        integration_performed=False))
    print(json.dumps(dict(certificate=str(path), ALS_targets_cleared=51,
        explicit_signals=len(sent), remaining_original_ALS_processes=0,
        existing_files_deleted=False, seed_lock_file_preserved=True), indent=2))
    audit_host()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
