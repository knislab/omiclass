#!/usr/bin/env python3
"""Finish the approved AML-only retirement; allow original workers now in R/S.

Default is read-only. Never target a process not in both the original18 and
the reviewed10-survivor audit. No SIGCONT, group signals, file removal or ALS.
"""
import argparse
from datetime import datetime,timezone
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

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'docs/source_dependency_audit'
ORIGINAL=AUDIT/'knislab03-20261213T135016.815512Z.json'
SURVIVORS=AUDIT/'knislab03-20261213T144156.819788Z.json'
TARGETS={434236,434237,436867,1322742,1322743,2462105,2462304,2462713,2467217,2467218}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original_guard():
    spec=importlib.util.spec_from_file_location('aml_orphan_identity_guard',ROOT/'tools/retire_paused_cpu.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def validate_survivors(original,fresh):
    before={p['pid']:p for p in original['processes']}
    after={p['pid']:p for p in fresh['processes'] if p.get('blocks_integration')}
    if len(before)!=18 or set(after)!=TARGETS:
        raise ValueError('Expected exactly the reviewed original18 and10 surviving AML processes')
    for pid,p in after.items():
        old=before.get(pid)
        if not old or any(p[k]!=old[k] for k in ('start_ticks','argv','executable')):
            raise ValueError('Survivor does not match original identity: '+str(pid))
        if p['ppid'] not in before and p['ppid']!=1:
            raise ValueError('Survivor has unreviewed ancestry: '+str(pid))
    return before,after


def validate_live(plan,observed,executable):
    expected={p['pid']:p for p in plan['targets']}
    alive={}
    for pid,old in expected.items():
        p=observed.get(pid)
        if p is None or p['state']=='Z':continue
        if p['start_ticks']!=old['start_ticks'] or p['argv']!=old['argv']:
            raise ValueError('PID reused/command changed; no signal permitted: '+str(pid))
        if executable(pid)!=old['executable']:
            raise ValueError('Executable changed: '+str(pid))
        if p['ppid']!=1 and p['ppid'] not in expected:
            raise ValueError('Unexpected current parent: '+str(pid))
        alive[pid]=p
    found=set(alive)
    while True:
        new=found|{p['pid'] for p in observed.values() if p['ppid'] in found and p['state']!='Z'}
        if new==found:break
        found=new
    if not found<=set(expected):
        raise ValueError('Unreviewed descendant appeared; do not signal it')
    return alive


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--approved-cleanup-sha256')
    args=parser.parse_args();path=AUDIT/'aml_orphan_cleanup_plan.json';guard=original_guard()
    if args.prepare:
        if args.execute:parser.error('Preparation never executes')
        old=json.loads(ORIGINAL.read_text());fresh=json.loads(SURVIVORS.read_text())
        if any(d['host']!='knislab03' or d['root']!=str(ROOT) or d['uid']!=os.getuid()
               or d['host_process_visibility']!='host' for d in (old,fresh)):
            raise ValueError('Host/root/owner report differs')
        before,after=validate_survivors(old,fresh)
        original_plan,original_sha=guard.load_plan(AUDIT/'cpu_retirement_plan.json')
        plan=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),host='knislab03',uid=os.getuid(),
            root=str(ROOT),original_retirement_plan_sha256=original_sha,
            original_report=str(ORIGINAL),original_report_sha256=sha(ORIGINAL),
            survivor_report=str(SURVIVORS),survivor_report_sha256=sha(SURVIVORS),
            original_processes=original_plan['hosts']['knislab03']['processes'],
            targets=[after[k] for k in sorted(after)],
            cleanup_tool_sha256=sha(__file__),retirement_guard_sha256=sha(ROOT/'tools/retire_paused_cpu.py'),
            approved_scope='User approved cleanup only of the10 original AML survivors, including R/S orphans; ALS and integration remain pending',
            signal='SIGKILL by pidfd, leaves before parents; no stopped-state requirement')
        with path.open('x') as stream:json.dump(plan,stream,indent=2)
        path.with_suffix('.sha256').write_text(sha(path)+'\n')
        print(json.dumps(dict(plan=str(path),sha256=sha(path),targets=sorted(TARGETS),signals_sent=False),indent=2));return 0
    expected=path.with_suffix('.sha256').read_text().strip()
    if sha(path)!=expected:raise ValueError('Cleanup plan checksum changed')
    plan=json.loads(path.read_text())
    for file,key in [(ORIGINAL,'original_report_sha256'),(SURVIVORS,'survivor_report_sha256'),
                     (Path(__file__),'cleanup_tool_sha256'),(ROOT/'tools/retire_paused_cpu.py','retirement_guard_sha256')]:
        if sha(file)!=plan[key]:raise ValueError('Cleanup identity evidence/tool changed')
    if not args.execute:
        print(json.dumps(dict(plan_sha256=expected,targets=sorted(TARGETS),signals_sent=False),indent=2));return 0
    if socket.gethostname().split('.')[0]!='knislab03' or args.approved_cleanup_sha256!=expected:
        raise ValueError('Execution requires knislab03 and the exact approved cleanup checksum')
    if os.getuid()!=plan['uid'] or plan['root']!=str(ROOT):raise ValueError('Owner/root differs')
    original_plan,original_sha=guard.load_plan(AUDIT/'cpu_retirement_plan.json')
    if original_sha!=plan['original_retirement_plan_sha256']:raise ValueError('Original plan differs')
    executable=lambda pid:os.readlink('/proc/'+str(pid)+'/exe')
    observed=guard.processes();alive=validate_live(plan,observed,executable)
    # Any original target that was absent from the reviewed survivor audit must
    # remain exited. Never silently expand this cleanup back to18 live targets.
    for old in plan['original_processes']:
        p=observed.get(old['pid'])
        if old['pid'] not in TARGETS and p and p['start_ticks']==old['start_ticks'] and p['state']!='Z':
            raise ValueError('An original non-survivor is live; refresh review before signalling')
    lock=Path(original_plan['hosts']['knislab03']['lock_file']['path']);before_lock=lock.stat()
    descriptors={};sent=[]
    try:
        for pid in alive:descriptors[pid]=guard.pidfd_open(pid)
        alive=validate_live(plan,guard.processes(),executable)
        def depth(pid):
            level=0;seen=set()
            while pid in alive and pid not in seen:
                seen.add(pid);pid=alive[pid]['ppid'];level+=1
            return level
        for pid in sorted(alive,key=lambda p:(-depth(p),p)):
            current=guard.process(pid)
            if current is None or current['state']=='Z':continue
            old=next(p for p in plan['targets'] if p['pid']==pid)
            if current['start_ticks']!=old['start_ticks'] or current['argv']!=old['argv'] or executable(pid)!=old['executable']:
                raise ValueError('Identity changed immediately before signal')
            guard.pidfd_send(descriptors[pid],signal.SIGKILL);sent.append(pid)
        until=time.monotonic()+10
        while True:
            remaining=[old['pid'] for old in plan['original_processes'] for p in [guard.process(old['pid'])]
                       if p and p['start_ticks']==old['start_ticks'] and p['state']!='Z']
            if not remaining or time.monotonic()>=until:break
            time.sleep(.1)
        if remaining:raise RuntimeError('Targets still pending exit; no clearance: '+str(remaining))
    finally:
        for fd in descriptors.values():os.close(fd)
    after_lock=lock.stat()
    if (before_lock.st_dev,before_lock.st_ino,before_lock.st_size)!=(after_lock.st_dev,after_lock.st_ino,after_lock.st_size):
        raise ValueError('Stable lock file changed; investigate')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    cert=AUDIT/('knislab03-retirement-'+stamp+'.json')
    record=dict(status='retired',host='knislab03',root=str(ROOT),retired_at_utc=datetime.now(timezone.utc).isoformat(),
        retirement_plan_sha256=original_sha,orphan_cleanup_plan_sha256=expected,
        processes=plan['original_processes'],survivors_cleaned=sorted(TARGETS),signals_sent=sent,
        signal='SIGKILL',all_target_processes_exited=True,stable_lock_file_preserved=True,
        production_files_deleted=False,old_receipts_rewritten=False,ALS_signals_sent=False,integration_performed=False)
    with cert.open('x') as stream:json.dump(record,stream,indent=2)
    cert.with_suffix('.sha256').write_text(sha(cert)+'\n')
    print(json.dumps(dict(certificate=str(cert),explicit_signals=len(sent),remaining_original_AML_processes=0),indent=2))
    subprocess.run([sys.executable,'-B',str(ROOT/'tools/audit_source_users.py'),
        '--expected-host','knislab03','--output-dir',str(AUDIT)],check=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
