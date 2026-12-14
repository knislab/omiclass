#!/usr/bin/env python3
"""Retire only the verified frozen11 AML survivors; preserve existing files."""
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
TARGETS={434236,434237,436867,1322742,1322743,2346776,2462105,2462304,2462713,2467217,2467218}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def check_live(expected,current,exe,initial=True):
    alive={}
    for pid,old in expected.items():
        p=current.get(pid)
        if p is None or p['state']=='Z':continue
        if p['start_ticks']!=old['start_ticks'] or p['argv']!=old['argv'] or exe(pid)!=old['executable']:
            raise ValueError('PID identity changed; no signal permitted: '+str(pid))
        if initial and p['state'] not in {'T','t'}:raise ValueError('Inventory is no longer frozen: '+str(pid))
        alive[pid]=p
    found=set(alive)
    while True:
        new=found|{p['pid'] for p in current.values() if p['ppid'] in found and p['state']!='Z'}
        if new==found:break
        found=new
    if not found<=set(expected):raise ValueError('New descendant outside frozen inventory; no signals permitted')
    return alive


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-report',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--reviewed-report-sha256')
    parser.add_argument('--reviewed-tool-sha256')
    args=parser.parse_args();path=args.frozen_report.resolve()
    if sha(path)!=path.with_suffix('.sha256').read_text().strip():raise ValueError('Frozen report checksum differs')
    frozen=json.loads(path.read_text());expected={p['pid']:p for p in frozen['frozen_inventory']}
    if (frozen['status']!='frozen' or frozen['host']!='knislab03' or frozen['root']!=str(ROOT)
            or frozen['uid']!=os.getuid() or set(expected)!=TARGETS
            or frozen['unattributed_for_review'] or frozen['pending_stop_pids']):
        raise ValueError('Only the fully attributed frozen11 AML inventory is permitted')
    original=json.loads((AUDIT/'knislab03-20261213T135016.815512Z.json').read_text())
    before={p['pid']:p for p in original['processes']}
    freezer=module('frozen_aml_attribution',ROOT/'tools/freeze_aml_survivors.py')
    if sha(ROOT/'tools/freeze_aml_survivors.py')!=frozen['tool_sha256']:raise ValueError('Attribution tool changed')
    for pid,p in expected.items():
        if pid in before:
            if any(p[k]!=before[pid][k] for k in ['start_ticks','argv','executable']):raise ValueError('Original AML identity differs')
        else:
            parent=expected.get(p['ppid'])
            if not parent or freezer.child_reason(p,parent,parent['executable']):raise ValueError('New child attribution failed')
    guard=module('frozen_aml_identity',ROOT/'tools/retire_paused_cpu.py')
    plan,plan_sha=guard.load_plan(AUDIT/'cpu_retirement_plan.json')
    if not args.execute:
        print(json.dumps(dict(targets=sorted(expected),new_child=2346776,report_sha256=sha(path),
            tool_sha256=sha(__file__),signals_sent=False),indent=2));return 0
    if (socket.gethostname().split('.')[0]!='knislab03' or args.reviewed_report_sha256!=sha(path)
            or args.reviewed_tool_sha256!=sha(__file__)):
        raise ValueError('Requires knislab03 and reviewed report/tool checksums')
    exe=lambda pid:os.readlink('/proc/'+str(pid)+'/exe')
    alive=check_live(expected,guard.processes(),exe)
    lock=Path(plan['hosts']['knislab03']['lock_file']['path']);lock_before=lock.stat()
    fds={};sent=[]
    try:
        for pid in alive:fds[pid]=guard.pidfd_open(pid)
        alive=check_live(expected,guard.processes(),exe)
        def depth(pid):
            n=0;seen=set()
            while pid in alive and pid not in seen:seen.add(pid);pid=alive[pid]['ppid'];n+=1
            return n
        for pid in sorted(alive,key=lambda p:(-depth(p),p)):
            current=guard.process(pid)
            if current is None or current['state']=='Z':continue
            old=expected[pid]
            if current['start_ticks']!=old['start_ticks'] or current['argv']!=old['argv'] or exe(pid)!=old['executable']:
                raise ValueError('Identity changed immediately before signal')
            # A parent death can change another approved target's state. Its
            # pidfd/identity stays pinned; do not abandon approved R/S orphans.
            guard.pidfd_send(fds[pid],signal.SIGKILL);sent.append(pid)
        all_old={p['pid']:p for p in plan['hosts']['knislab03']['processes']};all_old.update(expected)
        until=time.monotonic()+10
        while True:
            left=[pid for pid,old in all_old.items() for p in [guard.process(pid)]
                  if p and p['start_ticks']==old['start_ticks'] and p['state']!='Z']
            if not left or time.monotonic()>=until:break
            time.sleep(.1)
        if left:raise RuntimeError('Processes pending kernel exit: '+str(left))
    finally:
        for fd in fds.values():os.close(fd)
    after=lock.stat()
    if (lock_before.st_dev,lock_before.st_ino,lock_before.st_size)!=(after.st_dev,after.st_ino,after.st_size):
        raise RuntimeError('Stable lock file changed')
    cert=AUDIT/('knislab03-retirement-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    result=dict(status='retired',host='knislab03',root=str(ROOT),retired_at_utc=datetime.now(timezone.utc).isoformat(),
        retirement_plan_sha256=plan_sha,processes=plan['hosts']['knislab03']['processes'],
        frozen_report=str(path),frozen_report_sha256=sha(path),additional_attributed_processes=[expected[2346776]],
        signals_sent=sent,signal='SIGKILL',all_target_processes_exited=True,stable_lock_file_preserved=True,
        existing_files_deleted=False,old_receipts_rewritten=False,ALS_processes_touched=False,integration_performed=False)
    with cert.open('x') as stream:json.dump(result,stream,indent=2)
    cert.with_suffix('.sha256').write_text(sha(cert)+'\n')
    print(json.dumps(dict(certificate=str(cert),frozen_targets_cleared=len(expected),
        remaining_original_or_attributed_AML_processes=0,existing_files_deleted=False),indent=2))
    subprocess.run([sys.executable,'-B',str(ROOT/'tools/audit_source_users.py'),
        '--expected-host','knislab03','--output-dir',str(AUDIT)],check=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
