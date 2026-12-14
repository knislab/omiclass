#!/usr/bin/env python3
"""Freeze only verified original AML survivors and attributable children.

SIGSTOP only, no termination/continuation, no file cleanup. Original anchors
are verified before signals; parents freeze before discovering new children.
Unattributed descendants are recorded and never signalled.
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
ANCHORS={434236,434237,436867,1322742,1322743,2462105,2462304,2462713,2467217,2467218}
CHECKPOINT=str(ROOT/'full_runs/aml/internal/results/seed_11/cpu/expression__none__omiclass/checkpoints_v2')
CACHE=str(ROOT/'full_runs/aml/internal/results/seed_11/shared/execution_cache_v2_cpu')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_guard():
    spec=importlib.util.spec_from_file_location('aml_freeze_guard',ROOT/'tools/retire_paused_cpu.py')
    guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard);return guard


def detail(guard,pid):
    p=guard.process(pid)
    if p is None or p['state']=='Z':return p
    base=Path('/proc')/str(pid)
    try:
        p['executable']=os.readlink(base/'exe')
        env=dict(v.decode(errors='replace').split('=',1) for v in (base/'environ').read_bytes().split(b'\0') if b'=' in v)
    except (FileNotFoundError,ProcessLookupError):
        return None
    p['environment']={k:env.get(k) for k in ['OMICLASS_CHECKPOINT_ROOT','OMICLASS_CACHE_ROOT','PYTHONPATH']}
    return p


def check_context(p,executable):
    if p.get('executable')!=executable:return 'Executable differs from original AML Python'
    env=p.get('environment',{})
    if env.get('OMICLASS_CHECKPOINT_ROOT')!=CHECKPOINT or env.get('OMICLASS_CACHE_ROOT')!=CACHE:
        return 'Inherited checkpoint/cache paths do not match original AML attempt'
    return None


def child_reason(p,parent,executable):
    if p['ppid']!=parent['pid'] or int(p['start_ticks'])<int(parent['start_ticks']):
        return 'No stable chronological parent link to a verified AML process'
    reason=check_context(p,executable)
    if reason:return reason
    argv=p['argv']
    if '-m' in argv:
        i=argv.index('-m')
        if i+1<len(argv) and argv[i+1]=='joblib.externals.loky.backend.popen_loky_posix':
            if '--process-name' in argv and any(a.startswith('LokyProcess-') for a in argv):return None
    if '-c' in argv:
        i=argv.index('-c');code=argv[i+1] if i+1<len(argv) else ''
        if (code.startswith('from joblib.externals.loky.backend.resource_tracker import main;') or
                code.startswith('from multiprocessing.resource_tracker import main;')):
            return None
    return 'Command is not a recognized joblib worker/resource tracker'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',action='store_true')
    parser.add_argument('--reviewed-tool-sha256')
    args=parser.parse_args();guard=load_guard()
    original=json.loads((AUDIT/'knislab03-20261213T135016.815512Z.json').read_text())
    before={p['pid']:p for p in original['processes']}
    if not ANCHORS<=set(before) or original['host']!='knislab03' or original['uid']!=os.getuid():
        raise ValueError('Original AML audit identity differs')
    if not args.freeze:
        print(json.dumps(dict(anchors=sorted(ANCHORS),tool_sha256=sha(__file__),signals_sent=False),indent=2));return 0
    if socket.gethostname().split('.')[0]!='knislab03' or args.reviewed_tool_sha256!=sha(__file__):
        raise ValueError('Freeze only on knislab03 using the reviewed tool checksum')
    guard.load_plan(AUDIT/'cpu_retirement_plan.json')
    known={};fds={};sent=[];new_children=[];review={};deadline=time.monotonic()+30
    # Validate every live original anchor before the first STOP. Parent changes
    # to PID1 are expected after the approved coordinator retirement.
    for pid in sorted(ANCHORS):
        p=detail(guard,pid)
        if p is None or p['state']=='Z':continue
        old=before[pid]
        if any(p[k]!=old[k] for k in ['start_ticks','argv','executable']):
            raise ValueError('Original anchor identity changed; no signals sent: '+str(pid))
        reason=check_context(p,old['executable'])
        if reason or p['ppid'] not in ANCHORS|{1}:
            raise ValueError('Anchor context/ancestry not confirmed: '+str(pid)+' '+str(reason))
        known[pid]=p
    executable=before[next(iter(ANCHORS))]['executable']
    def stop(p):
        pid=p['pid']
        try:fd=guard.pidfd_open(pid)
        except ProcessLookupError:return
        fds[pid]=fd
        current=detail(guard,pid)
        if current is None or current['state']=='Z':return
        if any(current[k]!=p[k] for k in ['start_ticks','argv','executable']):
            raise ValueError('Identity changed before freezing: '+str(pid))
        if current['state'] not in {'T','t'}:
            guard.pidfd_send(fd,signal.SIGSTOP);sent.append(pid)
    try:
        def depth(pid):
            n=0;seen=set()
            while pid in known and pid not in seen:seen.add(pid);pid=known[pid]['ppid'];n+=1
            return n
        for pid in sorted(known,key=lambda x:(depth(x),x)):stop(known[pid])
        previous=None;stable=0
        while time.monotonic()<deadline:
            current=guard.processes();alive={pid:p for pid,old in known.items() for p in [current.get(pid)]
                if p and p['start_ticks']==old['start_ticks'] and p['state']!='Z'}
            pending=[pid for pid,p in alive.items() if p['state'] not in {'T','t'}]
            candidates=[p for p in current.values() if p['state']!='Z' and p['ppid'] in alive and p['pid'] not in known]
            added=False
            for candidate in candidates:
                parent=alive[candidate['ppid']]
                if parent['state'] not in {'T','t'}:continue
                p=detail(guard,candidate['pid'])
                if p is None or p['state']=='Z':continue
                reason=child_reason(p,parent,executable)
                if reason:
                    review[p['pid']]=dict(process=p,reason=reason);continue
                known[p['pid']]=p;new_children.append(dict(process=p,parent_start_ticks=parent['start_ticks'],
                    evidence='Verified original-AML parent frozen; matching Python, loky role and inherited exact AML paths'))
                stop(p);added=True
            signature=tuple(sorted((pid,p['start_ticks'],p['state']) for pid,p in alive.items()))
            if not added and not pending and signature==previous:stable+=1
            else:stable=0
            previous=signature
            if stable>=2:break
            time.sleep(.1)
        final=guard.processes();inventory=[]
        for pid,old in known.items():
            p=final.get(pid)
            if p and p['start_ticks']==old['start_ticks'] and p['state']!='Z':
                inventory.append(dict(**old,final_state=p['state']))
        # An already reparented new orphan has lost the live ancestry needed
        # for automatic attribution. Report matching AML context, never signal it.
        for pid,p in final.items():
            if pid in known or pid==os.getpid() or p['state']=='Z':continue
            try:extra=detail(guard,pid)
            except OSError:continue
            if extra and extra.get('environment',{}).get('OMICLASS_CHECKPOINT_ROOT')==CHECKPOINT:
                review[pid]=dict(process=extra,reason='AML environment matches but no frozen verified parent link was established; untouched')
        pending=[p['pid'] for p in inventory if p['final_state'] not in {'T','t'}]
        status='frozen' if not pending and not review else 'review_required'
        report=dict(status=status,host='knislab03',root=str(ROOT),uid=os.getuid(),
            captured_at_utc=datetime.now(timezone.utc).isoformat(),tool_sha256=sha(__file__),
            original_report_sha256=sha(AUDIT/'knislab03-20261213T135016.815512Z.json'),
            frozen_inventory=inventory,attributed_new_descendants=new_children,
            unattributed_for_review=list(review.values()),pending_stop_pids=pending,
            stop_signals_sent=sent,termination_signals_sent=False,continuation_signals_sent=False,
            production_files_modified=False,ALS_processes_touched=False,integration_performed=False)
        out=AUDIT/('knislab03-aml-frozen-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
        with out.open('x') as stream:json.dump(report,stream,indent=2)
        out.with_suffix('.sha256').write_text(sha(out)+'\n')
        print(json.dumps(dict(report=str(out),status=status,frozen=len(inventory),
            new_descendant_pids=[x['process']['pid'] for x in new_children],
            review=list(review),pending_stop=pending,termination_signals_sent=False),indent=2))
    finally:
        for fd in fds.values():os.close(fd)
    subprocess.run([sys.executable,'-B',str(ROOT/'tools/audit_source_users.py'),
        '--expected-host','knislab03','--output-dir',str(AUDIT)],check=True)
    return 0 if status=='frozen' else 1


if __name__=='__main__':raise SystemExit(main())
