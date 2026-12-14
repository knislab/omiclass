#!/usr/bin/env python3
"""Read-only gate for replacing the maintained source after approved retirement."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/'docs/source_dependency_audit'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-age-minutes', type=float, default=60)
    args = parser.parse_args()
    blockers = []
    reports = {}
    now = datetime.now(timezone.utc)
    tool_sha = digest(ROOT/'tools/audit_source_users.py')
    for host in ('knislab01','knislab02','knislab03','knislab04'):
        paths = sorted(AUDIT.glob(host+'-20*.json'))
        if not paths:
            blockers.append(host+': missing host report')
            continue
        path = paths[-1]
        data = json.loads(path.read_text())
        age = (now-datetime.fromisoformat(data['captured_at_utc'])).total_seconds()/60
        reports[host] = dict(path=str(path),age_minutes=age,
            blocking_pids=data.get('blocking_source_pids'),quiescent=data.get('quiescent'))
        if not (data['host']==host and data['root']==str(ROOT) and data['uid']==os.getuid()
                and data['host_process_visibility']=='host' and data['tool_sha256']==tool_sha):
            blockers.append(host+': report identity/visibility differs')
        if age < -1 or age > args.max_age_minutes:
            blockers.append(host+': refresh stale host report')
        if data.get('blocking_source_pids') or not data.get('quiescent'):
            blockers.append(host+': source-dependent processes remain')
    path = ROOT/'tools/retire_paused_cpu.py'
    spec = importlib.util.spec_from_file_location('retirement_clearance_guard',path)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    try:
        plan, plan_sha = guard.load_plan(AUDIT/'cpu_retirement_plan.json')
        for host in ('knislab03','knislab04'):
            files = sorted(AUDIT.glob(host+'-retirement-20*.json'))
            if not files:
                blockers.append(host+': approved retirement certificate absent')
                continue
            p = files[-1]
            if digest(p) != p.with_suffix('.sha256').read_text().strip():
                raise ValueError('Retirement certificate checksum differs: '+host)
            record = json.loads(p.read_text())
            if not (record['status']=='retired' and record['host']==host
                    and record['retirement_plan_sha256']==plan_sha
                    and record['processes']==plan['hosts'][host]['processes']
                    and record['all_target_processes_exited'] and record['stable_lock_file_preserved']):
                raise ValueError('Retirement certificate target/scope differs: '+host)
    except (OSError, ValueError, KeyError) as error:
        blockers.append('Retirement evidence: '+str(error))
    print(json.dumps(dict(ready=not blockers,blockers=blockers,host_reports=reports,
        writes=False,signals_sent=False,condition='Keep all benchmark launchers disabled between fresh reports and source integration'),indent=2))
    return 1 if blockers else 0


if __name__=='__main__':
    raise SystemExit(main())
