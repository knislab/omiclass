#!/usr/bin/env python3
"""Host-local, read-only process/source audit; never sends a signal or fits.

Run in each existing host terminal. Optional output is a new audit report only.
Shared job status is deliberately not treated as a live-process certificate.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

ENV_KEYS = ('PYTHONPATH', 'OMICLASS_CACHE_ROOT', 'OMICLASS_CHECKPOINT_ROOT',
            'OMICLASS_EXECUTION_COMPATIBILITY', 'OMICLASS_ALLOCATION_FILE',
            'OMICLASS_SCRATCH_ROOT', 'R_HOME', 'R_LIBS', 'R_LIBS_USER', 'R_LIBS_SITE')


def process(pid):
    base = Path('/proc') / str(pid)
    try:
        if base.stat().st_uid != os.getuid():
            return None
        fields = (base/'stat').read_text().rsplit(')', 1)[1].split()
        argv = [x.decode(errors='replace') for x in (base/'cmdline').read_bytes().split(b'\0') if x]
        environment = dict(x.decode(errors='replace').split('=', 1)
                           for x in (base/'environ').read_bytes().split(b'\0') if b'=' in x)
        return dict(pid=pid, ppid=int(fields[1]), state=fields[0], start_ticks=fields[19],
                    argv=argv, cwd=os.readlink(base/'cwd') if fields[0] != 'Z' else '',
                    executable=os.readlink(base/'exe') if fields[0] != 'Z' else '',
                    environment={k:environment[k] for k in ENV_KEYS if k in environment})
    except (OSError, ValueError, IndexError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-host', required=True)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    host = socket.gethostname().split('.')[0]
    if host != args.expected_host:
        parser.error('Expected '+args.expected_host+', got '+host+'; no report written')
    root = str(args.root.resolve())
    procs = {pid:p for entry in Path('/proc').iterdir() if entry.name.isdigit()
             for pid in [int(entry.name)] for p in [process(pid)] if p}
    excluded = {os.getpid()}
    cursor = procs.get(os.getpid())
    while cursor and cursor['ppid'] not in excluded:
        excluded.add(cursor['ppid'])
        cursor = procs.get(cursor['ppid'])
    roots = set()
    for pid, p in procs.items():
        if pid in excluded or not p['argv'] or p['state'] == 'Z':
            continue
        name = Path(p['argv'][0]).name.lower()
        python_or_r = name.startswith(('python', 'pypy', 'rscript')) or name in {'r', 'r.bin'}
        scientific_script = any(Path(a).name in {'run_cpu.py', 'run_gpu.py', 'model_worker.py',
            'model_runner.py', 'run_fixed_six_cpu.py', 'measure_aml_fixed_six.py'} for a in p['argv'][1:])
        bound = root in ' '.join(p['argv']) or p['cwd'].startswith(root) or root in p['environment'].get('PYTHONPATH', '')
        if bound and (python_or_r or scientific_script):
            roots.add(pid)
    found = set(roots)
    while True:
        expanded = found | {pid for pid,p in procs.items() if p['ppid'] in found and pid not in excluded}
        if expanded == found:
            break
        found = expanded
    records = []
    for pid in sorted(found):
        p = procs[pid]
        p['classification'] = 'source_bound_process' if pid in roots else 'descendant'
        editor = any(Path(a).name in {'run-jedi-language-server.py', 'jedi-language-server'}
                     for a in p['argv'][1:])
        if editor:
            p['classification'] = 'editor_language_server'
        p['blocks_integration'] = not editor and p['state'] != 'Z'
        p['paused'] = p['state'] in {'T', 't'}
        for i, arg in enumerate(p['argv']):
            if Path(arg).name == 'model_worker.py' and i+1 < len(p['argv']):
                request = Path(p['argv'][i+1])
                if not request.is_absolute():
                    request = Path(p['cwd'])/request
                try:
                    content = request.read_bytes()
                    data = json.loads(content)
                    job = data['job']
                    p['job'] = dict(configuration=job['id'], lane=job.get('lane'),
                        seed=data['plan'].get('seed'), request=str(request.resolve()),
                        request_sha256=hashlib.sha256(content).hexdigest(),
                        shared=data['plan'].get('shared'), fingerprint=data.get('fingerprint'))
                except (OSError, ValueError, KeyError) as error:
                    p['request_error'] = str(error)
        # Keep actual benchmark commands, not arbitrary large inline programs.
        p['argv'] = [a if len(a) <= 4096 else a[:4096]+' [truncated]' for a in p['argv']]
        records.append(p)
    init_name = Path('/proc/1/comm').read_text().strip()
    limited = 'codex' in init_name or 'sandbox' in init_name
    blocking = [p['pid'] for p in records if p['blocks_integration']]
    report = dict(host=host, captured_at_utc=datetime.now(timezone.utc).isoformat(),
        tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        root=root, uid=os.getuid(), host_process_visibility='sandbox_limited' if limited else 'host',
        source_bound_root_pids=sorted(roots), process_count=len(records), processes=records,
        signals_sent=False, fits=0, production_writes=False,
        blocking_source_pids=blocking, quiescent=not blocking and not limited,
        warning='A report is a point-in-time observation; keep launchers disabled before integration.')
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        name = host+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')+'.json'
        with (args.output_dir/name).open('x') as stream:
            json.dump(report, stream, indent=2)
        report['report_path'] = str(args.output_dir/name)
    print(json.dumps(report, indent=2))
    return 2 if limited else 0


if __name__ == '__main__':
    raise SystemExit(main())
