#!/usr/bin/env python3
"""Launch only the reviewed AML replacement, with disk monitoring first.

No signals, seed locks, production writes, ALS launches or automatic retries.
All measurements are sampled observations, not guaranteed instantaneous maxima.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / 'full_runs/aml/internal/results/seed_11/cpu/expression__none__omiclass/attempt_0001'
OUTPUT = REPO / 'stacking_fast_runs/aml_internal_seed11_expression_fixed_six_v1'
MANIFEST = REPO / 'stacking_optimization_audit/manifests/aml_internal_seed11_expression_fixed_six_v1/manifest.json'
REPORT = REPO / 'stacking_optimization_audit/aml_seed11_expression_disk_measurement'


def now():
    return datetime.now(timezone.utc).isoformat()


def allocation(path, seen):
    value = path.stat()
    identity = (value.st_dev, value.st_ino)
    if identity in seen:
        return 0, 0
    seen.add(identity)
    return value.st_blocks * 512, value.st_size


def tree_usage(root):
    """Count allocated blocks once per inode, including directory blocks."""
    seen, stack, errors = set(), [Path(root)], []
    allocated = logical = races = 0
    while stack:
        path = stack.pop()
        try:
            if path.is_symlink():
                continue
            blocks, size = allocation(path, seen)
            allocated += blocks
            if path.is_dir():
                with os.scandir(path) as entries:
                    stack.extend(Path(entry.path) for entry in entries)
            else:
                logical += size
        except FileNotFoundError:
            races += 1
        except OSError as error:
            if len(errors) < 8:
                errors.append(str(error))
    return dict(allocated_bytes=allocated, logical_file_bytes=logical,
                inodes=len(seen), disappeared_during_scan=races, errors=errors), seen


def worker_pids(root_pid):
    parents = {}
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            path = Path('/proc') / name
            if path.stat().st_uid != os.getuid():
                continue
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            parents[int(name)] = int(fields[1])
        except (OSError, ValueError, IndexError):
            pass
    found = {root_pid}
    while True:
        updated = found | {pid for pid, parent in parents.items() if parent in found}
        if updated == found:
            return found
        found = updated


def deleted_scratch_usage(root, root_pid, seen):
    """Include readable open/unlinked scratch files, without double counting."""
    allocated = logical = inaccessible = 0
    prefix = str(Path(root).resolve()) + '/'
    for pid in worker_pids(root_pid):
        references = []
        try:
            references.extend((Path('/proc') / str(pid) / 'fd').iterdir())
            # A memmap can retain an unlinked file without an open Python FD.
            maps = Path('/proc') / str(pid) / 'maps'
            for line in maps.read_text().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == 6 and fields[5].startswith(prefix) and fields[5].endswith(' (deleted)'):
                    references.append(Path('/proc') / str(pid) / 'map_files' / fields[0])
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            inaccessible += 1
        for reference in references:
            try:
                target = os.readlink(reference)
                if not target.startswith(prefix) or not target.endswith(' (deleted)'):
                    continue
                blocks, size = allocation(reference, seen)
                allocated += blocks
                logical += size
            except (FileNotFoundError, ProcessLookupError):
                pass
            except PermissionError:
                inaccessible += 1
    return dict(allocated_bytes=allocated, logical_bytes=logical,
                inaccessible_references=inaccessible)


def filesystem_usage(path):
    path = Path(path)
    while not path.exists():
        path = path.parent
    value = os.statvfs(path)
    return dict(used_bytes=(value.f_blocks - value.f_bfree) * value.f_frsize,
                available_bytes=value.f_bavail * value.f_frsize)


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def measure(command, output, scratch, report, interval=2):
    """Write a baseline before Popen; retain bounded peak/current summaries."""
    started = time.monotonic()
    shared_base = filesystem_usage(output)
    local_base = filesystem_usage(scratch)
    state = dict(status='monitoring', started_at=now(), command=command,
        output=str(output), scratch_root=str(scratch), sample_interval_seconds=interval,
        samples=0, peak_additional_shared_output_bytes=0, peak_local_scratch_bytes=0,
        peak_shared_filesystem_used_delta_bytes=0, peak_local_filesystem_used_delta_bytes=0,
        maximum_sample_gap_seconds=0, scan_errors_observed=0, unreadable_deleted_references=0,
        filesystem_deltas_include_unrelated_activity=True,
        peak_kind='sampled allocated blocks; short-lived peaks between scans can be missed',
        shared_scope='new replacement output only; existing source/audit checkpoints excluded',
        monitor_own_files_excluded=True)
    previous_sample = None

    def sample(pid=None):
        nonlocal previous_sample
        began = time.monotonic()
        shared, _ = tree_usage(output)
        local, seen = tree_usage(scratch)
        deleted = deleted_scratch_usage(scratch, pid, seen) if pid else dict(allocated_bytes=0, inaccessible_references=0)
        local_bytes = local['allocated_bytes'] + deleted['allocated_bytes']
        if previous_sample is not None:
            state['maximum_sample_gap_seconds'] = max(state['maximum_sample_gap_seconds'], began - previous_sample)
        previous_sample = began
        state['samples'] += 1
        state['scan_errors_observed'] += len(shared['errors']) + len(local['errors'])
        state['unreadable_deleted_references'] += deleted['inaccessible_references']
        for field, value in [('peak_additional_shared_output_bytes', shared['allocated_bytes']),
                             ('peak_local_scratch_bytes', local_bytes)]:
            if value > state[field]:
                state[field] = value
                state[field + '_at'] = now()
        for label, path, baseline in [('shared', output, shared_base), ('local', scratch, local_base)]:
            current = filesystem_usage(path)
            field = 'peak_' + label + '_filesystem_used_delta_bytes'
            state[field] = max(state[field], current['used_bytes'] - baseline['used_bytes'])
            state[label + '_filesystem_available_bytes'] = current['available_bytes']
        state['latest'] = dict(time=now(), shared_output=shared, local_named=local,
                               local_deleted_open=deleted, scan_seconds=time.monotonic() - began)
        save(report / 'live.json', state)
        return shared

    sample()  # Monitoring exists before the replacement process can start.
    state['monitor_ready_at'] = now()
    save(report / 'live.json', state)
    process = subprocess.Popen(command, cwd=REPO, start_new_session=True)
    state['replacement_pid'] = process.pid
    print('MONITOR STARTED BEFORE AML; replacement PID:', process.pid, flush=True)
    print('Live disk summary:', report / 'live.json', flush=True)
    while process.poll() is None:
        sample(process.pid)
        time.sleep(interval)
    code = process.wait()
    final = sample()
    receipt = output / 'migration_result.json'
    runtime_path = output / 'runtime_policy.json'
    runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
    migration = json.loads(receipt.read_text()) if receipt.is_file() else {}
    completed = code == 0 and migration.get('status') == 'complete' and runtime.get('cleaned') is True
    state.update(status='complete' if completed else 'failed', finished_at=now(),
        returncode=code, elapsed_seconds=time.monotonic() - started,
        output_bytes_at_exit=final['allocated_bytes'],
        retained_output_bytes_after_completion=final['allocated_bytes'] if completed else None,
        retained_output_logical_bytes=final['logical_file_bytes'],
        runtime_cleaned=runtime.get('cleaned'),
        final_local_scratch_bytes=state['latest']['local_named']['allocated_bytes'])
    # Remove only the monitor's own now-empty container. The runner owns cleanup
    # of its worker scratch. Never recursively remove failed/live worker files.
    if completed:
        try:
            Path(scratch).rmdir()
            state['scratch_container_removed'] = True
            state['final_local_scratch_bytes'] = 0
        except OSError as error:
            state['scratch_container_cleanup_error'] = str(error)
    save(report / 'summary.json', state)
    save(report / 'live.json', state)
    lines = [f'Status: {state["status"]} (exit {code})',
        f'Observed peak additional shared output: {state["peak_additional_shared_output_bytes"] / 2**30:.6f} GiB',
        f'Observed peak local scratch: {state["peak_local_scratch_bytes"] / 2**30:.6f} GiB',
        f'Retained output at exit: {final["allocated_bytes"] / 2**30:.6f} GiB',
        f'Elapsed: {state["elapsed_seconds"] / 3600:.3f} hours',
        f'Sampled every {interval}s; maximum observed sample gap {state["maximum_sample_gap_seconds"]:.3f}s.',
        'Filesystem-wide deltas include unrelated activity; use the attributed job sizes above.',
        'Monitor files are excluded. Inaccessible deleted mappings and between-sample peaks may be missed.']
    (report / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return code if code else (0 if completed else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--run-tag', default='',
                        help='Write a fresh tagged output/report; preserve every earlier attempt')
    args = parser.parse_args()
    if args.run_tag and not args.run_tag.replace('-', '').replace('_', '').isalnum():
        parser.error('--run-tag accepts letters, numbers, hyphens and underscores only')
    output = OUTPUT.with_name(OUTPUT.name + '_' + args.run_tag) if args.run_tag else OUTPUT
    report = REPORT.with_name(REPORT.name + '_' + args.run_tag) if args.run_tag else REPORT
    if not args.execute:
        print(json.dumps(dict(host='knislab03', configuration='AML internal seed 11 expression',
            jobs=50, output=str(output), report=str(report), interval_seconds=2,
            started=False, fits=0), indent=2))
        return 0
    if socket.gethostname().split('.')[0] != 'knislab03':
        raise ValueError('Run this AML-only measurement on knislab03')
    if output.exists() or report.exists():
        raise ValueError('Replacement output or measurement directory already exists; refusing overwrite/relaunch')
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / 'full_runs'))
    from full_runs.tools.run_fixed_six_cpu import check_paused
    from full_runs.tools.cpu_job_runtime import scratch_info
    paused = check_paused(SOURCE)
    info = scratch_info('/tmp')
    report.mkdir(parents=True, exist_ok=False)
    scratch = Path(tempfile.mkdtemp(prefix='omiclass-aml11-expression-measure-', dir=info['root']))
    command = [sys.executable, '-B', str(REPO / 'full_runs/tools/run_fixed_six_cpu.py'),
        '--source-attempt', str(SOURCE), '--output', str(output), '--manifest', str(MANIFEST),
        '--jobs', '50', '--scratch-root', str(scratch), '--execute']
    save(report / 'launch.json', dict(host='knislab03', source_attempt=str(SOURCE),
        paused_old_worker_pids=paused, scratch_info=info, scratch_root=str(scratch),
        command=command, als_started=False, old_cpu_jobs_resumed=False))
    return measure(command, output, scratch, report)


if __name__ == '__main__':
    raise SystemExit(main())
