"""Detect Linux/Slurm allocation bounds and sample owned processes; no packages."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import time

from .metrics import process_tree
from .profiles import GIB, bytes_value


def memory_bounds():
    info = {line.split(':')[0]: int(line.split()[1]) * 1024
            for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line}
    total, available = info['MemTotal'], info['MemAvailable']
    for name in ('SLURM_MEM_PER_NODE',):
        value = os.environ.get(name, '0')
        if value.isdigit() and int(value):
            total = min(total, int(value) * 1024 ** 2)
    if os.environ.get('SLURM_MEM_PER_CPU', '').isdigit():
        total = min(total, int(os.environ['SLURM_MEM_PER_CPU']) * 1024 ** 2 * len(os.sched_getaffinity(0)))
    # Follow the process's actual cgroup and all parent limits, not just the root
    # cgroup. Slurm commonly constrains a parent job cgroup rather than batch.
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _, controllers, relative = line.split(':', 2)
        if controllers and 'memory' not in controllers.split(','):
            continue
        for mount in Path('/proc/self/mountinfo').read_text().splitlines():
            before, after = mount.split(' - ', 1)
            fields = before.split(); kind = after.split()[0]
            if kind not in {'cgroup', 'cgroup2'} or (kind == 'cgroup' and 'memory' not in after):
                continue
            mount_root, mountpoint = fields[3], Path(fields[4])
            relative_path = Path(relative)
            try:
                path = mountpoint / relative_path.relative_to(mount_root)
            except ValueError:
                continue
            while path == mountpoint or mountpoint in path.parents:
                try:
                    limit = (path / ('memory.max' if kind == 'cgroup2' else 'memory.limit_in_bytes')).read_text().strip()
                    current = int((path / ('memory.current' if kind == 'cgroup2' else 'memory.usage_in_bytes')).read_text())
                    if limit != 'max':
                        total = min(total, int(limit))
                        available = min(available, max(0, int(limit) - current))
                except (OSError, ValueError):
                    pass
                if path == mountpoint:
                    break
                path = path.parent
    return total, min(total, available)


def detect(pool, scratch):
    cpus = sorted(os.sched_getaffinity(0))
    allocated = (os.environ.get('SLURM_CPUS_ON_NODE') if pool.get('allocation', {}).get('exclusive')
                 else os.environ.get('SLURM_CPUS_PER_TASK')) or os.environ.get('SLURM_CPUS_ON_NODE')
    if allocated and allocated.isdigit():
        cpus = cpus[:int(allocated)]
    limits = pool.get('limits', {})
    cpus = cpus[:limits.get('cpus', len(cpus))]
    memory, available = memory_bounds()
    if 'memory' in limits:
        memory = min(memory, bytes_value(limits['memory']))
    memory = int(memory * (1 - float(limits.get('ram_safety_fraction', .2))))
    free = shutil.disk_usage(scratch).free
    # Reserve the configured free-space margin before admitting concurrent
    # workers; a per-worker free-space check alone can promise the margin twice.
    scratch_free = max(0, free - int(float(limits.get('minimum_scratch_free_gib', 0)) * GIB))
    scratch_bytes = min(scratch_free, int(float(limits.get('scratch_gib', free / GIB)) * GIB))
    devices = [d.strip() for d in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
               if d.strip() and d.strip() not in {'-1', 'NoDevFiles'}] if pool['kind'] == 'gpu' else []
    return dict(cpus=cpus, memory=memory, available_memory=available,
                scratch=scratch_bytes, gpus=devices,
                gpu_namespace='slurm-job:'+os.environ['SLURM_JOB_ID'] if os.environ.get('SLURM_JOB_ID') else 'host',
                detected_at=time.time(), memory_scope='host, Slurm and ancestor cgroup minimum')


def usage(pid, gpu_devices=()):
    pids = process_tree(pid); rss = pss = ticks = 0
    errors = 0
    for child in pids:
        try:
            stat = Path(f'/proc/{child}/stat').read_text().rsplit(')', 1)[1].split()
            ticks += sum(int(stat[i]) for i in (11, 12, 13, 14))
            try:
                lines = Path(f'/proc/{child}/smaps_rollup').read_text().splitlines()
            except OSError:
                lines = Path(f'/proc/{child}/status').read_text().splitlines()
            child_rss = child_pss = 0
            for line in lines:
                if line.startswith(('Rss:', 'VmRSS:')):
                    child_rss = int(line.split()[1]) * 1024
                elif line.startswith('Pss:'):
                    child_pss = int(line.split()[1]) * 1024
            rss += child_rss
            pss += child_pss or child_rss
        except (OSError, ValueError, IndexError):
            errors += 1
    result = dict(rss_bytes=rss, pss_bytes=pss,
                  cpu_seconds=ticks / os.sysconf('SC_CLK_TCK'), measurement_errors=errors,
                  gpu_utilization_percent=None, gpu_vram_bytes=None)
    if gpu_devices and shutil.which('nvidia-smi'):
        try:
            command = ['nvidia-smi', '--format=csv,noheader,nounits',
                       '--query-compute-apps=pid,used_memory']
            response = subprocess.run(command, capture_output=True, text=True, timeout=3)
            if response.returncode == 0:
                rows = list(csv.reader(response.stdout.splitlines()))
                result['gpu_vram_bytes'] = sum(int(r[1]) * 1024 ** 2 for r in rows
                    if len(r) >= 2 and r[0].strip().isdigit() and int(r[0]) in pids and r[1].strip().isdigit())
            response = subprocess.run(['nvidia-smi', '-i', ','.join(gpu_devices),
                '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=3)
            values = [float(v.strip()) for v in response.stdout.splitlines() if v.strip().isdigit()]
            if response.returncode == 0 and values:
                result['gpu_utilization_percent'] = sum(values) / len(values)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            result['measurement_errors'] += 1
    return result
