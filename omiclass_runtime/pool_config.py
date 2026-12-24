"""Validated allocation-pool settings, separate from scientific configuration."""
import math
import re

from .profiles import bytes_value, seconds

DEFAULTS = dict(poll_seconds=2, sample_seconds=5, storage_sample_seconds=30,
                drain_seconds=600, terminate_seconds=60, max_attempts=3,
                retry_delay_seconds=30, idle_timeout_seconds=120,
                checkpoint_quantum_seconds=300, memory_pressure_seconds=15,
                storage_reconcile_seconds=300, phase_lease_seconds=30,
                fairness_seconds=300, fairness_priority_step=25,
                max_requeues=2, max_allocation_seconds=0)


def settings(config):
    return dict(DEFAULTS, **config.get('pool', {}))


def validate(value):
    if not isinstance(value, dict) or set(value) - (set(DEFAULTS) | {'pools', 'storage'}):
        raise ValueError('Unknown allocation-pool settings')
    for name, default in DEFAULTS.items():
        number = float(value.get(name, default))
        if not math.isfinite(number) or number < 0 or (name in {'poll_seconds', 'sample_seconds', 'max_attempts'} and number <= 0):
            raise ValueError('Invalid pool setting: ' + name)
    for key in ('max_attempts','max_requeues'):
        if not isinstance(value.get(key,DEFAULTS[key]),int):
            raise ValueError(key+' must be an integer')
    storage = value.get('storage', {})
    if set(storage) - {'budget_gib', 'minimum_free_gib', 'admission'}:
        raise ValueError('Unknown persistent storage limits')
    if storage.get('admission','ledger') not in {'ledger','filesystem'}:
        raise ValueError('Unknown storage admission policy')
    for key,number in storage.items():
        if key=='admission':continue
        if not math.isfinite(float(number)) or float(number) < 0:
            raise ValueError('Storage limits must be finite and nonnegative')
    pools = value.get('pools', {})
    if not pools:
        raise ValueError('Configure at least one allocation pool')
    for name, pool in pools.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError('Invalid allocation pool name')
        if set(pool) - {'kind', 'allocations', 'allocation', 'limits','budget'} or pool.get('kind') not in {'cpu', 'gpu'}:
            raise ValueError('Unknown pool fields or invalid kind: ' + name)
        budget=pool.get('budget',{})
        if set(budget)-{'max_requeues','max_allocation_seconds'}:
            raise ValueError('Unknown allocation budget fields')
        for key,number in budget.items():
            if not math.isfinite(float(number)) or float(number)<0 or (key=='max_requeues' and not isinstance(number,int)):
                raise ValueError('Invalid allocation budget: '+key)
        if not isinstance(pool.get('allocations', 1), int) or pool.get('allocations', 1) <= 0:
            raise ValueError('Allocation count must be positive')
        allocation = pool.get('allocation', {})
        if set(allocation) - {'partition', 'account', 'qos', 'constraint', 'cpus', 'memory',
                              'gpus', 'gpu_type', 'time', 'exclusive', 'nice', 'requeue'}:
            raise ValueError('Unknown Slurm allocation fields: ' + name)
        if 'time' not in allocation or seconds(allocation['time']) <= 0:
            raise ValueError('Allocation requires a positive wall time')
        if (not isinstance(allocation.get('cpus',1),int) or not isinstance(allocation.get('gpus',0),int)
                or allocation.get('cpus', 1) <= 0 or allocation.get('gpus', 0) < 0):
            raise ValueError('Invalid allocation CPU/GPU count')
        if 'memory' in allocation:
            bytes_value(allocation['memory'])  # zero means all Slurm node RAM
        if pool['kind'] == 'gpu' and allocation.get('gpus', 0) < 1:
            raise ValueError('GPU pool must request GPUs')
        if pool['kind'] == 'cpu' and allocation.get('gpus', 0):
            raise ValueError('CPU pool cannot request GPUs')
        limits = pool.get('limits', {})
        if set(limits) - {'cpus', 'memory', 'scratch_gib', 'max_concurrent', 'ram_safety_fraction', 'minimum_scratch_free_gib'}:
            raise ValueError('Unknown pool capacity limits: ' + name)
        if not 0 <= float(limits.get('ram_safety_fraction', .2)) < 1:
            raise ValueError('RAM safety fraction must be in [0,1)')
        for key in ('cpus', 'max_concurrent'):
            if key in limits and (not isinstance(limits[key], int) or limits[key] < 1):
                raise ValueError('Pool ' + key + ' must be a positive integer')
        if 'memory' in limits and bytes_value(limits['memory']) <= 0:
            raise ValueError('Pool memory limit must be positive')
        for key in ('scratch_gib', 'minimum_scratch_free_gib'):
            if key in limits and (not math.isfinite(float(limits[key])) or float(limits[key]) < 0):
                raise ValueError('Invalid pool scratch limit')
