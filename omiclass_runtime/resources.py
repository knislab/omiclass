"""Operational resource limits; no estimator/search numerical settings."""
import os


def cpu_limit(requested=1,environ=None,affinity=None):
    env=os.environ if environ is None else environ
    available=(len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1) if affinity is None else affinity
    limits=[available]
    if int(requested)!=-1:limits.append(max(1,int(requested)))
    if env.get('SLURM_CPUS_PER_TASK'):limits.append(max(1,int(env['SLURM_CPUS_PER_TASK'])))
    return min(limits)
