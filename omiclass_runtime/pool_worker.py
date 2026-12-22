"""Bind one existing native stage worker to its dispatcher reservation."""
import argparse
import os


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpus', required=True)
    p.add_argument('--claim-fd', type=int, required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--node', required=True)
    args = p.parse_args()
    os.fstat(args.claim_fd)  # inherited flock survives a dispatcher crash
    cpus = {int(v) for v in args.cpus.split(',')}
    if not cpus or not cpus <= os.sched_getaffinity(0):
        raise ValueError('Worker CPU reservation is outside the allocation')
    os.sched_setaffinity(0, cpus)
    os.environ['SLURM_CPUS_PER_TASK'] = os.environ.get('OMICLASS_POOL_MAX_CPUS',str(len(cpus)))
    if os.environ.get('OMICLASS_PHASE_DIRECTORY'):
        os.environ['OMICLASS_PHASE_OWNER']=str(os.getpid())
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    from .cli import main as worker
    raise SystemExit(worker(['worker', '--manifest', args.manifest, '--node', args.node]))


if __name__ == '__main__':
    main()
