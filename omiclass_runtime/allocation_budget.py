"""Conservative persistent spend caps, shared by requeues and resubmissions."""
import os
import time

from .io import atomic, lock, read
from .pool_config import settings
from .pool_queue import directory, execution_identity
from .profiles import seconds


class Budget:
    def __init__(self, graph, name, allocation_id):
        self.path=directory(graph)/('budget-'+execution_identity(graph)+'-'+name+'.json')
        options=settings(graph['config']);pool=options['pools'][name]
        options=dict(options,**pool.get('budget',{}))
        self.maximum=options['max_allocation_seconds'] or (
            (options['max_requeues']+1)*seconds(pool['allocation']['time'])*pool.get('allocations',1))
        self.cycles=(options['max_requeues']+1)*pool.get('allocations',1)
        self.max_requeues=options['max_requeues']
        self.key=str(allocation_id)+':'+os.environ.get('SLURM_RESTART_COUNT','0')
        self.wall=seconds(pool['allocation']['time']);self.started=time.time()

    def acquire(self):
        with lock(self.path.with_suffix('.lock')):
            rows=read(self.path) if self.path.exists() else {}
            if self.key in rows:raise ValueError('Allocation cycle already charged; refusing duplicate controller')
            spent=sum(row['charged_seconds'] for row in rows.values())
            if (int(os.environ.get('SLURM_RESTART_COUNT','0'))>self.max_requeues or
                    len(rows)>=self.cycles or spent+self.wall>self.maximum):
                raise ValueError('Allocation requeue/cumulative-time budget exhausted')
            rows[self.key]=dict(started_at=self.started,charged_seconds=self.wall,status='reserved')
            atomic(self.path,rows)

    def finish(self):
        with lock(self.path.with_suffix('.lock')):
            rows=read(self.path)
            rows[self.key].update(charged_seconds=min(self.wall,time.time()-self.started),status='finished')
            atomic(self.path,rows)
