"""Background single-owner storage ledger, outside the admission critical path.

Inventory memory is proportional to file count, deduplicated by device/inode.
Publication hints are incremental; periodic reconciliation covers unmanaged
writes and crashed writers. Snapshots explicitly expose accounting staleness.
"""
import os
from pathlib import Path
import json
import threading
import time
import stat

from .io import atomic
from .pool_queue import DURABLE, try_lock
from .pool_config import settings
from .shared_fs import retry_read,walk_error


class Ledger:
    def __init__(self, queue):
        self.queue=queue;self.paths={};self.offset=0;self.stop=threading.Event()
        self.last_reconciled=0;self.errors=0;self.peak=0
        self.last_error=None
        self.initialized=False
        self.owner=try_lock(queue.root/'storage-owner.lock')
        self.thread=None
        if self.owner is not None and settings(queue.config).get('storage',{}).get('admission')!='filesystem':
            # Initial walk happens before workers, outside admission locks.
            try:self.reconcile();self.publish()
            except BaseException:
                self.owner.close();raise
        # Followers monitor ownership too: releasing the GPU allocation must
        # not leave the surviving CPU allocation with a permanently stale ledger.
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def update(self, path, target=None):
        target=self.paths if target is None else target
        path=Path(path)
        try:
            info=path.lstat()  # one metadata request; never follow a symlink
            if stat.S_ISREG(info.st_mode):
                target[str(path)]=(info.st_dev,info.st_ino,info.st_blocks*512)
            else:target.pop(str(path),None)
        except FileNotFoundError:
            target.pop(str(path),None)

    @retry_read
    def reconcile(self):
        replacement={}
        for key in DURABLE:
            for base,dirs,names in os.walk(self.queue.config['roots'][key],followlinks=False,onerror=walk_error):
                if self.stop.is_set():return False
                for name in names:
                    if self.stop.is_set():return False
                    self.update(Path(base,name),replacement)
        self.paths=replacement
        self.initialized=True
        self.last_reconciled=time.time()
        return True

    @retry_read
    def consume(self):
        path=self.queue.root/'storage-events.jsonl'
        if not path.exists():return
        with path.open('rb') as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b'\n'):break
                for value in json.loads(line):self.update(value)
                self.offset+=len(line)

    def publish(self):
        unique={(d,i):n for d,i,n in self.paths.values()}
        total=sum(unique.values());self.peak=max(total,self.peak)
        atomic(self.queue.root/'storage.json',dict(version=2,allocated_bytes=total,
            files=len(unique),peak_allocated_bytes=self.peak,measured_at=time.time(),
            reconciled_at=self.last_reconciled,measurement_errors=self.errors,
            last_error=self.last_error,
            accounting='diagnostic st_blocks estimate; NFS may overstate physical use; not a filesystem quota'))

    def run(self):
        interval=max(.1,settings(self.queue.config)['storage_sample_seconds'])
        try:
            while not self.stop.wait(interval):
                try:
                    if self.owner is None:
                        self.owner=try_lock(self.queue.root/'storage-owner.lock')
                        if self.owner is None:continue
                    if not self.initialized and not self.reconcile():break
                    self.consume()
                    if time.time()-self.last_reconciled >= settings(self.queue.config)['storage_reconcile_seconds']:
                        self.reconcile()
                    self.publish()
                except (OSError,ValueError) as error:
                    self.errors+=1;self.last_error=repr(error)
        finally:
            try:
                if self.owner and self.initialized:self.consume();self.publish()
            finally:
                if self.owner:self.owner.close();self.owner=None

    def close(self):
        self.stop.set()
        if self.thread:
            # A slow NFS metadata request must not hold a paid allocation open.
            # The daemon retains its ownership FD until it stops; a partial
            # replacement inventory is never published.
            self.thread.join(timeout=2)
        elif self.owner:self.owner.close()
