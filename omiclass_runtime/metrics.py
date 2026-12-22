"""Sampled owned-process RAM and owned scratch; never filesystem-wide deltas."""
import os
from pathlib import Path
import threading
import time

from .storage import measure


def track_paths(*paths):
    """Attribute managed shared products to the stage using them, without
    charging shared bytes exclusively to one concurrent consumer."""
    location=os.environ.get('OMICLASS_RESOURCE_PATHS_FILE')
    if not location:
        return
    from .io import atomic,lock,read
    path=Path(location)
    with lock(path.with_suffix('.lock')):
        existing=read(path).get('paths',[]) if path.is_file() else []
        atomic(path,dict(paths=sorted(set(existing)|{str(Path(p).absolute()) for p in paths})))


def process_tree(pid):
    found=set();todo=[pid]
    while todo:
        current=todo.pop()
        if current in found:continue
        found.add(current)
        try:
            # Children spawned by R/joblib management threads belong to those
            # threads, not necessarily /task/<main pid>/children.
            for task in Path(f'/proc/{current}/task').iterdir():
                try:todo.extend(int(p) for p in (task/'children').read_text().split())
                except OSError:pass
        except OSError:pass
    return found


class Meter:
    def __init__(self,scratch,interval=5):
        self.scratch=Path(scratch);self.interval=interval;self.stop=threading.Event()
        self.result=dict(samples=0,peak_owned_tree_rss_bytes=0,peak_owned_tree_pss_bytes=0,
                         peak_local_scratch_allocated_bytes=0,measurement_errors=0,
                         peak_scope='sampled owned Python/R/joblib descendants; short peaks may be missed')
        self.thread=threading.Thread(target=self._loop,daemon=True)
        self.last_disk=0

    def sample(self):
        rss=pss=0
        for pid in process_tree(os.getpid()):
            try:
                for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
                    if line.startswith('Rss:'):rss+=int(line.split()[1])*1024
                    if line.startswith('Pss:'):pss+=int(line.split()[1])*1024
            except OSError:self.result['measurement_errors']+=1
        # Local scratch reconciliation is independent of fast RAM sampling.
        disk = None
        if time.monotonic()-self.last_disk >= max(30,self.interval):
            disk=measure(self.scratch);self.last_disk=time.monotonic()
        self.result['samples']+=1
        for name,value in [('peak_owned_tree_rss_bytes',rss),('peak_owned_tree_pss_bytes',pss),
                           ('peak_local_scratch_allocated_bytes',disk['allocated_bytes'] if disk else 0)]:
            self.result[name]=max(self.result[name],value)

    def _loop(self):
        while not self.stop.wait(self.interval):
            try:self.sample()
            except Exception:self.result['measurement_errors']+=1

    def start(self):
        self.sample();self.thread.start();return self

    def finish(self):
        self.stop.set();self.thread.join();self.sample();return self.result
