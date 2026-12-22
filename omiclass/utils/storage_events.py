"""Optional batched publication hints; correctness never depends on this log.

The allocation ledger periodically reconciles actual files. This append-only
hint stream avoids directory walks on admission. POSIX flock and atomic rename
match the runtime's existing shared-filesystem locking contract.
"""
import atexit
import fcntl
import json
import os
from pathlib import Path
import threading
import time

_pending = set()
_pid = os.getpid()
_last = 0
_lock = threading.RLock()


def notice(*paths):
    global _pid, _last
    location = os.environ.get('OMICLASS_STORAGE_EVENTS')
    roots = os.environ.get('OMICLASS_STORAGE_ROOTS')
    if not location or not roots:
        return
    with _lock:
        if _pid != os.getpid():
            _pending.clear(); _pid = os.getpid()
        allowed = [Path(p) for p in json.loads(roots)]
        for value in paths:
            path = Path(value).absolute()
            if any(root == path or root in path.parents for root in allowed):
                _pending.add(str(path))
        if len(_pending) >= 64 or time.monotonic()-_last >= 1:
            flush()


def flush():
    global _last
    with _lock:
        location = os.environ.get('OMICLASS_STORAGE_EVENTS')
        if not location or not _pending:
            return
        try:
            # Failed accounting is reconciled, never a failed scientific fit.
            path = Path(location); path.parent.mkdir(parents=True,exist_ok=True)
            data = (json.dumps(sorted(_pending),separators=(',',':'))+'\n').encode()
            with path.open('ab',buffering=0) as stream:
                fcntl.flock(stream,fcntl.LOCK_EX)
                stream.write(data)
            _pending.clear(); _last=time.monotonic()
        except OSError:
            pass


atexit.register(flush)


def _after_fork():
    global _pid,_lock,_pending,_last
    _pid=os.getpid();_lock=threading.RLock();_pending=set();_last=0


if hasattr(os,'register_at_fork'):os.register_at_fork(after_in_child=_after_fork)
