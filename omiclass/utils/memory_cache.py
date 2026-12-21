"""Process-local, bounded read-through storage with isolated return values.

The budget is shared by execution results and parsed input files. Entries use
conservative Python/array and serialized-size accounting, including keys; it is
a cache budget, not a promise about total process RSS. Nothing writes to disk.
"""
from collections import OrderedDict
from copy import deepcopy
import os
import threading


class MemoryCache:
    def __init__(self):
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = threading.RLock()
        self._pid = os.getpid()

    @property
    def limit(self):
        return max(0, int(os.environ.get('OMICLASS_MEMORY_CACHE_MB', '128'))) * 1024 ** 2

    def _trim(self):
        # A fork must not inherit a parent's mutable cache or account it as new work.
        if self._pid != os.getpid():
            self._items.clear()
            self._bytes = 0
            self._pid = os.getpid()
        while self._items and self._bytes > self.limit:
            _, (_, _, size) = self._items.popitem(last=False)
            self._bytes -= size

    def get(self, key, generation=None):
        with self._lock:
            self._trim()
            entry = self._items.get(key)
            if entry is None:
                return False, None
            value, saved_generation, size = entry
            if saved_generation != generation:
                del self._items[key]
                self._bytes -= size
                return False, None
            self._items.move_to_end(key)
            return True, deepcopy(value)

    def put(self, key, value, generation=None):
        with self._lock:
            self._trim()
            limit = self.limit
            if not limit:
                return
            # Only one admission/copy is in flight per process, so its temporary
            # bookkeeping cannot multiply with caller thread count. Calculations
            # remain outside this lock. Admission never makes valid work fail.
            try:
                from omiclass.utils.cache_sizing import entry_charge, retained_charge
                size = entry_charge(key, value, generation, limit)
                owned = deepcopy(value)
                size = retained_charge(key, owned, generation, limit, size)
            except Exception:
                return
            previous = self._items.pop(key, None)
            if previous:
                self._bytes -= previous[2]
            self._items[key] = (owned, generation, size)
            self._bytes += size
            self._trim()

    def clear(self):
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def info(self):
        with self._lock:
            self._trim()
            return dict(entries=len(self._items), charged_bytes=self._bytes, limit_bytes=self.limit)

    def after_fork(self):
        self._lock = threading.RLock()
        self._items = OrderedDict()
        self._bytes = 0
        self._pid = os.getpid()


memory_cache = MemoryCache()
if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=memory_cache.after_fork)


def file_generation(path):
    """Detect replacement, truncation and same-size writes, including mtime resets."""
    try:
        s = os.stat(path)
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    except FileNotFoundError:
        return None
