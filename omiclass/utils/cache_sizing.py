"""Conservative, bounded admission checks for the process-local RAM cache.

Python/container memory can greatly exceed pickle size. Account that graph as
well as serialized size, without retaining a serialized copy. Opaque extension
allocations still make this an accounting budget, not an operating-system RSS
limit. Unsupported/deep/large graphs simply bypass caching.
"""
from datetime import date, timedelta
import pickle
import sys
import types

import numpy as np
import pandas as pd


class CacheAdmissionError(Exception):
    """The value is oversized or cannot be safely isolated by deepcopy."""


def _immutable_cell(value):
    if type(value) in {str, bytes, int, float, bool, complex, type(None), range}:
        return True
    if value is pd.NA or value is pd.NaT or isinstance(value, (date, timedelta)):
        return True
    if isinstance(value, np.generic):
        return not value.dtype.hasobject
    if type(value) in {tuple, frozenset}:
        return all(_immutable_cell(item) for item in value)
    return False


def footprint(value, limit):
    """Estimate retained Python/array memory, stopping at a bounded graph size."""
    seen, total = set(), 0

    def account(size):
        nonlocal total
        total += size
        if total > limit:
            raise CacheAdmissionError('cache entry exceeds RAM budget')

    def visit(item, depth=0):
        if id(item) in seen:
            return
        if depth > 100 or len(seen) >= 100_000:
            raise CacheAdmissionError('cache entry graph is too large or deep')
        seen.add(id(item))
        if isinstance(item, (type, types.FunctionType, types.BuiltinFunctionType, types.ModuleType)):
            return  # Shared code is not owned by the cached value.
        if isinstance(item, (pd.DataFrame, pd.Series, pd.Index)):
            # NDFrame.__sizeof__/memory_usage iterates .items() and can fill a
            # wide caller frame's column cache. Inspect its existing blocks
            # instead, without allocating thousands of temporary Series.
            account(object.__sizeof__(item) + 512)
            # pandas __deepcopy__ copies object pointers, not nested mutable
            # cells. Reject those entries instead of sharing caller state.
            if isinstance(item, pd.Index):
                if not all(_immutable_cell(name) for name in item.names):
                    raise CacheAdmissionError('mutable pandas index names')
                if isinstance(item, pd.RangeIndex):
                    return  # Do not materialize a RangeIndex's integer values.
                if isinstance(item, pd.MultiIndex):
                    raise CacheAdmissionError('unsupported composite index')
                arrays = [item._values]
                engine = item._cache.get('_engine')
                if engine is not None:
                    account(sys.getsizeof(engine))
            else:
                visit(item.index, depth + 1)
                if isinstance(item, pd.DataFrame):
                    visit(item.columns, depth + 1)
                elif not _immutable_cell(item.name):
                    raise CacheAdmissionError('mutable pandas Series name')
                blocks = item._mgr.blocks
                account(sys.getsizeof(item._mgr) + sys.getsizeof(blocks))
                account(sum(sys.getsizeof(block) for block in blocks))
                arrays = [block.values for block in blocks]
            for array in arrays:
                if not isinstance(array, np.ndarray):
                    raise CacheAdmissionError('unsupported pandas extension array')
                if array.dtype.hasobject and not all(_immutable_cell(cell) for cell in array.flat):
                    raise CacheAdmissionError('mutable pandas object cells or labels')
                visit(array, depth + 1)
            visit(getattr(item, 'attrs', None), depth + 1)
            return
        account(sys.getsizeof(item))
        if isinstance(item, np.ndarray):
            if not item.flags.owndata:
                account(item.nbytes)  # deepcopy owns a view's selected data.
            if item.dtype.hasobject:
                for child in item.flat:
                    visit(child, depth + 1)
        elif isinstance(item, dict):
            for key, child in item.items():
                visit(key, depth + 1)
                visit(child, depth + 1)
        elif isinstance(item, (tuple, list, set, frozenset)):
            for child in item:
                visit(child, depth + 1)
        else:
            attributes = getattr(item, '__dict__', None)
            if attributes is not None:
                visit(attributes, depth + 1)
            for cls in type(item).__mro__:
                slots = cls.__dict__.get('__slots__', ())
                for name in (slots,) if isinstance(slots, str) else slots:
                    if name not in {'__dict__', '__weakref__'}:
                        try:
                            child = getattr(item, name)
                        except AttributeError:
                            continue
                        visit(child, depth + 1)

    try:
        visit(value)
        return total
    finally:
        # Recursive closures can survive until cyclic GC. Release their large
        # ID set immediately, including on rejected entries.
        seen.clear()


class _ByteCounter:
    __slots__ = ('count', 'limit')

    def __init__(self, limit):
        self.count, self.limit = 0, limit

    def write(self, data):
        size = memoryview(data).nbytes
        self.count += size
        if self.count > self.limit:
            raise CacheAdmissionError('serialized cache entry exceeds budget')
        return size


def pickle_size(value, limit):
    """Count protocol-5 bytes without materializing an unbounded pickle blob."""
    stream = _ByteCounter(limit)
    pickle.Pickler(stream, protocol=5).dump(value)
    return stream.count


def entry_charge(key, value, generation, limit):
    overhead = footprint((key, generation), limit) + 1024
    available = limit - overhead
    resident = footprint(value, available)
    serialized = pickle_size(value, available // 2)
    return max(resident, 2 * serialized) + overhead


def retained_charge(key, value, generation, limit, floor):
    """Copies can overallocate containers; account the actual retained graph."""
    overhead = footprint((key, generation), limit) + 1024
    return max(floor, footprint(value, limit - overhead) + overhead)
