"""Low-cost process-local counters; durations are inclusive, not CPU time.

Workers maintain their own counters. Progress events provide cross-process
aggregation; callers must not interpret a parent's snapshot as a job total.
"""
from collections import Counter
from contextlib import contextmanager
import threading
import time
import os

_counts = Counter()
_seconds = Counter()
_lock = threading.Lock()


def record(name, elapsed=None, count=1):
    with _lock:
        if name not in _counts and len(_counts) >= 256:
            name = 'other'
        _counts[name] += count
        if elapsed is not None:
            _seconds[name] += elapsed


@contextmanager
def measured(name):
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        record(name, elapsed)
        from omiclass.train.execution import emit
        emit('execution_measurement', operation=name, seconds=elapsed)


@contextmanager
def estimator_fit(kind):
    """Count an actual framework estimator invocation, separately from wrappers."""
    from omiclass.train.execution import emit
    record('estimator_fit_started:' + kind)
    emit('estimator_fit_started', kind=kind)
    started = time.perf_counter()
    try:
        yield
    except BaseException:
        record('estimator_fit_failed:' + kind)
        emit('estimator_fit_failed', kind=kind, seconds=time.perf_counter() - started)
        raise
    else:
        elapsed = time.perf_counter() - started
        record('estimator_fit_completed:' + kind, elapsed)
        emit('estimator_fit_completed', kind=kind, seconds=elapsed)


def statistics(reset=False):
    with _lock:
        result = dict(counts=dict(_counts), seconds=dict(_seconds))
        if reset:
            _counts.clear()
            _seconds.clear()
        return result


def _after_fork():
    global _lock, _counts, _seconds
    _lock, _counts, _seconds = threading.Lock(), Counter(), Counter()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)
