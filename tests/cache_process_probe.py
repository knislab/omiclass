"""Synthetic multiprocessing/RAM-cache probe; no datasets, models or jobs."""
import argparse
import gc
import json
import multiprocessing as mp
from pathlib import Path
import sys
import threading
import tracemalloc


def worker(source, number, barrier, reports):
    sys.path.insert(0, source)
    import numpy as np
    from omiclass.utils.memory_cache import memory_cache
    from omiclass.train.measurements import statistics
    inherited = memory_cache.info()['entries']
    inherited_counter = statistics()['counts'].get('parent_marker', 0)
    tracemalloc.start()
    for index in range(30):
        memory_cache.put(('worker', number, index), np.full(10_000, number, dtype=float))
    found, values = memory_cache.get(('worker', number, 29))
    assert found and values[0] == number
    values[0] = -999
    del values
    assert memory_cache.get(('worker', number, 29))[1][0] == number
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    report = dict(worker=number, inherited_entries=inherited, inherited_counter=inherited_counter,
                  cache=memory_cache.info(), traced_retained_bytes=current, traced_peak_bytes=peak)
    reports.put(report)
    barrier.wait(timeout=60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--method', choices=mp.get_all_start_methods(), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.source)
    import numpy as np
    from omiclass.utils.memory_cache import memory_cache
    from omiclass.train import measurements
    memory_cache.put('parent', np.arange(10_000))
    measurements.record('parent_marker')
    context = mp.get_context(args.method)
    reports = context.Queue()
    count = 3
    barrier = context.Barrier(count + 1)
    locked, release = threading.Event(), threading.Event()

    def hold_parent_locks():
        with memory_cache._lock, measurements._lock:
            locked.set()
            release.wait(timeout=60)

    # A fork while another thread holds each parent lock must not deadlock the
    # child. Spawn/forkserver additionally verify fresh-import ownership.
    holder = threading.Thread(target=hold_parent_locks)
    holder.start()
    assert locked.wait(timeout=10)
    processes = [context.Process(target=worker, args=(args.source, number, barrier, reports))
                 for number in range(count)]
    try:
        for process in processes:
            process.start()
        release.set()
        holder.join(timeout=10)
        values = [reports.get(timeout=90) for _ in processes]
        parent = memory_cache.info()
        barrier.wait(timeout=60)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        assert memory_cache.get('parent')[0]
        result = dict(method=args.method, workers=values, parent=parent,
                      aggregate_charged_bytes=parent['charged_bytes'] + sum(v['cache']['charged_bytes'] for v in values),
                      aggregate_budget_bytes=parent['limit_bytes'] * (count + 1))
        args.output.write_text(json.dumps(result, indent=2))
    finally:
        release.set()
        holder.join(timeout=10)
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
        reports.close()
        reports.join_thread()


if __name__ == '__main__':
    main()
