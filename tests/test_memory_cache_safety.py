"""Cache object ownership, bounded admission and real child-process safety."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import subprocess
import sys
import socket
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from omiclass.utils.cache_sizing import CacheAdmissionError, footprint, pickle_size
from omiclass.utils.memory_cache import MemoryCache, memory_cache


def test_python_container_memory_is_charged_beyond_pickle_bytes(monkeypatch):
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '1')
    cache = MemoryCache()
    for index in range(5):
        cache.put(str(index), list(range(1_000_000 + index * 20_000, 1_020_000 + index * 20_000)))
    info = cache.info()
    assert info['entries'] == 1
    found, value = cache.get('4')
    assert found
    assert len(pickle.dumps(value, protocol=5)) * 2 < footprint(value, info['limit_bytes'])
    assert footprint(value, info['limit_bytes']) <= info['charged_bytes'] <= info['limit_bytes']


@pytest.mark.parametrize('series', [False, True])
@pytest.mark.parametrize('nested', [False, True])
def test_mutable_pandas_object_cells_bypass_admission(monkeypatch, series, nested):
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '1')
    cache = MemoryCache()
    value = pd.Series([[1, 2]]) if series else pd.DataFrame({'objects': [[1, 2]]})
    cache.put('mutable', {'state': value} if nested else value)
    assert not cache.get('mutable')[0]
    assert cache.info()['entries'] == 0


def test_scalar_object_frame_is_isolated_and_admitted(monkeypatch):
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '1')
    cache = MemoryCache()
    value = pd.DataFrame({'names': ['a', 'b']})
    cache.put('scalar', value)
    value.iloc[0, 0] = 'changed'
    first = cache.get('scalar')[1]
    assert first.iloc[0, 0] == 'a'
    first.iloc[0, 0] = 'also changed'
    assert cache.get('scalar')[1].iloc[0, 0] == 'a'


def test_nested_large_array_and_large_key_skip_serialization(monkeypatch):
    from omiclass.utils import cache_sizing
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '1')
    monkeypatch.setattr(cache_sizing, 'pickle_size', lambda *a: pytest.fail('Oversized entry serialized'))
    cache = MemoryCache()
    cache.put('large', {'array': np.ones(200_000)})
    cache.put('k' * 2_000_000, 1)
    assert cache.info()['entries'] == 0


def test_counting_pickle_matches_protocol5_and_aborts_at_limit():
    value = {'array': np.arange(12_000), 'metadata': ['a', 2, 3.]}
    size = len(pickle.dumps(value, protocol=5))
    assert pickle_size(value, size) == size
    with pytest.raises(CacheAdmissionError):
        pickle_size(value, size - 1)


def test_frame_sizing_does_not_populate_wide_column_cache():
    frame = pd.DataFrame(np.ones((3, 2000)), columns=[f'g{i}' for i in range(2000)])
    assert not frame._item_cache
    footprint(frame, 1024 ** 2)
    assert not frame._item_cache


def test_concurrent_callers_have_one_admission_in_flight(monkeypatch):
    from omiclass.utils import cache_sizing
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '1')
    original = cache_sizing.entry_charge
    active, maximum = 0, 0
    guard = threading.Lock()

    def delayed(*a, **kw):
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        try:
            time.sleep(.02)
            return original(*a, **kw)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(cache_sizing, 'entry_charge', delayed)
    cache = MemoryCache()
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda i: cache.put(str(i), np.arange(12)), range(8)))
    assert maximum == 1
    assert cache.info()['entries'] == 8


def test_unverified_file_generation_is_never_cached(tmp_path, monkeypatch):
    from omiclass.utils import io
    from omiclass.utils import memory_cache as cache_module
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '1')
    monkeypatch.setattr(cache_module, 'file_generation', lambda path: None)
    path = tmp_path / 'matrix.csv'
    pd.DataFrame({'sample': [1., 2.]}, index=['g1', 'g2']).to_csv(path)
    calls = []
    original = io._read_matrix
    def read(*a, **kw):
        calls.append(1)
        return original(*a, **kw)
    monkeypatch.setattr(io, '_read_matrix', read)
    memory_cache.clear()
    io.load_matrix(path)
    io.load_matrix(path)
    assert len(calls) == 2
    memory_cache.clear()


@pytest.mark.parametrize('method', mp.get_all_start_methods())
def test_real_processes_have_independent_bounded_caches_and_unlocked_children(tmp_path, method):
    if method == 'forkserver':
        # Python's broker needs a local Unix socket. Sandboxed CPU validation
        # can prohibit bind even though fork/spawn and production loky work.
        with tempfile.TemporaryDirectory(prefix='omc-') as directory:
            with socket.socket(socket.AF_UNIX) as probe:
                try:
                    probe.bind(str(Path(directory) / 's'))
                except PermissionError:
                    pytest.skip('forkserver requires local Unix-socket bind permission')
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / (method + '.json')
    env = dict(os.environ, OMICLASS_MEMORY_CACHE_MB='2', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    result = subprocess.run([sys.executable, '-I', '-B', str(root / 'tests/cache_process_probe.py'),
        '--source', str(root), '--method', method, '--output', str(output)],
        env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert len(report['workers']) == 3
    for worker in report['workers']:
        assert worker['inherited_entries'] == worker['inherited_counter'] == 0
        assert 0 < worker['cache']['charged_bytes'] <= worker['cache']['limit_bytes']
    assert report['aggregate_charged_bytes'] <= report['aggregate_budget_bytes']
