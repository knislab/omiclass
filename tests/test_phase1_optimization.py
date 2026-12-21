"""Scientific boundaries and integrity of Phase 1 execution optimizations."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from skopt import BayesSearchCV
from skopt.space import Integer

from omiclass.config.schema import Config
from omiclass.train.data_identity import snapshot, trusted, identity
from omiclass.train.execution import Store, key_for, fit_preliminary_search, fit_search, scope
from omiclass.train.measurements import statistics
from omiclass.train.preprocessing import TrainingPreprocessor
from omiclass.train.scoped import PartitionClassifier
from omiclass.utils.memory_cache import memory_cache


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for variable in ('OMICLASS_CACHE_ROOT', 'OMICLASS_CHECKPOINT_ROOT', 'OMICLASS_PROGRESS_FILE',
                     'OMICLASS_VERIFIED_CACHE_ALIASES'):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '16')
    memory_cache.clear()
    statistics(reset=True)
    yield
    memory_cache.clear()


def data():
    X = pd.DataFrame(np.random.RandomState(11).normal(size=(36, 8)),
                     index=[f's{i}' for i in range(36)], columns=list('abcdefgh'))
    return X, pd.Series([0, 1] * 18, index=X.index)


def search(tmp_path, starting=2, **kwargs):
    cfg = Config(project=dict(meta_path=tmp_path / 'metadata.csv', cluster_column='label'),
                 runtime=dict(log_transform=False))
    estimator = PartitionClassifier(RandomForestClassifier(n_estimators=3, max_depth=starting,
        random_state=11, n_jobs=1), TrainingPreprocessor(cfg), seed=11)
    settings = dict(estimator=estimator, search_spaces={'estimator__max_depth': Integer(1, 4)},
        n_iter=3, scoring='f1_macro', cv=StratifiedKFold(2, shuffle=True, random_state=11),
        random_state=11, n_jobs=1, refit=False, error_score='raise')
    settings.update(kwargs)
    return BayesSearchCV(**settings)


def test_canonical_preliminary_preserves_proposals_scores_and_fixed_boundaries(tmp_path):
    X, y = data()
    first = fit_preliminary_search(search(tmp_path, 1), X, y)
    second = fit_preliminary_search(search(tmp_path, 4), X, y)
    assert statistics()['counts']['search_started'] == 1
    assert first.best_params_ == second.best_params_
    for name in ('params', 'mean_test_score', 'split0_test_score', 'split1_test_score'):
        np.testing.assert_equal(first.cv_results_[name], second.cv_results_[name])
    # Non-searched settings, labels, seeds, order and the original space all matter.
    changed = search(tmp_path, 4)
    changed.estimator.estimator.class_weight = 'balanced'
    fit_preliminary_search(changed, X, y)
    fit_preliminary_search(search(tmp_path), X, 1 - y)
    fit_preliminary_search(search(tmp_path, random_state=80), X, y)
    fit_preliminary_search(search(tmp_path), X.iloc[::-1], y.iloc[::-1])
    fit_preliminary_search(search(tmp_path, search_spaces={'estimator__max_depth': Integer(1, 5)}), X, y)
    assert statistics()['counts']['search_started'] == 6
    # Main searches are deliberately not canonicalized.
    fit_search(search(tmp_path, 1), X, y)
    fit_search(search(tmp_path, 4), X, y)
    assert statistics()['counts']['search_started'] == 8


def test_unseeded_and_unknown_searches_are_not_canonical(tmp_path):
    from sklearn.tree import DecisionTreeClassifier
    from omiclass.train.search_identity import preliminary_identity
    candidate = search(tmp_path)
    candidate.estimator.estimator.random_state = None
    assert preliminary_identity(candidate) is None
    candidate.estimator.estimator = DecisionTreeClassifier(random_state=11)
    assert preliminary_identity(candidate) is None
    candidate = search(tmp_path, refit=True)
    assert preliminary_identity(candidate) is None
    from sklearn.preprocessing import FunctionTransformer
    candidate = search(tmp_path)
    candidate.estimator.preprocessor = FunctionTransformer()
    assert preliminary_identity(candidate) is None


def test_memory_only_cache_is_bounded_isolated_and_detects_mutable_input(monkeypatch):
    X, _ = data()
    calls = []
    store = Store('ordinary-api')
    def calculate():
        calls.append(1)
        return {'values': np.array([1., 2.])}
    result = store.compute(X, calculate)
    result['values'][0] = -1
    assert store.compute(X, calculate)['values'][0] == 1
    X.iloc[0, 0] += 1
    store.compute(X, calculate)
    assert len(calls) == 2
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '1')
    for i in range(20):
        store.obtain(str(i), lambda: np.ones(30_000))
    assert memory_cache.info()['charged_bytes'] <= 1024 ** 2
    monkeypatch.setenv('OMICLASS_MEMORY_CACHE_MB', '0')
    assert memory_cache.info()['entries'] == 0
    store.compute(X, calculate)
    store.compute(X, calculate)
    assert len(calls) == 4


def test_owned_snapshot_fast_keys_axis_mutation_and_serialization(tmp_path):
    X, _ = data()
    owned = snapshot(X)
    assert trusted(owned)
    X.iloc[0, 0] += 1
    assert owned.iloc[0, 0] != X.iloc[0, 0]
    with pytest.raises(ValueError):
        owned.values.flags.writeable = True
    left = owned.take([2, 3, 4, 5]).take([1, 2])
    right = owned.take([3, 4])
    assert key_for(left) == key_for(right)
    assert key_for(identity(owned, columns=['c', 'a'])) != key_for(identity(owned, columns=['a', 'c']))
    previous = key_for(owned)
    owned.index = [f'new{i}' for i in range(len(owned))]
    assert key_for(owned) != previous
    # Assignment replacing a column invalidates the immutable fast path.
    owned['a'] = 99.
    assert not trusted(owned)
    previous = key_for(owned)
    owned.iloc[0, 0] = 100.
    assert key_for(owned) != previous
    path = tmp_path / 'snapshot.joblib'
    joblib.dump(snapshot(X), path)
    assert not trusted(joblib.load(path))
    assert not trusted(snapshot(pd.DataFrame({'objects': [['mutable']]})))


def test_snapshot_identities_contain_only_permitted_training_values():
    X, _ = data()
    before = snapshot(X)
    changed = X.copy()
    changed.iloc[-1] = -999
    after = snapshot(changed)
    assert key_for(before.take([0, 1, 2])) == key_for(after.take([0, 1, 2]))
    raw_before, raw_after = snapshot(X.T, axis=1), snapshot(changed.T, axis=1)
    assert key_for(identity(raw_before, columns=X.index[:3])) == key_for(identity(raw_after, columns=X.index[:3]))
    changed.iloc[1, 1] += 1
    assert key_for(before.take([0, 1, 2])) != key_for(snapshot(changed).take([0, 1, 2]))


def test_persistent_hot_hits_skip_checksum_and_loading_but_detect_writes(tmp_path, monkeypatch):
    from omiclass.train import execution as ex
    monkeypatch.setenv('OMICLASS_CACHE_ROOT', str(tmp_path))
    store = Store('hot')
    store.obtain('a', lambda: [1, 2])
    memory_cache.clear()
    assert store.obtain('a', lambda: pytest.fail('recompute')) == [1, 2]
    previous = statistics()
    for _ in range(3):
        assert store.obtain('a', lambda: pytest.fail('recompute')) == [1, 2]
    now = statistics()
    assert now['counts']['payload_load'] == previous['counts']['payload_load'] == 1
    assert now['counts']['file_checksum'] == previous['counts']['file_checksum']
    payload = tmp_path / 'hot/a/value.joblib'
    before = payload.stat()
    value = bytearray(payload.read_bytes())
    value[-1] ^= 1
    payload.write_bytes(value)
    os.utime(payload, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match='checksum'):
        store.obtain('a', lambda: pytest.fail('recompute'))


def test_file_loading_reuse_isolation_and_same_size_mutation(tmp_path, monkeypatch):
    from omiclass.utils import io
    X, _ = data()
    path = tmp_path / 'data.csv'
    X.to_csv(path)
    first = io.load_matrix(path)
    monkeypatch.setattr(io, '_read_matrix', lambda *a: pytest.fail('read unchanged input twice'))
    first.iloc[0, 0] = 123
    assert io.load_matrix(path).iloc[0, 0] != 123
    before = path.stat()
    original = path.read_text()
    path.write_text(original.replace('s0,', 'x0,', 1))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(pytest.fail.Exception, match='read unchanged'):
        io.load_matrix(path)


def test_scope_reports_failure_separately_from_completion(tmp_path, monkeypatch):
    path = tmp_path / 'events.jsonl'
    monkeypatch.setenv('OMICLASS_PROGRESS_FILE', str(path))
    with pytest.raises(KeyboardInterrupt):
        with scope(stage='test'):
            raise KeyboardInterrupt
    assert json.loads(path.read_text().splitlines()[-1])['succeeded'] is False


def test_runtime_summary_distinguishes_namespace_tier_and_fit_completion(tmp_path):
    from omiclass_runtime.telemetry import JobLog, SUMMARY_BYTES
    log = JobLog(tmp_path, tmp_path / 'summary.lock')
    with scope(stage='outer_cv'):
        for _ in range(3):
            log.emit('cache_hit', cache='preprocessing', tier='memory')
        log.emit('cache_hit', cache='searches', tier='disk')
        log.emit('estimator_fit_started', kind='partition')
        log.emit('estimator_fit_completed', kind='partition', seconds=.25)
        log.emit('estimator_fit_failed', kind='ranking', seconds=.1)
        log.emit('execution_measurement', operation='payload_load', seconds=.02)
    log.flush()
    path = tmp_path / 'progress_summary.json'
    summary = json.loads(path.read_text())
    counts = summary['execution']
    assert counts['cache_hit:preprocessing:memory:count'] == 3
    assert counts['cache_hit:searches:disk:count'] == 1
    assert counts['estimator_fit_completed:partition:count'] == 1
    assert counts['estimator_fit_completed:partition:seconds'] == .25
    assert counts['estimator_fit_failed:ranking:count'] == 1
    assert summary['counts']['cache_hit:outer_cv'] == 4
    assert path.stat().st_size <= SUMMARY_BYTES


def test_metadata_reuses_parsing_without_sharing_encoded_results(tmp_path):
    from omiclass.utils.io import load_meta_matrix
    path = tmp_path / 'metadata.csv'
    pd.DataFrame({'label': ['B', 'A'], 'age': [10, 20]}, index=['s0', 's1']).to_csv(path)
    first, names = load_meta_matrix(path, cluster_col='label')
    first.loc['s0', 'age'] = -999
    second, other_names = load_meta_matrix(path, cluster_col='label')
    assert names == other_names == ['A', 'B']
    assert second.loc['s0', 'age'] == 10
    assert statistics()['counts']['input_matrix_read'] == 1


@pytest.mark.parametrize('conditional', [False, True])
def test_search_telemetry_counts_trials_not_batches(tmp_path, conditional):
    X, y = data()
    spaces = [({'estimator__max_depth': Integer(1, 3)}, 3),
              ({'estimator__max_depth': Integer(2, 4)}, 2)] if conditional else {'estimator__max_depth': Integer(1, 4)}
    fit_search(search(tmp_path, n_iter=5, n_points=2, search_spaces=spaces), X, y)
    assert statistics()['counts']['bayesian_trials_completed'] == 5
    assert statistics()['counts']['bayesian_fold_evaluations_completed'] == 10


def test_unhashable_inputs_do_not_break_previously_uncached_api_calls():
    calls = []
    store = Store('unhashable')
    # A local lambda is deliberately not a joblib content-addressable input.
    assert store.compute(lambda: 1, lambda: calls.append(1)) is None
    assert calls == [1]


def test_hashing_retains_container_types_and_custom_state():
    assert key_for({'argument': [1, 2]}) != key_for({'argument': (1, 2)})
    from collections import defaultdict
    assert key_for(defaultdict(int, x=1)) != key_for({'x': 1})
