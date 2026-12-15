"""Execution equivalence, bounded parallelism, cache isolation and restart checks."""
import errno
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from omiclass.config.schema import Config
from omiclass.train.execution import Store, jobs, serial_region, worker_region
from omiclass.train.preprocessing import TrainingPreprocessor
from omiclass.train.scoped import PartitionClassifier
from omiclass.train.cv_engine import nested_oof_cv


def values():
    rng = np.random.RandomState(11)
    X = pd.DataFrame(rng.normal(size=(72, 9)), index=[f's{i}' for i in range(72)],
                     columns=[f'g{i}' for i in range(9)])
    X['constant'] = 1.
    return X, pd.Series([0, 1, 2] * 24, index=X.index)


def config(tmp_path):
    return Config(project=dict(meta_path=tmp_path / 'meta.csv', cluster_column='label', out_dir=tmp_path),
                  runtime=dict(log_transform=False, feature_selection=dict(enabled=False)))


def test_preprocessing_cache_is_training_local_and_preserves_clone_inputs(tmp_path, monkeypatch):
    X, y = values()
    monkeypatch.setenv('OMICLASS_CACHE_ROOT', str(tmp_path / 'cache'))
    raw = X.T.copy()
    prep = TrainingPreprocessor(config(tmp_path), raw_expression=raw)
    assert clone(prep).raw_expression is raw
    calls = []
    original = TrainingPreprocessor._fit_uncached
    def audited(self, X, y):
        calls.append(X.index.tolist())
        return original(self, X, y)
    monkeypatch.setattr(TrainingPreprocessor, '_fit_uncached', audited)
    first = clone(prep).fit(X.iloc[:60], y.iloc[:60])
    raw.loc[:, X.index[60:]] = -999  # Forbidden held-out values do not enter the key.
    second = clone(prep).fit(X.iloc[:60], y.iloc[:60])
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first.transform(X), second.transform(X))
    assert 'constant' not in first.selected_features_
    clone(prep).fit(X.iloc[:54], y.iloc[:54])
    clone(prep).fit(X.iloc[:60], y.iloc[:60].replace({0: 1, 1: 0}))
    assert len(calls) == 3


def test_embedding_transform_cache_preserves_training_scope_and_shares_selection(tmp_path, monkeypatch):
    from omiclass.features.bulkformer_reduction import EmbeddingRepresentation, SupervisedEmbeddingSelector
    X, y = values()
    original = SupervisedEmbeddingSelector._fit_uncached
    calls = []
    def audited(self, X, y):
        calls.append(X.index.tolist())
        return original(self, X, y)
    monkeypatch.setattr(SupervisedEmbeddingSelector, '_fit_uncached', audited)
    settings = dict(supervised_dimensions=5, pca_components=3, random_state=11)
    baseline = EmbeddingRepresentation('supervised_pca', **settings).fit(X.iloc[:60], y.iloc[:60])
    calls.clear()
    monkeypatch.setenv('OMICLASS_CACHE_ROOT', str(tmp_path / 'cache'))
    direct = EmbeddingRepresentation('supervised', **settings).fit(X.iloc[:60], y.iloc[:60])
    pca = EmbeddingRepresentation('supervised_pca', **settings).fit(X.iloc[:60], y.iloc[:60])
    assert calls == [X.index[:60].tolist()]
    assert direct.selector_.selected_features_ == baseline.selector_.selected_features_
    pd.testing.assert_frame_equal(pca.transform(X), baseline.transform(X))
    monkeypatch.setattr(EmbeddingRepresentation, '_fit_uncached', lambda *a: pytest.fail('refit'))
    restored = EmbeddingRepresentation('supervised_pca', **settings).fit(X.iloc[:60], y.iloc[:60])
    pd.testing.assert_frame_equal(restored.transform(X.iloc[60:]), baseline.transform(X.iloc[60:]))
    monkeypatch.setattr(SupervisedEmbeddingSelector, '_fit_uncached', original)


def test_cache_rejects_tampering_and_never_publishes_failures(tmp_path, monkeypatch):
    monkeypatch.setenv('OMICLASS_CACHE_ROOT', str(tmp_path))
    store = Store('test')
    with pytest.raises(RuntimeError):
        store.obtain('failure', lambda: (_ for _ in ()).throw(RuntimeError('fit failed')))
    assert not (tmp_path / 'test/failure/complete.json').exists()
    assert store.obtain('success', lambda: [1, 2]) == [1, 2]
    (tmp_path / 'test/success/value.joblib').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        store.obtain('success', lambda: [3])


def test_cached_fitted_model_obeys_smaller_worker_allocation(tmp_path, monkeypatch):
    monkeypatch.setenv('OMICLASS_CACHE_ROOT', str(tmp_path))
    X, y = values()
    model = PartitionClassifier(RandomForestClassifier(n_estimators=2, random_state=11, n_jobs=2)).fit(X, y)
    store = Store('models')
    store.obtain('fit', lambda: dict(model=model))
    with worker_region(1):
        restored = store.obtain('fit', lambda: pytest.fail('refit'))['model']
    assert restored.estimator.n_jobs == restored.estimator_.n_jobs == 1
    np.testing.assert_allclose(restored.predict_proba(X), model.predict_proba(X), rtol=0, atol=1e-14)


@pytest.mark.parametrize('parallel_jobs', [3, 12])
def test_parallel_cv_and_completed_fold_restart_match_serial(tmp_path, monkeypatch, parallel_jobs):
    X, y = values()
    cfg = config(tmp_path)
    def builder():
        return PartitionClassifier(RandomForestClassifier(n_estimators=5, random_state=11),
                                   TrainingPreprocessor(cfg))
    common = dict(model_builder=builder, X=X, y=y, outer_splits=3, seed=11,
        tune_space={'estimator__max_depth': [2, 4]}, tune_iter=2, tune_scoring='f1_macro',
        tune_inner_cv=2, feature_cfg=None, eval_calibrated_in_cv=True,
        calib_method='sigmoid', calib_cv=3)
    serial = nested_oof_cv(**common, n_jobs=1)
    monkeypatch.setenv('OMICLASS_CACHE_ROOT', str(tmp_path / 'cache'))
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT', str(tmp_path / 'checkpoints'))
    monkeypatch.setenv('OMICLASS_PROGRESS_FILE', str(tmp_path / 'progress.jsonl'))
    # Loky's reusable processes retain environment variables from the previous
    # parametrized test. Production task workers each have their own process;
    # recreate this test's pool after selecting its isolated checkpoint root.
    from joblib.externals.loky import get_reusable_executor
    get_reusable_executor().shutdown(wait=True)
    parallel = nested_oof_cv(**common, n_jobs=parallel_jobs)
    np.testing.assert_array_equal(serial.oof_pred, parallel.oof_pred)
    np.testing.assert_allclose(serial.oof_proba, parallel.oof_proba, rtol=0, atol=1e-14)
    assert serial.fold_recipes == parallel.fold_recipes
    assert serial.per_fold_metrics == parallel.per_fold_metrics
    # A complete fold is resumable even if fitting becomes unavailable.
    monkeypatch.setattr(PartitionClassifier, 'fit', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('refit')))
    resumed = nested_oof_cv(**common, n_jobs=1)
    np.testing.assert_array_equal(parallel.oof_proba, resumed.oof_proba)
    events = [json.loads(line) for line in (tmp_path / 'progress.jsonl').read_text().splitlines()]
    assert any(e['event'] == 'bayesian_iteration' and 'outer_fold' in e for e in events)
    assert sum(e['event'] == 'cache_hit' and e.get('cache') == 'outer-folds' for e in events) == 3


@pytest.mark.parametrize('error_code', [errno.EBUSY, errno.ENOTEMPTY])
def test_cleanup_failure_does_not_discard_result_or_hide_original_exception(tmp_path, monkeypatch, error_code):
    from omiclass.utils import scratch
    monkeypatch.setattr(scratch.shutil, 'rmtree', lambda *a, **k: (_ for _ in ()).throw(OSError(error_code, 'busy')))
    monkeypatch.setattr(scratch.time, 'sleep', lambda *a: None)
    with scratch.fitting_directory(fallback=tmp_path) as path:
        assert path.is_dir()
    with pytest.raises(ValueError, match='original fit failure'):
        with scratch.fitting_directory(fallback=tmp_path):
            raise ValueError('original fit failure')


def test_dynamic_jobs_respects_allocation_and_nested_region(tmp_path, monkeypatch):
    path = tmp_path / 'allocation.json'
    monkeypatch.setenv('OMICLASS_ALLOCATION_FILE', str(path))
    path.write_text('{"jobs":2}')
    assert jobs(8) == 2
    path.write_text('{"jobs":4}')
    assert jobs(8) == 4
    with serial_region():
        assert jobs(8) == 1
    with worker_region(2):
        assert jobs(8) == 2
    path.write_text('partial update')
    assert jobs(8) == 1


def test_search_divides_allocation_between_folds_and_estimator(monkeypatch):
    from omiclass.train.execution import fit_grid
    from sklearn.model_selection import GridSearchCV
    # This unit test simulates a 12-CPU allocation; the validation runner may
    # itself be restricted to fewer CPUs. GridSearchCV.fit is mocked below.
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(12)))
    monkeypatch.delenv('SLURM_CPUS_PER_TASK', raising=False)
    X, y = values()
    observed = {}
    def audited(self, X, y, **kwargs):
        observed.update(folds=self.n_jobs, estimator_jobs=self.estimator.n_jobs)
        return self
    monkeypatch.setattr(GridSearchCV, 'fit', audited)
    with worker_region(12):
        fit_grid(GridSearchCV(RandomForestClassifier(n_jobs=12), {}, cv=5, n_jobs=12), X, y)
    assert observed == dict(folds=5, estimator_jobs=2)
    assert observed['folds'] * observed['estimator_jobs'] <= 12


def test_scheduler_overlaps_extraction_and_training_and_expands_tail(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'full_runs'))
    from _shared import execution_scheduler as scheduler
    def atomic(path, value):
        path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    monkeypatch.setattr(scheduler, 'atomic', atomic)
    extracted_next = threading.Event()
    first_training = threading.Event()
    jobs_to_run = [dict(id=str(i), kwargs=dict(runtime=dict(n_jobs=4))) for i in range(3)]
    starts, allocation_samples = [], []
    def extract(job, group):
        if job['id'] == '1':
            assert first_training.wait(3)
            extracted_next.set()
    def launch(job):
        starts.append(job['id'])
        if job['id'] == '0':
            first_training.set()
            assert extracted_next.wait(3)
        time.sleep(.1 if job['id'] != '2' else .5)
        allocation_samples.append(json.loads(Path(job['_allocation_file']).read_text())['jobs'])
        return True
    results = scheduler.schedule(jobs_to_run, root=tmp_path, task_jobs=2, within_task_jobs=4,
        cpu_budget=4, launch=launch, extraction_group=lambda j:j['id'], extract=extract)
    assert all(success for _, success, _ in results) and set(starts) == {'0', '1', '2'}
    events = json.loads((tmp_path / 'resources.json').read_text())['events']
    assert any(e['event'] == 'expanded' for e in events)
    assert max(allocation_samples) <= 4


def test_optional_empty_component_remains_checked_against_provenance(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'full_runs'))
    from _shared.verification import verify_selection_components
    directory = tmp_path / 'train_artifacts';directory.mkdir()
    (directory / 'selected_genes_final.txt').write_text('g1')
    (directory / 'selected_genes_one_vs_rest.txt').write_text('g1')
    (directory / 'selected_genes_pairwise_close_class.txt').write_text('')
    (directory / 'selected_gene_sources.csv').write_text('gene,source\ng1,one_vs_rest\n')
    verify_selection_components(tmp_path)
    (directory / 'selected_genes_pairwise_close_class.txt').write_text('g1')
    with pytest.raises(ValueError, match='provenance'):
        verify_selection_components(tmp_path)


@pytest.mark.native_r
def test_parallel_de_transports_fit_inputs_but_saved_models_do_not(tmp_path):
    if not os.environ.get('R_HOME'):
        pytest.skip('Set R_HOME to the supplied R/limma installation')
    pytest.importorskip('rpy2')
    import joblib
    rng = np.random.RandomState(11)
    y = pd.Series([0, 1] * 24, index=[f's{i}' for i in range(48)])
    raw = pd.DataFrame(rng.poisson(40, size=(32, 48)), index=[f'g{i}' for i in range(32)], columns=y.index)
    raw.loc[raw.index[:6], y.eq(1)] *= 4
    X = np.log1p(raw).T
    cfg = config(tmp_path)
    cfg.project.classes_names = ['A', 'B']
    cfg.de.geneset_selection = True
    cfg.de_gene_selection.min_genes = 4
    cfg.de_gene_selection.max_genes = 12
    cfg.de_gene_selection.max_genes_per_class = 6
    cfg.de_gene_selection.min_genes_per_class = 1
    cfg.de_gene_selection.one_vs_rest_fraction = 1.
    cfg.de_gene_selection.close_pair_fraction = 0.
    def builder():
        return PartitionClassifier(RandomForestClassifier(n_estimators=3, random_state=11),
            TrainingPreprocessor(cfg, raw_expression=raw, metadata=pd.DataFrame(index=y.index),
                                 de=True, work_dir=tmp_path / 'fits'))
    common = dict(model_builder=builder, X=X, y=y, outer_splits=2, seed=11,
        tune_space={'estimator__max_depth': [2, 3]}, tune_iter=1, tune_scoring='f1_macro',
        tune_inner_cv=2, feature_cfg=None, eval_calibrated_in_cv=False, calib_method='sigmoid', calib_cv=2)
    one = nested_oof_cv(**common, n_jobs=1)
    many = nested_oof_cv(**common, n_jobs=2)
    np.testing.assert_array_equal(one.oof_proba, many.oof_proba)
    assert one.fold_recipes == many.fold_recipes
    assert one.per_fold_metrics == many.per_fold_metrics
    fitted = builder().fit(X, y)
    joblib.dump(fitted, tmp_path / 'model.joblib')
    saved = joblib.load(tmp_path / 'model.joblib')
    assert saved.preprocessor.raw_expression is None
    assert saved.preprocessor_.raw_expression is None
    assert saved.preprocessor_.metadata is None
    np.testing.assert_array_equal(fitted.predict_proba(X), saved.predict_proba(X))
