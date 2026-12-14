"""Targeted regressions for the two CLL execution failures; synthetic data only."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def r_runtime():
    if not os.environ.get('R_HOME'):
        pytest.skip('Set R_HOME to run native R regression')
    return pytest.importorskip('rpy2.robjects')


@pytest.mark.native_r
def test_missing_thread_converter_is_reproduced_and_restored():
    ro = r_runtime()
    from omiclass.utils.r_context import r_context
    def original():
        return ro.r('1+1')[0]
    with ThreadPoolExecutor(2) as pool:
        with pytest.raises(NotImplementedError, match='Conversion rules'):
            pool.submit(original).result()
    initial = ro.conversion.get_conversion()
    def fixed(i):
        with r_context(ro):
            return float(ro.r(str(i) + '+1')[0])
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(fixed, range(20))) == list(range(1, 21))
        with pytest.raises(NotImplementedError, match='Conversion rules'):
            pool.submit(original).result()  # A scoped fix does not leak global defaults.
    assert ro.conversion.get_conversion() is initial


def data(tmp_path):
    from omiclass.config.schema import Config
    rng = np.random.RandomState(11)
    y = pd.Series([0, 1] * 24, index=[f's{i}' for i in range(48)])
    raw = pd.DataFrame(rng.poisson(40, (32, 48)), index=[f'g{i}' for i in range(32)], columns=y.index)
    raw.iloc[:6, 1::2] *= 4
    cfg = Config(project=dict(meta_path=tmp_path/'unused.csv', cluster_column='label', classes_names=['A', 'B']),
        runtime=dict(random_state=11, n_jobs=1, log_transform=False, feature_selection=dict(enabled=False)),
        de=dict(geneset_selection=True), de_gene_selection=dict(min_genes=4, max_genes=12,
            min_genes_per_class=1, max_genes_per_class=6, one_vs_rest_fraction=1., close_pair_fraction=0.))
    return raw, y, cfg


@pytest.mark.native_r
def test_native_de_nested_calibration_threads_equal_serial(tmp_path):
    r_runtime()
    from sklearn.ensemble import RandomForestClassifier
    from omiclass.train.execution import jobs
    from omiclass.train.preprocessing import TrainingPreprocessor
    from omiclass.train.scoped import PartitionClassifier
    from omiclass.train.cv_engine import nested_oof_cv
    raw, y, cfg = data(tmp_path)
    X = np.log1p(raw).T
    def builder():
        return PartitionClassifier(RandomForestClassifier(n_estimators=3, random_state=11,
            n_jobs=jobs(cfg.runtime.n_jobs)), TrainingPreprocessor(cfg, raw_expression=raw,
            metadata=pd.DataFrame(index=y.index), de=True, work_dir=tmp_path/'fits'))
    common = dict(model_builder=builder, X=X, y=y, outer_splits=2, seed=11,
        tune_space={'estimator__max_depth': [2, 3]}, tune_iter=1, tune_scoring='f1_macro',
        tune_inner_cv=2, feature_cfg=None, eval_calibrated_in_cv=True, calib_method='sigmoid', calib_cv=2)
    serial = nested_oof_cv(**common, n_jobs=1)
    cfg.runtime.n_jobs = 8
    threaded = nested_oof_cv(**common, n_jobs=8)
    np.testing.assert_array_equal(serial.oof_pred, threaded.oof_pred)
    np.testing.assert_allclose(serial.oof_proba, threaded.oof_proba, atol=1e-14, rtol=0)
    assert serial.fold_recipes == threaded.fold_recipes
    for before, after in zip(serial.per_fold_metrics, threaded.per_fold_metrics):
        assert before['selected_features'] == after['selected_features']
        assert before['preprocessing_fit_ids'] == after['preprocessing_fit_ids']
        assert before['f1_macro'] == after['f1_macro']


@pytest.mark.native_r
def test_native_batch_limma_is_also_safe_on_threads(tmp_path, monkeypatch):
    r_runtime()
    from omiclass.batch.limma_runner import LimmaRunner
    raw, y, cfg = data(tmp_path)
    X = np.log1p(raw)
    meta = pd.DataFrame({'batch': ['a','b','a','b'] * 12}, index=y.index)
    monkeypatch.setattr(LimmaRunner, '_run_qc_and_plotting', lambda *a, **k: dict(plots={}, silhouette_scores={}))
    monkeypatch.setattr(LimmaRunner, '_render_shared_pc_heatmaps', lambda *a, **k: ('',''))
    def calculate(name):
        out = tmp_path/name
        LimmaRunner().run_limma(X, meta, out, batch_col='batch')
        return pd.read_csv(out/'limma_results.csv', index_col=0)
    expected = calculate('serial')
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(calculate, ['thread-1', 'thread-2']))
    for observed in results:
        pd.testing.assert_frame_equal(expected, observed)


def test_gpu_request_rejects_cpu_jaxlib_without_fallback(monkeypatch):
    from omiclass.features.bulkrnabert_worker import require_requested_backend
    monkeypatch.setitem(sys.modules, 'jaxlib', SimpleNamespace(xla_extension=SimpleNamespace()))
    jax = SimpleNamespace(devices=lambda *a: pytest.fail('Do not fall back or initialize a CPU device'))
    with pytest.raises(RuntimeError, match='CPU-only'):
        require_requested_backend(jax, 'gpu')
    require_requested_backend(jax, 'cpu')  # Explicit CPU tests remain supported.


def test_gpu_request_requires_actual_gpu_device(monkeypatch):
    from omiclass.features.bulkrnabert_worker import require_requested_backend
    monkeypatch.setitem(sys.modules, 'jaxlib', SimpleNamespace(xla_extension=SimpleNamespace(GpuAllocatorConfig=object)))
    with pytest.raises(RuntimeError, match='CPU fallback is disabled'):
        require_requested_backend(SimpleNamespace(devices=lambda *a: [SimpleNamespace(platform='cpu')]), 'gpu')
    require_requested_backend(SimpleNamespace(devices=lambda *a: [SimpleNamespace(platform='gpu')]), 'gpu')


def test_bert_override_keeps_venv_path_and_scientific_arguments(tmp_path, monkeypatch):
    from omiclass.config.schema import Config
    from omiclass.foundation import extraction
    binary = tmp_path/'venv/bin/python';binary.parent.mkdir(parents=True);binary.symlink_to(sys.executable)
    monkeypatch.setenv('OMICLASS_BULKRNABERT_PYTHON', str(binary))
    cfg = Config(project=dict(meta_path=tmp_path/'unused.csv',cluster_column='label'),
        foundation=dict(enabled=True,model='bulkrnabert',seed_policy='runtime_v1'),runtime=dict(random_state=11))
    seen = []
    def run(command, **kwargs):
        seen.append(command)
        np.savez(Path(command[command.index('--output')+1]), embeddings=np.ones((2,256),np.float32), sample_ids=np.array(['a','b']), metadata='{}')
    monkeypatch.setattr(extraction.subprocess, 'run', run)
    extraction.extract_bert(pd.DataFrame([[1.,2.]],index=['g'],columns=['a','b']),cfg,tmp_path,False)
    assert seen[0][0] == str(binary)
    assert seen[0][seen[0].index('--seed')+1] == '11'
    assert seen[0][seen[0].index('--input-scale')+1] == 'log10_tpm'
