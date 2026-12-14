"""Synthetic tree-selector contracts. All forests are deliberately tiny."""
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from skopt.space import Categorical

from omiclass.config.schema import Config, TreeImportanceCfg
from omiclass.features.tree_importance import TreeImportanceSelector, fitted_tree_selectors
from omiclass.train.cv_engine import nested_oof_cv, inner_select_recipe, calibrate_within_training
from omiclass.train.preprocessing import TrainingPreprocessor
from omiclass.train.trainer import Trainer


def data():
    rng = np.random.RandomState(14)
    X = pd.DataFrame(rng.normal(size=(48, 8)), index=[f's{i}' for i in range(48)],
                     columns=['z', 'a', 'b', 'c', 'd', 'e', 'f', 'g'])
    y = pd.Series([0, 1] * 24, index=X.index)
    X.loc[y.eq(1), 'z'] += 3
    return X, y


def config(tmp_path, **updates):
    raw = dict(project=dict(meta_path=tmp_path/'meta.csv', cluster_column='label', out_dir=tmp_path),
        marker_selection=dict(method='tree_importance', tree_importance=dict(
            n_estimators=3, n_resamples=2, top_k=3, top_k_candidates=[2, 4, 100, 'all'])),
        batch_correction=dict(algorithm='none'),
        runtime=dict(cv_folds=2, n_jobs=1, random_state=41, log_transform=False,
            bayesian_iterations=1, tuning=dict(inner_cv=2), feature_selection=dict(enabled=True)))
    raw.update(updates)
    return Config(**raw)


@pytest.mark.parametrize('top_k,expected', [(2, 2), (1000, 8), ('all', 8)])
def test_fixed_count_determinism_names_values_and_roundtrip(tmp_path, top_k, expected):
    X, y = data()
    before = np.random.get_state()
    selector = TreeImportanceSelector(n_estimators=4, n_resamples=2, top_k=top_k).fit(X, y)
    other = clone(selector).fit(X, y)
    assert selector.actual_selected_count_ == expected
    assert selector.selection_artifact() == other.selection_artifact()
    pd.testing.assert_frame_equal(selector.transform(X), X.loc[:, selector.selected_features_])
    pd.testing.assert_frame_equal(selector.transform(X), selector.transform(X[X.columns[::-1]]))
    assert list(selector.get_feature_names_out()) == selector.selected_features_
    path = tmp_path/'selector.joblib'; joblib.dump(selector, path)
    loaded = joblib.load(path)
    pd.testing.assert_frame_equal(loaded.transform(X), selector.transform(X))
    for a, b in zip(before, np.random.get_state()):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match='lacks tree-selected features'):
        loaded.transform(X.drop(columns=selector.selected_features_[0]))


def test_tied_ranks_constant_features_and_small_class_fallback():
    X = pd.DataFrame(np.ones((5, 3)), columns=['z', 'a', 'b'])
    y = pd.Series([0, 0, 0, 0, 1])
    selector = TreeImportanceSelector(n_estimators=2, n_resamples=3,
        subsample_fraction=.01, top_k=2).fit(X, y)
    np.testing.assert_array_equal(selector.ranks_, np.full((3, 3), 2.))
    assert selector.selected_features_ == ['a', 'b']
    for ids in selector.resample_ids_:
        assert len(ids) == 2 and len(set(ids)) == 2 and set(y.loc[ids]) == {0, 1}
    assert len(set(selector.seeds_)) == 3
    with pytest.raises(ValueError, match='finite'):
        selector.fit(X.assign(z=np.nan), y)
    with pytest.raises(ValueError, match='unique'):
        selector.fit(X.rename(columns={'z': 'a'}), y)


@pytest.mark.parametrize('value', [0, -1, True, 'bad', 1.5])
def test_invalid_sizes(value):
    with pytest.raises(ValueError): TreeImportanceCfg(top_k=value)
    with pytest.raises(ValueError): TreeImportanceCfg(top_k_candidates=[value])


def test_dispatch_default_de_pairs_tree_and_no_other_selector(tmp_path, monkeypatch):
    from omiclass.features.pairs import OvRTSPSelector
    from omiclass.de.limma_voom_runner import LimmaVoomRunner
    from omiclass.pipeline.steps.de_step import DEStep
    cfg = config(tmp_path)
    de = cfg.model_copy(deep=True); de.marker_selection.method = 'de'
    assert 'marker_selection' not in de.model_dump()
    assert 'tree_importance' not in de.marker_selection.model_dump()
    pairs = cfg.model_copy(deep=True); pairs.marker_selection.method = 'pairs'
    pairs.runtime.feature_selection.enabled = False
    pair = Trainer(pairs, tmp_path/'pairs')._with_bulkformer_reduction(lambda: LogisticRegression())()
    assert isinstance(pair.named_steps['pairs'], OvRTSPSelector)
    monkeypatch.setattr(OvRTSPSelector, 'fit', lambda *a, **k: pytest.fail('pair selector invoked'))
    monkeypatch.setattr(LimmaVoomRunner, 'run_limma_voom', lambda *a, **k: pytest.fail('DE invoked'))
    ctx = SimpleNamespace(cfg=cfg)
    assert not DEStep().should_run(ctx)
    X, y = data()
    builder = Trainer(cfg, tmp_path/'tree')._with_bulkformer_reduction(lambda: LogisticRegression())
    model = builder().fit(X, y)
    assert len(fitted_tree_selectors(model)) == 1 and model.n_features_in_ == 8
    assert len(model.selected_features_) == 3
    assert not model.preprocessor_.de and model.predict(X).shape == (48,)
    with pytest.raises(ValueError, match='chained with DE'):
        Trainer(cfg, tmp_path/'invalid', TrainingPreprocessor(cfg, de=True))


def test_inner_outer_calibration_scopes_and_macro_f1(tmp_path, monkeypatch):
    X, y = data(); cfg = config(tmp_path)
    # A feature varying only outside development must never enter eligibility.
    X['holdout_only'] = 0.; X.loc[X.index[40:], 'holdout_only'] = np.arange(8)
    development, labels = X.iloc[:40], y.iloc[:40]
    trainer = Trainer(cfg, tmp_path/'artifacts')
    builder = trainer._with_bulkformer_reduction(lambda: LogisticRegression())
    fits, forest_rows = [], []
    original, forest_fit = TreeImportanceSelector.fit, RandomForestClassifier.fit
    def fit(self, values, target):
        fits.append((set(values.index), list(values.columns)))
        assert target.index.equals(values.index)
        return original(self, values, target)
    def forest(self, values, target, **kwargs):
        forest_rows.append(set(values.index))
        return forest_fit(self, values, target, **kwargs)
    monkeypatch.setattr(TreeImportanceSelector, 'fit', fit)
    monkeypatch.setattr(RandomForestClassifier, 'fit', forest)
    cv = nested_oof_cv(model_builder=builder, X=development, y=labels, outer_splits=2,
        seed=41, tune_space={'estimator__C': Categorical([.1, 1.])}, tune_iter=1,
        tune_scoring='accuracy', tune_inner_cv=2, n_jobs=1, feature_cfg=cfg.runtime.feature_selection,
        eval_calibrated_in_cv=True, calib_method='sigmoid', calib_cv=2)
    assert np.isfinite(cv.oof_proba).all()
    # 20-row outer fits, 10-row inner and calibration fits. No 40-row rank.
    assert set(len(rows) for rows, _ in fits) == {10, 20}
    assert all(rows <= set(development.index) and 'holdout_only' not in cols for rows, cols in fits)
    assert all(rows <= set(development.index) for rows in forest_rows)
    from omiclass.train.cv_engine import require_stratified_cv
    permitted = []
    for tr, _ in require_stratified_cv(labels, 2, 41, context='test').split(development, labels):
        outer_X, outer_y = development.iloc[tr], labels.iloc[tr]
        permitted.append(set(outer_X.index))
        for inner_tr, _ in require_stratified_cv(outer_y, 2, 41, context='test').split(outer_X, outer_y):
            permitted.append(set(outer_X.index[inner_tr]))
    assert all(rows in permitted for rows, _ in fits)
    for metric, (tr, va) in zip(cv.per_fold_metrics, require_stratified_cv(labels, 2, 41, context='test').split(development, labels)):
        record = metric['tree_selection'][0]
        assert set(record['fit_ids']) == set(development.index[tr])
        assert set(record['fit_ids']).isdisjoint(development.index[va])
        assert metric['n_features'] in {2, 4, 8} and metric['fs_scoring'] == 'f1_macro'
    _, params, _, scoring = inner_select_recipe(model_builder=builder, Xtr=development, ytr=labels,
        tune_space={}, tune_iter=1, tune_scoring='accuracy', tune_inner_cv=2, seed=41, n_jobs=1,
        feature_cfg=cfg.runtime.feature_selection)
    assert params['selector__top_k'] in {2, 4, 9} and scoring == 'f1_macro'
    model = builder().set_params(**params).fit(development, labels)
    trainer.cv_results['lr'] = cv
    path = trainer._save_model(model, 'lr.joblib')
    report = json.loads((path.parent/'tree_importance/lr/final.json').read_text())[0]
    assert report['provenance'] == 'final_full_development' and report['fit_ids'] == list(development.index)
    assert len(json.loads((path.parent/'tree_importance/lr/folds.json').read_text())) == 2
    monkeypatch.setattr(TreeImportanceSelector, 'fit', lambda *a, **k: pytest.fail('prediction refit'))
    loaded = joblib.load(path)
    np.testing.assert_allclose(loaded.predict_proba(X.iloc[40:]), loaded.predict_proba(X.iloc[40:, ::-1]))


def test_preprocessing_imputation_and_unsupported_configs(tmp_path):
    X, y = data(); cfg = config(tmp_path)
    cfg.project.modality = 'cptac_ms'
    X = X.abs() + 1; X.iloc[0, 1] = np.nan
    prep = TrainingPreprocessor(cfg, cptac=True)
    model = Trainer(cfg, tmp_path/'proteins', prep)._with_bulkformer_reduction(lambda: LogisticRegression())().fit(X, y)
    assert np.isfinite(model.prepare(X).to_numpy()).all()
    pd.testing.assert_frame_equal(model.prepare(X), model.preprocessor_.transform(X).loc[:, model.selected_features_])
    with pytest.raises(ValueError, match='No usable features'):
        Trainer(config(tmp_path), tmp_path/'constant')._with_bulkformer_reduction(lambda: LogisticRegression())().fit(X.fillna(0)*0, y)
    for update, message in [({'bulkformer': {'enabled': True}}, 'native expression'),
                            ({'project': dict(meta_path=tmp_path/'m', cluster_column='label', geneset_path=tmp_path/'g')}, 'preselected geneset')]:
        raw = config(tmp_path).model_dump(); raw.update(update)
        with pytest.raises(ValueError, match=message): Config(**raw)


def test_configuration_and_runtime_overrides(tmp_path):
    from omiclass.config.loaders import load_config
    from omiclass.cli.runtime import create_runtime_options_from_path_conf_kwargs
    cfg = load_config(dict(meta_path=tmp_path/'m', classification_column='label', marker_method='tree_importance',
        tree_top_k='all', tree_top_k_candidates=['2', 'all'], **{'batch_correction.algorithm': 'none'}))
    assert cfg.marker_selection.tree_importance.top_k == 'all'
    assert cfg.marker_selection.tree_importance.top_k_candidates == [2, 'all']
    opts = create_runtime_options_from_path_conf_kwargs(cfg, tmp_path/'x', {})
    assert opts.run_de is False and opts.input_mode == 'ready_for_training'
    with pytest.raises(ValueError, match='independent of DE'):
        create_runtime_options_from_path_conf_kwargs(cfg, tmp_path/'x', {'run_de': True})
    cfg.batch_correction.algorithm = 'limma'
    cfg.batch_correction.batch_column = 'batch'
    opts = create_runtime_options_from_path_conf_kwargs(cfg, tmp_path/'x', {})
    assert opts.run_batch is True and opts.run_de is False and opts.mode == 'batch-train'


def test_fixed_top_k_with_classifier_tuning_and_calibrated_ensemble(tmp_path):
    X, y = data(); cfg = config(tmp_path)
    cfg.runtime.feature_selection.enabled = False
    trainer = Trainer(cfg, tmp_path/'artifacts')
    builder = trainer._with_bulkformer_reduction(lambda: LogisticRegression())
    _, params, _, _ = inner_select_recipe(model_builder=builder, Xtr=X, ytr=y,
        tune_space={'estimator__C': Categorical([.1, 1.])}, tune_iter=1,
        tune_scoring='f1_macro', tune_inner_cv=2, seed=41, n_jobs=1,
        feature_cfg=cfg.runtime.feature_selection)
    assert params['selector__top_k'] == 3
    model = calibrate_within_training(fitted_or_builder=builder().set_params(**params),
        Xtr_used=X, ytr=y, method='sigmoid', cv=2, seed=41, ensemble=True)
    selectors = fitted_tree_selectors(model)
    assert len(selectors) == 2
    assert all(s.actual_selected_count_ == 3 and len(s.fit_ids_) == 24 for s in selectors)
    assert set(selectors[0].fit_ids_).isdisjoint(selectors[1].fit_ids_)
    path = trainer._save_model(model, 'ensemble.joblib')
    np.testing.assert_allclose(model.predict_proba(X), joblib.load(path).predict_proba(X.iloc[:, ::-1]))
    assert len(json.loads((path.parent/'tree_importance/ensemble/final.json').read_text())) == 2


@pytest.mark.parametrize('key', ['plain_random_forest', 'smote_random_forest', 'xgboost', 'light_gbm'])
def test_native_classifier_wrappers(tmp_path, key):
    from omiclass.models.registry import get_builder
    X, y = data(); cfg = config(tmp_path)
    params = dict(n_estimators=3, max_depth=2)
    if key == 'light_gbm': params.update(verbosity=-1, min_child_samples=2, num_leaves=4)
    base = get_builder(key, random_state=41, n_jobs=1, override_params=params)
    model = Trainer(cfg, tmp_path/key)._with_bulkformer_reduction(base)().fit(X, y)
    assert len(model.selected_features_) == 3
    assert model.predict_proba(X).shape == (len(X), 2)


@pytest.mark.parametrize('algorithm', ['frozen_quantile', 'reference_ruv', 'fsva_exact'])
def test_supported_reference_preprocessing_runs_before_selector(tmp_path, algorithm, monkeypatch):
    # Real frozen_quantile/RUV transforms; fsva_exact's R adapter is mocked.
    from omiclass.batch import reference_pipeline
    X, y = data(); X = X.abs() + 1
    control = tmp_path/'controls.txt'; control.write_text('\n'.join(X.columns[:3]))
    cfg = config(tmp_path, batch_correction=dict(algorithm=algorithm, input_scale='log1p_tpm',
        control_genes_path=control, control_justification='Synthetic controls', n_factors=1))
    metadata = pd.DataFrame({'label': y}, index=X.index)
    if algorithm == 'fsva_exact':
        class Reference:
            def fit(self, expr, meta): self.fit_ids = expr.columns.tolist(); return self
            def transform(self, expr): return expr + .5
        monkeypatch.setattr(reference_pipeline, 'make_reference', lambda cfg: Reference())
    prep = TrainingPreprocessor(cfg, metadata=metadata, reference=True)
    model = Trainer(cfg, tmp_path/'reference', prep)._with_bulkformer_reduction(lambda: LogisticRegression())().fit(X, y)
    selector = fitted_tree_selectors(model)[0]
    assert selector.fit_ids_ == list(X.index)
    pd.testing.assert_frame_equal(model.prepare(X), model.preprocessor_.transform(X).loc[:, model.selected_features_])
    np.testing.assert_allclose(model.predict_proba(X), model.predict_proba(X.iloc[:, ::-1]))


def test_native_rf_final_tuning_and_artifacts(tmp_path, monkeypatch):
    import omiclass.train.trainer as module
    cfg = config(tmp_path)
    original = module.get_builder
    def small(key, **kwargs):
        params = dict(kwargs.pop('override_params', {}) or {}, n_estimators=3, max_depth=2)
        return original(key, override_params=params, **kwargs)
    monkeypatch.setattr(module, 'get_builder', small)
    cfg.models.random_forest.defaults.calibration.calibrate = True
    from omiclass.config.schema import RFSearchSpace
    cfg.models.random_forest.defaults.search_space = RFSearchSpace(n_estimators=[3, 4], max_depth=[2, 3],
        min_samples_leaf=[1, 2], min_samples_split=[2, 3], max_features=['sqrt'])
    X, y = data()
    trainer = Trainer(cfg, tmp_path/'artifacts')
    row, path = trainer.run_rf_variant('plain_random_forest', X, y, 'plain_random_forest.joblib')
    assert np.isfinite(row['f1_macro_mean'])
    final = joblib.load(path)
    selectors = fitted_tree_selectors(final)
    assert len(selectors) == 1 and selectors[0].fit_ids_ == list(X.index)
    record = json.loads((path.parent/'tree_importance/plain_random_forest/final.json').read_text())[0]
    assert record['actual_selected_count'] in {2, 4, 8}
    doc = json.loads((path.parent.parent/'reports/plain_random_forest.report.json').read_text())
    assert doc['provenance']['cfg_short']['marker_selection_method'] == 'tree_importance'


def test_api_heads_holdout_invariance_and_label_free_prediction(tmp_path, monkeypatch):
    import api
    from omiclass.features.pairs import OvRTSPSelector
    from omiclass.de.limma_voom_runner import LimmaVoomRunner
    X, y = data(); X = X.abs() + 1
    expression, meta, split = tmp_path/'expr.csv', tmp_path/'meta.csv', tmp_path/'split.json'
    X.T.to_csv(expression)
    pd.DataFrame({'label': y.map({0: 'a', 1: 'b'})}, index=X.index).to_csv(meta)
    split.write_text(json.dumps(dict(train_index=list(X.index[:32]), test_index=list(X.index[32:]))))
    monkeypatch.setattr(OvRTSPSelector, 'fit', lambda *a, **k: pytest.fail('pairs called'))
    monkeypatch.setattr(LimmaVoomRunner, 'run_limma_voom', lambda *a, **k: pytest.fail('DE called'))
    scopes = []
    original = TreeImportanceSelector.fit
    def fit(self, values, target):
        scopes.append(set(values.index))
        return original(self, values, target)
    monkeypatch.setattr(TreeImportanceSelector, 'fit', fit)
    outputs = []
    for attempt in range(2):
        result = api.run(expression, meta_path=meta, classification_column='label', classes_names=['a', 'b'],
            output_dir=tmp_path/f'run{attempt}', raw_count=False, reuse_split=True, split_json=split,
            run_batch=False, marker_selection=dict(method='tree_importance', tree_importance=dict(
                n_estimators=2, n_resamples=1, top_k=3, top_k_candidates=[2, 'all'])),
            classification=dict(classifiers=['lr', 'svm', 'mlp'], mlp=dict(epochs=1), lr_c_values=[1.]),
            cv_folds=2, tuning_inner_cv=2, bayesian_iterations=1, random_state=41, n_jobs=1,
            **{'batch_correction.algorithm': 'none'})
        outputs.append(result.out_dir)
        if attempt == 0:
            metadata = pd.read_csv(meta, index_col=0)
            metadata.loc[X.index[32:], 'label'] = metadata.loc[X.index[32:], 'label'].map({'a': 'b', 'b': 'a'})
            metadata.to_csv(meta)
            external_change = X.copy(); external_change.iloc[32:] *= 100
            external_change.T.to_csv(expression)
    assert scopes and all(s <= set(X.index[:32]) for s in scopes) and any(len(s) < 16 for s in scopes)
    pd.testing.assert_frame_equal(pd.read_csv(outputs[0]/'leaderboard.csv'), pd.read_csv(outputs[1]/'leaderboard.csv'))
    assert json.loads((outputs[0]/'selection.json').read_text()) == json.loads((outputs[1]/'selection.json').read_text())
    board = pd.read_csv(outputs[0]/'leaderboard.csv')
    assert board.marker_selection_method.eq('tree_importance').all()
    assert set(board.classifier) == {'lr', 'svm', 'mlp'} and board.selected_feature_count.isin([2, 8]).all()
    manifest = json.loads((outputs[0]/'classification.json').read_text())
    monkeypatch.setattr(TreeImportanceSelector, 'fit', lambda *a, **k: pytest.fail('prediction refit'))
    for relative in manifest['models'].values():
        model = joblib.load(outputs[0]/relative)
        np.testing.assert_allclose(model.predict_proba(X.iloc[32:]), model.predict_proba(X.iloc[32:, ::-1]))
        assert fitted_tree_selectors(model)
    # Generic native saved-run prediction reads no outcome file and never fits.
    meta.unlink()
    replay = api.run(expression, output_dir=outputs[0])
    assert replay.out_dir == outputs[0]


def test_tree_native_stacking_with_selected_expression_passthrough(tmp_path, monkeypatch):
    import omiclass.train.trainer as module
    cfg = config(tmp_path)
    cfg.runtime.bayesian_iterations = 0
    cfg.marker_selection.tree_importance.n_estimators = 2
    cfg.marker_selection.tree_importance.n_resamples = 1
    original = module.get_builder
    def small(key, **kwargs):
        if key == 'stacked_ensemble': return original(key, **kwargs)
        params = dict(kwargs.pop('override_params', {}) or {}, n_estimators=3, max_depth=2)
        if 'light_gbm' in key: params.update(verbosity=-1, min_child_samples=2, num_leaves=4)
        return original(key, override_params=params, **kwargs)
    monkeypatch.setattr(module, 'get_builder', small)
    X, y = data()
    trainer = Trainer(cfg, tmp_path/'artifacts')
    summary = trainer.run(X, y)
    assert set(summary.metrics.model) == {'plain_random_forest', 'xgboost', 'light_gbm', 'stacked_ensemble'}
    assert summary.metrics.status.eq('ok').all()
    assert summary.metrics.marker_selection_method.eq('tree_importance').all()
    model = joblib.load(summary.artifact_paths['stacked_ensemble'])
    selectors = fitted_tree_selectors(model)
    assert len(selectors) == 4 and all(s.actual_selected_count_ == 3 for s in selectors)
    assert len(model._passthrough_features_in_) == 3
    np.testing.assert_allclose(model.predict_proba(X), model.predict_proba(X.iloc[:, ::-1]))
    fold = json.loads((tmp_path/'artifacts/tree_importance/stacked_ensemble/folds.json').read_text())[0]
    assert len(fold['members']) == 4
