"""Opt-in fixed-six native stack; production source and launchers stay loaded.

This is a different scientific method from selecting a variant per family in
each stacking split. Native candidates, tuning, calibration, preprocessing and
fold construction are unchanged. New stack checkpoints have a distinct namespace.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

CANDIDATES = ('plain_random_forest', 'weighted_random_forest', 'xgboost',
              'weighted_xgboost', 'light_gbm', 'weighted_light_gbm')
PROTOCOL = 'fixed-six-honest-native-v1'


def code_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def stable_search_payload(value):
    """Hash search semantics, excluding skopt's unused default sampling RNG.

    Native BayesSearchCV supplies its explicit random_state to sampling. Frozen
    scipy distributions otherwise capture process-global RNG state in a cache
    key. Keep every declared dimension attribute; transformers are deterministic
    products of those attributes. Do not alter the actual search objects.
    """
    from skopt.space import Real, Integer, Categorical
    if type(value) in (Real, Integer, Categorical):
        return ('fixed-six-search-dimension-v1', type(value).__name__,
                {k: stable_search_payload(v) for k, v in vars(value).items()
                 if k not in ('_rvs', 'transformer')})
    if isinstance(value, dict):
        return {k: stable_search_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(stable_search_payload(v) for v in value)
    return value


@contextmanager
def read_through(*, checkpoint_sources=(), cache_sources=(), require_saved_candidates=False,
                 verified_manifest=None):
    """Read immutable committed source entries; every miss writes locally only.

    Native content keys bind ordered X/y, columns, builder/preprocessor settings,
    folds, seeds, calibration and source/library identity. Never borrow an old
    process's lock, including locks held by a paused process.
    """
    import joblib
    from omiclass.train import execution as ex
    from omiclass.train import cv_engine
    original = ex.Store.obtain
    original_compute = ex.Store.compute
    original_cv_store = cv_engine.Store
    local_cp = Path(os.environ['OMICLASS_CHECKPOINT_ROOT']).resolve()
    local_cache = Path(os.environ['OMICLASS_CACHE_ROOT']).resolve()
    sources = {str(local_cp): tuple(map(Path, checkpoint_sources)),
               str(local_cache): tuple(map(Path, cache_sources))}
    hits = []
    aliases = verified_manifest['_aliases'] if verified_manifest is not None else {}

    def obtain(store, key, calculate):
        if store.root is None or (store.root / key / 'complete.json').is_file():
            return original(store, key, calculate)
        roots = sources.get(str(store.root.parent.resolve()), ())
        for source in roots:
            directory = source / store.root.name / key
            manifest = directory / 'complete.json'
            if not manifest.is_file():
                continue
            metadata = json.loads(manifest.read_text())
            payload = directory / 'value.joblib'
            if metadata.get('source') != ex.source_identity():
                raise ValueError('Source/library identity differs: ' + str(directory))
            if ex.digest(payload) != metadata.get('sha256'):
                raise ValueError('Saved-work checksum mismatch: ' + str(directory))
            hits.append(dict(namespace=store.root.name, key=key, source=str(directory),
                             sha256=metadata['sha256']))
            ex.emit('compatible_saved_work_loaded', **hits[-1])
            return ex.cap_cached_resources(joblib.load(payload))
        if require_saved_candidates and store.root.name == 'candidates':
            raise ValueError('Completed standalone candidate does not match; refusing retraining: ' + key)
        return original(store, key, calculate)

    def compute(store, payload, calculate):
        if store.root is None or store.root.name not in ('searches', 'outer-folds'):
            return original_compute(store, payload, calculate)
        # Legacy exact keys remain valid and take priority. New entries use a
        # stable key, only for searches with an explicit integer random seed.
        import numbers
        seed_index = 8 if store.root.name == 'searches' else 9
        if not isinstance(payload[seed_index], numbers.Integral):
            return original_compute(store, payload, calculate)
        legacy_key = ex.key_for(payload)
        roots = sources.get(str(store.root.parent.resolve()), ())
        if any((root / store.root.name / legacy_key / 'complete.json').is_file()
               for root in (store.root.parent, *roots)):
            return store.obtain(legacy_key, calculate)
        key = ex.key_for(('fixed-six-stable-search-key-v1', stable_search_payload(payload)))
        entry = aliases.get((store.root.name, key))
        if entry is not None and not (store.root / key / 'complete.json').is_file():
            from full_runs.tools.verified_stacking_manifest import load_entry
            value = load_entry(entry)
            hit = dict(namespace=store.root.name, key=key, source=entry['directory'],
                       sha256=entry['sha256'], verified_manifest=True)
            hits.append(hit)
            ex.emit('compatible_saved_work_loaded', **hit)
            return value
        return store.obtain(key, calculate)

    class ParallelReadThroughStore(ex.Store):
        # nested_oof_cv's local execute_fold is cloudpickled by joblib. A local
        # class carries this reader into spawned workers; a parent-only method
        # monkeypatch would otherwise silently disappear in those processes.
        def obtain(self, key, calculate):
            from omiclass.train import execution as child_ex
            previous = child_ex.Store.obtain
            child_ex.Store.obtain = obtain
            try:
                return obtain(self, key, calculate)
            finally:
                child_ex.Store.obtain = previous

        def compute(self, payload, calculate):
            from omiclass.train import execution as child_ex
            previous, previous_compute = child_ex.Store.obtain, child_ex.Store.compute
            child_ex.Store.obtain, child_ex.Store.compute = obtain, compute
            try:
                return compute(self, payload, calculate)
            finally:
                child_ex.Store.obtain, child_ex.Store.compute = previous, previous_compute

    ex.Store.obtain = obtain
    ex.Store.compute = compute
    cv_engine.Store = ParallelReadThroughStore
    try:
        yield hits
    finally:
        ex.Store.obtain = original
        ex.Store.compute = original_compute
        cv_engine.Store = original_cv_store


def candidate_cv(trainer, key, X, y):
    """Exactly the standalone candidate's native nested-CV recipe; no final refit."""
    from omiclass.train.cv_engine import nested_oof_cv
    r = trainer.cfg.runtime
    builder, space, kwargs, cal = trainer._candidate_setup(key, X, y)
    return nested_oof_cv(model_builder=builder, X=X, y=y,
        outer_splits=int(r.cv_folds), seed=int(r.random_state), tune_space=space,
        tune_iter=trainer._tune_iterations(),
        tune_scoring=str(getattr(r.tuning, 'scoring_override', None) or r.scoring),
        tune_inner_cv=int(r.tuning.inner_cv or 3), n_jobs=int(r.n_jobs),
        feature_cfg=r.feature_selection,
        eval_calibrated_in_cv=bool(getattr(cal, 'calibrate', False)),
        calib_method=str(getattr(cal, 'method', 'sigmoid')),
        calib_cv=int(r.cv_folds), calibration_ensemble=bool(getattr(cal, 'ensemble', False)),
        fit_kwargs=kwargs, pair_features=False)


def validate_cv(cv, X, y, *, folds, seed, excluded=()):
    import numpy as np
    from omiclass.train.cv_engine import require_stratified_cv
    classes = np.array(sorted(y.unique()))
    if not np.array_equal(cv.classes, classes) or not np.array_equal(cv.oof_true, y.to_numpy()):
        raise ValueError('Candidate labels/class order differ')
    if cv.oof_proba.shape != (len(X), len(classes)) or not np.isfinite(cv.oof_proba).all():
        raise ValueError('Incomplete candidate probability block')
    if not np.allclose(cv.oof_proba.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError('Candidate probability rows are not normalized')
    # IDs and row order are checked against the actual deterministic split,
    # including any preprocessing/feature-selection scopes saved by native CV.
    partitions = list(require_stratified_cv(y, folds, seed, context='fixed-six audit').split(X, y))
    if len(partitions) != len(cv.per_fold_metrics):
        raise ValueError('Candidate fold count differs')
    if len(cv.fold_recipes) != len(partitions):
        raise ValueError('Candidate recipe count differs')
    for number, ((tr, va), metric, recipe) in enumerate(zip(partitions, cv.per_fold_metrics, cv.fold_recipes), 1):
        train, pred = X.index[tr].tolist(), X.index[va].tolist()
        if recipe.outer_fold != number or metric['fold'] != number:
            raise ValueError('Candidate fold numbering differs')
        # Legacy CV metrics do not save prediction IDs. Their exact order is
        # bound by the content key, which includes X.iloc[va] and y.iloc[va].
        if ('train_ids' in metric and metric['train_ids'] != train or
                'validation_ids' in metric and metric['validation_ids'] != pred):
            raise ValueError('Fold IDs or row order differ')
        if set(train + pred) & set(excluded):
            raise ValueError('Outer validation patient entered a stack training block')
        for ids in metric.get('preprocessing_fit_ids', []):
            if not set(ids).issubset(train):
                raise ValueError('Preprocessing scope includes a validation patient')


def compact_fold_provenance(cv, input_features):
    """Keep fold evidence without repeating a full expression schema 150 times."""
    records = []
    for metric, recipe in zip(cv.per_fold_metrics, cv.fold_recipes):
        row = dict(metric)
        selected = row.pop('selected_features', None)
        if selected is not None:
            row['selected_features_sha256'] = hashlib.sha256(
                json.dumps(selected, separators=(',', ':'), default=str).encode()).hexdigest()
            if list(selected) == list(input_features):
                row['selected_features_ref'] = 'input_features'
            else:
                row['selected_features'] = selected
        row['best_params'] = dict(recipe.best_params)
        records.append(row)
    return records


def run_stacked(trainer, key, X, y, filename_for_artifact, model_conf):
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, accuracy_score
    from omiclass.models.stacked import HonestStackingClassifier, probability_columns
    from omiclass.train.cv_engine import CVResult, require_stratified_cv, _safe_prob_metrics
    from omiclass.train.selection import selection_summary
    from omiclass.reporting.per_model_report import report_cv
    from omiclass.utils.toolbox import _build_class_name_map
    from omiclass.train.execution import scope
    if trainer.cfg.marker_selection.method != 'de':
        # The configuration's historical name 'de' covers DE and expression.
        # Other marker protocols require their own passthrough validation.
        raise ValueError('Fixed-six pilot supports the native DE/expression marker protocol only')
    if any(c not in trainer.cv_results or c not in trainer.final_models for c in CANDIDATES):
        raise ValueError('Fixed-six needs all six completed standalone candidates')
    r = trainer.cfg.runtime
    settings = trainer.cfg.models.stacked_ensemble
    classes = np.array(sorted(y.unique()))
    for c in CANDIDATES:
        validate_cv(trainer.cv_results[c], X, y, folds=int(r.cv_folds), seed=int(r.random_state))
        if set(trainer.final_models[c].classes_) != set(classes):
            raise ValueError('Full-training base model class order is incompatible')
    outer = require_stratified_cv(y, int(r.cv_folds), int(r.random_state), context=PROTOCOL)
    cols = probability_columns(CANDIDATES, classes)
    scoring = str(getattr(r.tuning, 'scoring_override', None) or r.scoring)
    passthrough = bool(settings.passthrough)
    oof = np.full((len(X), len(classes)), np.nan)
    predicted = np.empty(len(X), dtype=y.dtype)
    metrics = []

    def meta():
        return LogisticRegression(max_iter=int(settings.logistic_regression.max_iter),
            solver=str(settings.logistic_regression.solver), random_state=int(r.random_state))

    def fit_combiner(values, labels, probabilities):
        # Existing class/feature alignment and logistic settings are retained.
        model = HonestStackingClassifier(estimators=[(c, trainer.final_models[c]) for c in CANDIDATES],
            final_estimator=meta(), cv='prefit', stack_method='predict_proba',
            passthrough=passthrough, n_jobs=int(r.n_jobs))
        prep = trainer._stack_preprocessor()
        if passthrough and prep is not None:
            model.passthrough_preprocessor_ = clone(prep).fit(values, labels)
        model.fit_honest(values, labels, probabilities)
        return model

    for fold, (tr, va) in enumerate(outer.split(X, y), 1):
        Xtr, ytr, Xva = X.iloc[tr], y.iloc[tr], X.iloc[va]
        with scope(stage='fixed_six_outer', stacking_outer_fold=fold):
            inner = []
            validation = []
            scopes = []
            for c in CANDIDATES:
                cv = candidate_cv(trainer, c, Xtr, ytr)
                validate_cv(cv, Xtr, ytr, folds=int(r.cv_folds), seed=int(r.random_state), excluded=Xva.index)
                inner.append(cv.oof_proba)
                validation.append(trainer.cv_results[c].oof_proba[va])
                scopes.append(dict(candidate=c, folds=compact_fold_provenance(cv, Xtr.columns)))
            Ztr = pd.DataFrame(np.concatenate(inner, axis=1), index=Xtr.index, columns=cols)
            # Outer combiners use probability arrays only; no full-development
            # fitted base object participates in their fitting or prediction.
            prep = trainer._stack_preprocessor()
            prep = clone(prep).fit(Xtr, ytr) if passthrough and prep is not None else None
            Zva = pd.DataFrame(np.concatenate(validation, axis=1), index=Xva.index, columns=cols)
            if passthrough:
                train_pass = prep.transform(Xtr) if prep is not None else Xtr
                valid_pass = prep.transform(Xva) if prep is not None else Xva
                pass_columns = [f'passthrough_{i}_{name}' for i, name in enumerate(train_pass.columns)]
                Ztr = pd.concat([Ztr, train_pass.set_axis(pass_columns, axis=1)], axis=1)
                Zva = pd.concat([Zva, valid_pass.set_axis(pass_columns, axis=1)], axis=1)
            combiner = meta().fit(Ztr, np.searchsorted(classes, ytr.to_numpy()))
            p = combiner.predict_proba(Zva.loc[:, Ztr.columns])
            pred = classes[p.argmax(axis=1)]
            oof[va], predicted[va] = p, pred
            row = dict(fold=fold, f1_macro=float(f1_score(y.iloc[va], pred, average='macro')),
                accuracy=float(accuracy_score(y.iloc[va], pred)), train_ids=Xtr.index.tolist(),
                validation_ids=Xva.index.tolist(), probability_columns=cols,
                meta_feature_columns=Ztr.columns.tolist(), passthrough=passthrough,
                fixed_candidates=list(CANDIDATES), stacking_oof_scopes=scopes)
            row.update(_safe_prob_metrics(y.iloc[va].to_numpy(), p, classes))
            if scoring != 'f1_macro':
                # Scorers using estimator predictions would need a safe adapter;
                # the reviewed ALS/AML production protocols select on macro-F1.
                raise ValueError('Fixed-six pilot requires production f1_macro selection')
            row['selection_score'] = row['f1_macro']
            metrics.append(row)
    cv = CVResult(oof_true=y.to_numpy(), oof_pred=predicted, oof_proba=oof,
                  per_fold_metrics=metrics, fold_recipes=[], classes=classes)
    trainer.cv_results[key] = cv
    full_Z = pd.DataFrame(np.concatenate([trainer.cv_results[c].oof_proba for c in CANDIDATES], axis=1),
                          index=X.index, columns=cols)
    final = fit_combiner(X, y, full_Z)
    trainer.final_models[key] = final
    saved = trainer._save_model(final, filename_for_artifact, model_key=key)
    frame = pd.DataFrame(metrics)
    row = dict(model=key, protocol=PROTOCOL,
               f1_macro_mean=frame.f1_macro.mean(), f1_macro_std=frame.f1_macro.std(),
               accuracy_mean=frame.accuracy.mean(), accuracy_std=frame.accuracy.std())
    row.update(selection_summary(metrics, scoring))
    protocol = dict(protocol=PROTOCOL, implementation_sha256=code_sha256(),
        method_change='Six prespecified variants replace training-local family-wise variant selection',
        fixed_candidates=list(CANDIDATES), outer_folds=metrics, class_order=classes.tolist(),
        input_features=X.columns.tolist(), full_training_ids=X.index.tolist(),
        probability_columns=cols, final_oof_source='six standalone training-only outer-CV arrays',
        meta_feature_columns=final.meta_feature_columns_, passthrough=passthrough)
    (trainer.artifacts_dir / 'stacking_fit_scope.json').write_text(json.dumps(protocol, indent=2, default=str))
    report_cv(cvres=cv, artifacts_dir=trainer.artifacts_dir, model_name=key,
        estimator_cls_name=type(final).__name__, X_shape=X.shape, y_series=y,
        seed=int(r.random_state), cfg_short=dict(protocol=PROTOCOL, fixed_candidates=list(CANDIDATES),
        cv_folds=int(r.cv_folds), scoring=scoring, passthrough=passthrough),
        class_name_map=_build_class_name_map(y, trainer.cfg))
    return row, saved


@contextmanager
def installed():
    from omiclass.train import trainer as module
    from omiclass.train import classification
    old_run, old_checkpoint = module.Trainer.run_stacked, module.Trainer._candidate_checkpoint
    old_comparison = classification.run_comparison
    native_store = module.Store
    namespace = 'fixed-six-' + code_sha256()[:16] + '-candidates'

    def checkpoint(self, key, *args, **kwargs):
        if key != 'stacked_ensemble':
            return old_checkpoint(self, key, *args, **kwargs)
        def store(name, checkpoint=False):
            return native_store(namespace if name == 'candidates' else name, checkpoint=checkpoint)
        module.Store = store
        try:
            return old_checkpoint(self, key, *args, **kwargs)
        finally:
            module.Store = native_store

    def comparison(trainer, X, y):
        result = old_comparison(trainer, X, y)
        mask = result.metrics['model'].eq('stacked_ensemble')
        if mask.any():
            result.metrics.loc[mask, 'protocol'] = PROTOCOL
            path = trainer.artifacts_dir.parent / 'classification.json'
            if path.is_file():
                document = json.loads(path.read_text())
                document.setdefault('protocols', {})['stacked_ensemble'] = PROTOCOL
                document['stacking_implementation_sha256'] = code_sha256()
                document['stacking_method_change'] = 'Six prespecified variants replace per-partition family-wise variant selection'
                path.write_text(json.dumps(document, indent=2))
        return result

    module.Trainer.run_stacked = run_stacked
    module.Trainer._candidate_checkpoint = checkpoint
    classification.run_comparison = comparison
    try:
        yield
    finally:
        module.Trainer.run_stacked = old_run
        module.Trainer._candidate_checkpoint = old_checkpoint
        classification.run_comparison = old_comparison
        module.Store = native_store
