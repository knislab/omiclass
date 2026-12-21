"""Bounded synthetic equivalence/performance runner, usable against old source.

Run each source in a fresh process. It never opens benchmark patient datasets.
Use --persistent to compare disk caches, or omit it to test ordinary API reuse.
Budgets are identical between revisions; --case ranking uses 40 adaptive main
trials and 10 preliminary trials, with three folds in both layers.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=['ranking', 'de', 'suite', 'micro', 'transforms'], required=True)
    parser.add_argument('--persistent', action='store_true')
    parser.add_argument('--family', choices=['rf', 'lgbm', 'xgb', 'smote'], default='rf')
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)
    if args.persistent:
        os.environ['OMICLASS_CACHE_ROOT'] = str(args.output / 'cache')
        os.environ['OMICLASS_CHECKPOINT_ROOT'] = str(args.output / 'checkpoints')
    else:
        os.environ.pop('OMICLASS_CACHE_ROOT', None)
        os.environ.pop('OMICLASS_CHECKPOINT_ROOT', None)
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold
    from skopt import BayesSearchCV
    from skopt.space import Integer, Real
    from lightgbm import LGBMClassifier
    from omiclass.models.xgboost import XGBNoEarlyStop
    from omiclass.config.schema import Config
    from omiclass.train.preprocessing import TrainingPreprocessor
    from omiclass.train.scoped import PartitionClassifier
    from omiclass.train import execution as ex
    from omiclass.train.trainer import Trainer
    from omiclass.features.bulkformer_reduction import _frame

    counts = Counter()
    original_bayes_fit = BayesSearchCV.fit
    def counted_bayes(self, *a, **kw):
        counts['bayesian_searches_started'] += 1
        result = original_bayes_fit(self, *a, **kw)
        counts['bayesian_searches_completed'] += 1
        return result
    BayesSearchCV.fit = counted_bayes
    for cls, label in ((RandomForestClassifier, 'rf'), (LGBMClassifier, 'lgbm'), (XGBNoEarlyStop, 'xgb')):
        original = cls.fit
        def counted(self, *a, _fit=original, _label=label, **kw):
            counts[_label + '_started'] += 1
            result = _fit(self, *a, **kw)
            counts[_label + '_completed'] += 1
            return result
        cls.fit = counted
    searches = []
    fitted_features = {}
    original_partition_fit = PartitionClassifier.fit
    def traced_partition(self, values, labels, **kw):
        result = original_partition_fit(self, values, labels, **kw)
        import hashlib
        context = (values.index.tolist(), values.columns.tolist(), np.asarray(labels).tolist(),
                   repr(self.estimator.get_params(deep=True)), self.subset_fraction)
        key = hashlib.sha256(repr(context).encode()).hexdigest()
        features = dict(selected=self.selected_features_,
                        preprocessed=getattr(self.preprocessor_, 'selected_features_', None))
        if key in fitted_features and fitted_features[key] != features:
            raise AssertionError('Repeated fitting context changed selected features')
        fitted_features[key] = features
        return result
    PartitionClassifier.fit = traced_partition
    search_entry = '_fit_search' if hasattr(ex, '_fit_search') else 'fit_search'
    original_search = getattr(ex, search_entry)
    def traced(search, *a, **kw):
        result = original_search(search, *a, **kw)
        scores = {k: v for k, v in search.cv_results_.items()
                  if 'test_score' in k or k == 'params'}
        searches.append(dict(best_params=search.best_params_, best_score=search.best_score_, results=scores))
        return result
    setattr(ex, search_entry, traced)
    cfg = Config(project=dict(meta_path=Path('/tmp/omiclass-phase1-synthetic/metadata.csv'),
        cluster_column='label', out_dir=args.output, classes_names=['A', 'B']),
        runtime=dict(random_state=11, log_transform=False, n_jobs=1, cv_folds=2,
            bayesian_iterations=2, tuning=dict(enabled=True, inner_cv=2),
            feature_selection=dict(enabled=True, subset_fracs=[.5], min_features=2)))
    rng = np.random.RandomState(11)
    X = pd.DataFrame(rng.normal(size=(60, 12)), index=[f's{i}' for i in range(60)],
                     columns=[f'g{i}' for i in range(12)])
    y = pd.Series([0, 1] * 30, index=X.index)
    if args.family == 'smote':
        y[:] = [0, 0, 1] * 20
    import random
    random.seed(12345)
    np.random.seed(12345)
    started = time.perf_counter()
    if args.case in {'ranking', 'de'}:
        Xtrain, Xtest = X.iloc[:48], X.iloc[48:]
        prep = TrainingPreprocessor(cfg)
        if args.case == 'de':
            counts_frame = pd.DataFrame(rng.poisson(40, size=(30, 60)),
                index=[f'g{i}' for i in range(30)], columns=X.index)
            counts_frame.loc[counts_frame.index[:6], y.eq(1)] *= 4
            X = np.log1p(counts_frame).T
            Xtrain, Xtest = X.iloc[:48], X.iloc[48:]
            cfg.de.geneset_selection = True
            cfg.de_gene_selection.min_genes = 4
            cfg.de_gene_selection.max_genes = 12
            cfg.de_gene_selection.max_genes_per_class = 6
            cfg.de_gene_selection.min_genes_per_class = 1
            cfg.de_gene_selection.one_vs_rest_fraction = 1.
            cfg.de_gene_selection.close_pair_fraction = 0.
            prep = TrainingPreprocessor(cfg, raw_expression=counts_frame,
                metadata=pd.DataFrame(index=X.index), de=True, work_dir=args.output / 'scratch')
        if args.family in {'rf', 'smote'}:
            model = RandomForestClassifier(n_estimators=3, max_depth=2, random_state=11, n_jobs=1)
            space = dict(n_estimators=Integer(3, 6), max_depth=Integer(1, 4), min_samples_leaf=Integer(1, 3))
            if args.family == 'smote':
                from omiclass.models.rf_smote import build_rf_smote
                model = build_rf_smote(random_state=11, n_jobs=1, n_estimators=3, max_depth=2)
                space = {'rf__' + k: v for k, v in space.items()}
        elif args.family == 'lgbm':
            model = LGBMClassifier(n_estimators=3, max_depth=2, num_leaves=4,
                min_child_samples=2, verbosity=-1, random_state=11, n_jobs=1)
            space = dict(n_estimators=Integer(3, 6), max_depth=Integer(1, 4), learning_rate=Real(.05, .3))
        else:
            model = XGBNoEarlyStop(n_estimators=3, max_depth=2, random_state=11, n_jobs=1)
            space = dict(n_estimators=Integer(3, 6), max_depth=Integer(1, 4), learning_rate=Real(.05, .3))
        prototype = PartitionClassifier(model, prep, cfg.runtime.feature_selection, subset_fraction=.5,
            seed=11, inner_cv=3, rank_space=space, rank_iterations=10)
        search = BayesSearchCV(prototype, {'estimator__' + k: v for k, v in space.items()},
            n_iter=40, cv=StratifiedKFold(3, shuffle=True, random_state=11), scoring='f1_macro',
            random_state=11, refit=False, n_jobs=1, error_score='raise')
        ex.fit_search(search, Xtrain, y.iloc[:48])
        final = clone(prototype).set_params(**search.best_params_).fit(Xtrain, y.iloc[:48])
        path = args.output / 'model.joblib'
        joblib.dump(final, path)
        replay = joblib.load(path)
        # A separate cohort exercises schema reordering and repeated prediction.
        external = Xtest.copy().iloc[:, ::-1]
        result = dict(selected_features=final.selected_features_, best_params=search.best_params_,
            best_score=search.best_score_, main_scores=search.cv_results_,
            predictions=final.predict(Xtest), probabilities=final.predict_proba(Xtest),
            replay_predictions=replay.predict(Xtest), replay_probabilities=replay.predict_proba(Xtest),
            external_predictions=replay.predict(external), external_probabilities=replay.predict_proba(external))
        # Runtime fields must never enter a numerical equivalence comparison.
        for key in list(result['main_scores']):
            if key.endswith('_time'):
                result['main_scores'].pop(key)
    elif args.case == 'suite':
        cfg.runtime.feature_selection.enabled = False
        from omiclass.config.schema import RFSearchSpace, LightGBMParamGrid, xgboostParamGrid
        cfg.models.random_forest.defaults.search_space = RFSearchSpace(n_estimators=[3, 5], max_depth=[2, 4],
            min_samples_split=[2, 4], min_samples_leaf=[1, 2], max_features=['sqrt', .5])
        cfg.models.light_gbm.param_grid = LightGBMParamGrid(n_estimators=[3, 5], num_leaves=[3, 6],
            max_depth=[2, 3], min_child_samples=[2, 4], learning_rate=[.1, .2],
            feature_fraction=[.8, 1.], bagging_fraction=[.8, 1.], bagging_freq=[0, 1],
            lambda_l1=[.001, .1], lambda_l2=[.001, .1])
        cfg.models.xgboost.param_grid = xgboostParamGrid(n_estimators=[3, 5], max_depth=[2, 3],
            learning_rate=[.1, .2], min_child_weight=[.1, 1.], gamma=[0., .1], reg_alpha=[0., .1],
            reg_lambda=[.1, 1.], subsample=[.8, 1.], colsample_bytree=[.8, 1.],
            colsample_bylevel=[.8, 1.], colsample_bynode=[.8, 1.])
        trainer = Trainer(cfg, args.output / 'train_artifacts', TrainingPreprocessor(cfg))
        trained = trainer.run(X.iloc[:48], y.iloc[:48])
        if not trained.metrics.status.eq('ok').all():
            raise RuntimeError(trained.metrics[['model', 'error']].to_string())
        models = {}
        for name, cv in trainer.cv_results.items():
            model = trainer.final_models[name]
            replay = joblib.load(trained.artifact_paths[name])
            models[name] = dict(folds=cv.per_fold_metrics, recipes=[vars(r) for r in cv.fold_recipes],
                oof_pred=cv.oof_pred, oof_proba=cv.oof_proba,
                predictions=model.predict(X.iloc[48:]), probabilities=model.predict_proba(X.iloc[48:]),
                replay_predictions=replay.predict(X.iloc[48:]), replay_probabilities=replay.predict_proba(X.iloc[48:]),
                external_probabilities=replay.predict_proba(X.iloc[48:, ::-1]))
        result = dict(models=models)
    elif args.case == 'transforms':
        from omiclass.features.bulkformer_reduction import EmbeddingRepresentation
        y[:] = [0, 1, 2] * 20
        result = {}
        for strategy in ('full', 'supervised', 'pca', 'supervised_pca'):
            transform = EmbeddingRepresentation(strategy=strategy, supervised_dimensions=8,
                pca_components=3, close_pair_pca_components=4, random_state=11).fit(X.iloc[:48], y.iloc[:48])
            path = args.output / (strategy + '.joblib')
            joblib.dump(transform, path)
            replay = joblib.load(path)
            result[strategy] = dict(features=transform.get_feature_names_out().tolist(),
                selected=getattr(transform.selector_, 'selected_features_', None),
                pca_components=getattr(transform.pca_, 'components_', None),
                transformed=transform.transform(X.iloc[48:]).to_numpy(),
                replay=replay.transform(X.iloc[48:]).to_numpy(),
                external=replay.transform(X.iloc[48:, ::-1]).to_numpy())
    else:
        width = 8000
        columns = [f'g{i}' for i in range(width)]
        begin = time.perf_counter()
        for _ in range(3):
            _frame(pd.DataFrame(np.ones((2, width)), columns=columns), expected=columns)
        schema_seconds = time.perf_counter() - begin
        wide = pd.DataFrame(rng.normal(size=(100, 12000)))
        try:
            from omiclass.train.data_identity import snapshot
            wide = snapshot(wide)
        except ImportError:
            pass
        begin = time.perf_counter()
        keys = [ex.key_for(wide) for _ in range(30)]
        hash_seconds = time.perf_counter() - begin
        wide_path = args.output / 'matrix.csv'
        pd.DataFrame(rng.normal(size=(200, 300))).to_csv(wide_path)
        from omiclass.utils.io import load_matrix
        begin = time.perf_counter()
        frames = [load_matrix(wide_path) for _ in range(6)]
        load_seconds = time.perf_counter() - begin
        value = np.arange(500_000, dtype=float)
        store = ex.Store('micro-payload')
        begin = time.perf_counter()
        for _ in range(15):
            store.obtain('same', lambda: value)
        payload_seconds = time.perf_counter() - begin
        result = dict(schema_seconds=schema_seconds, hash_seconds=hash_seconds,
            load_seconds=load_seconds, payload_seconds=payload_seconds,
            stable_keys=len(set(keys)) == 1, identical_frames=all(frames[0].equals(f) for f in frames))
    elapsed = time.perf_counter() - started
    files = [p for p in args.output.rglob('*') if p.is_file()]
    metrics = dict(elapsed_seconds=elapsed, estimator_fits=dict(counts), files=len(files),
        logical_bytes=sum(p.stat().st_size for p in files),
        allocated_bytes=sum(p.stat().st_blocks * 512 for p in files),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source=str(Path(ex.__file__).resolve()), case=args.case, family=args.family,
        persistent=args.persistent, search_requests=len(searches))
    metrics['global_numpy_rng'] = np.random.get_state()
    metrics['global_python_rng'] = random.getstate()
    try:
        from omiclass.train.measurements import statistics
        from omiclass.utils.memory_cache import memory_cache
        metrics.update(telemetry=statistics(), memory_cache=memory_cache.info())
    except ImportError:
        pass
    def serial(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, Path): return str(value)
        if hasattr(value, '__dict__'): return vars(value)
        raise TypeError(type(value).__name__)
    for name, value in (('result', result), ('searches', searches), ('measurements', metrics),
                        ('fitted_features', fitted_features)):
        (args.output / (name + '.json')).write_text(json.dumps(value, default=serial, sort_keys=True, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if not k.startswith('global_')}, default=serial, sort_keys=True))


if __name__ == '__main__':
    main()
