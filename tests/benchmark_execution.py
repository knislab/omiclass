"""Small, deterministic execution validation; never reads experiment datasets.

Run in separate Python processes with PYTHONPATH selecting baseline/current
source. Production profiles, CV settings and datasets are never edited.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from omiclass.config.schema import Config
from omiclass.train.preprocessing import TrainingPreprocessor
from omiclass.train.trainer import Trainer


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=['rf', 'suite', 'severe', 'de'], required=True)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = Config(project=dict(meta_path=Path('/tmp/omiclass-execution-validation/metadata.csv'),
        cluster_column='label', classes_names=['A', 'B'], out_dir=args.output),
        runtime=dict(random_state=11, log_transform=False, n_jobs=args.jobs,
            cv_folds=5 if args.case == 'rf' else 2,
            bayesian_iterations=40 if args.case == 'rf' else 2,
            tuning=dict(enabled=True, inner_cv=3 if args.case == 'rf' else 2),
            feature_selection=dict(enabled=False)))
    cfg.models.random_forest.defaults.search_space = dict(n_estimators=[6, 12], max_depth=[2, 6],
        min_samples_split=[2, 5], min_samples_leaf=[1, 2], max_features=['sqrt', .5])
    # Model schemas intentionally expose the complete original search space.
    # Tiny tree counts make a whole-suite regression practical on synthetic data.
    from omiclass.config.schema import RFSearchSpace, LightGBMParamGrid, xgboostParamGrid
    cfg.models.random_forest.defaults.search_space = RFSearchSpace(**cfg.models.random_forest.defaults.search_space)
    cfg.models.light_gbm.param_grid = LightGBMParamGrid(learning_rate=[.1, .2], num_leaves=[3, 6],
        max_depth=[2, 3], feature_fraction=[.8, 1.], bagging_fraction=[.8, 1.],
        n_estimators=[3, 5], min_child_samples=[2, 4], bagging_freq=[0, 1],
        lambda_l1=[.001, .1], lambda_l2=[.001, .1])
    cfg.models.xgboost.param_grid = xgboostParamGrid(learning_rate=[.1, .2], n_estimators=[3, 5],
        max_depth=[2, 3], min_child_weight=[.1, 1.], gamma=[0., .1], reg_alpha=[0., .1],
        reg_lambda=[.1, 1.], subsample=[.8, 1.], colsample_bytree=[.8, 1.],
        colsample_bylevel=[.8, 1.], colsample_bynode=[.8, 1.])
    rng = np.random.RandomState(11)
    n = 360 if args.case == 'rf' else 216 if args.case == 'severe' else 64
    width = 96 if args.case == 'rf' else 10
    X = pd.DataFrame(rng.normal(size=(n + 16, width)), index=[f's{i}' for i in range(n + 16)],
                     columns=[f'g{i}' for i in range(width)])
    X['constant'] = 1.
    y = pd.Series((X.g0 + .5 * X.g1 > 0).astype(int), index=X.index)
    if args.case == 'suite':
        # Balanced dispatch exercises RF, both boosting families and honest stacking.
        y.iloc[:n] = [0, 1] * (n // 2)
    elif args.case == 'severe':
        cfg.project.classes_names = ['A', 'B', 'C']
        y.iloc[:n] = rng.permutation([0] * 144 + [1] * 48 + [2] * 24)
    train, holdout = X.iloc[:n], X.iloc[n:]
    start = time.perf_counter()
    if args.case == 'de':
        cfg.de.geneset_selection = True
        cfg.de_gene_selection.min_genes = 4
        cfg.de_gene_selection.max_genes = 12
        cfg.de_gene_selection.max_genes_per_class = 6
        cfg.de_gene_selection.min_genes_per_class = 1
        cfg.de_gene_selection.one_vs_rest_fraction = 1.
        cfg.de_gene_selection.close_pair_fraction = 0.
        counts = pd.DataFrame(rng.poisson(40, size=(40, n)), index=[f'g{i}' for i in range(40)], columns=train.index)
        counts.loc[counts.index[:6], y.iloc[:n].eq(1)] *= 4
        matrix = np.log1p(counts).T
        def fit():
            return TrainingPreprocessor(cfg, raw_expression=counts, de=True,
                metadata=pd.DataFrame(index=train.index), work_dir=args.output / 'scratch').fit(matrix, y.iloc[:n])
        first = fit(); first_seconds = time.perf_counter() - start
        before = time.perf_counter(); second = fit(); second_seconds = time.perf_counter() - before
        result = dict(selected_features=first.selected_features_, fit_ids=first.fit_ids_,
            transformed=first.transform(matrix).to_numpy(), repeated_features=second.selected_features_,
            first_seconds=first_seconds, second_seconds=second_seconds)
    else:
        trainer = Trainer(cfg, args.output / 'train_artifacts', TrainingPreprocessor(cfg))
        if args.case == 'rf':
            row, _ = trainer.run_rf_variant('plain_random_forest', train, y.iloc[:n], 'plain_random_forest.joblib')
            board = pd.DataFrame([dict(row, status='ok')])
        else:
            board = trainer._run_omiclass(train, y.iloc[:n]).metrics
            if not board.status.eq('ok').all():
                raise RuntimeError(board[['model', 'status', 'error']].to_string())
        model_results = {}
        for name, cv in trainer.cv_results.items():
            report = json.loads((args.output / 'reports' / (name + '.report.json')).read_text())
            model_results[name] = dict(oof_pred=cv.oof_pred, oof_proba=cv.oof_proba,
                folds=cv.per_fold_metrics, recipes=[vars(recipe) for recipe in cv.fold_recipes],
                final_parameters=report['tuning']['final_params_full_data'],
                final_pred=trainer.final_models[name].predict(holdout),
                final_proba=trainer.final_models[name].predict_proba(holdout))
        from omiclass.train.selection import rank_candidates
        ranked, _ = rank_candidates(board, trainer.final_models, cfg.runtime.scoring)
        result = dict(models=model_results, leaderboard=board.to_dict('records'),
            ranking=ranked.model.tolist(), selected_model=ranked.iloc[0].model)
    result.update(case=args.case, jobs=args.jobs, elapsed_seconds=time.perf_counter() - start,
                  samples=n, input_features=width + 1)
    (args.output / 'result.json').write_text(json.dumps(result, default=serial, indent=2))
    print(json.dumps(dict(case=args.case, jobs=args.jobs, seconds=result['elapsed_seconds'], output=str(args.output))))


if __name__ == '__main__':
    main()
