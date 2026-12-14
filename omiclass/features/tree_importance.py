"""Training-local random-forest impurity ranking of original expression columns.

Average tied ranks are aggregated across stratified subsamples. Equal aggregate
ranks are resolved by feature identifier (lexical order), never input position.
This predictive impurity importance is neither causal nor unbiased biological
importance. No fitted forest is used for prediction.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted


def candidate_sizes(candidates, width):
    """Cap by the known schema; each fit caps again after local eligibility."""
    return sorted({width if k == "all" else min(int(k), width) for k in candidates})


class TreeImportanceSelector(TransformerMixin, BaseEstimator):
    def __init__(self, *, estimator="random_forest", importance="impurity",
                 n_estimators=500, class_weight="balanced_subsample", min_samples_leaf=2,
                 n_resamples=5, subsample_fraction=0.8, aggregation="mean_rank",
                 top_k=200, top_k_candidates=(50, 100, 200, 500, 1000, "all"),
                 random_state=80, n_jobs=1):
        self.estimator = estimator
        self.importance = importance
        self.n_estimators = n_estimators
        self.class_weight = class_weight
        self.min_samples_leaf = min_samples_leaf
        self.n_resamples = n_resamples
        self.subsample_fraction = subsample_fraction
        self.aggregation = aggregation
        self.top_k = top_k
        self.top_k_candidates = top_k_candidates
        self.random_state = random_state
        self.n_jobs = n_jobs

    @staticmethod
    def _matrix(X):
        if (not isinstance(X, pd.DataFrame) or not X.columns.is_unique or
                not X.index.is_unique or X.shape[1] == 0 or len(X) == 0):
            raise ValueError("tree_importance requires nonempty expression with unique sample/feature identifiers")
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("tree_importance requires finite values; fit preprocessing/imputation first")

    def fit(self, X, y):
        from omiclass.config.schema import TreeImportanceCfg
        # Validate direct sklearn/API use as strictly as configuration use.
        TreeImportanceCfg(**{k: v for k, v in self.get_params(deep=False).items()
                             if k not in {"random_state", "n_jobs"}})
        self._matrix(X)
        if isinstance(y, pd.Series) and not y.index.equals(X.index):
            raise ValueError("tree_importance labels must align with training sample identifiers")
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(X) or pd.isna(labels).any():
            raise ValueError("tree_importance needs complete training labels")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.fit_ids_ = X.index.tolist()
        self.classes_ = np.unique(labels)
        self.seeds_, self.resample_ids_, self.resample_sizes_ = [], [], []
        importances = []
        for resample in range(self.n_resamples):
            seed = int(np.random.SeedSequence([self.random_state, resample]).generate_state(1)[0])
            rng = np.random.RandomState(seed)
            # Floor per-class sizes, retaining one observation even when the
            # requested fraction is too small. Singletons are always retained.
            rows = np.concatenate([rng.choice(indices, max(1, int(np.floor(
                self.subsample_fraction * len(indices)))), replace=False)
                for cls in self.classes_ for indices in [np.flatnonzero(labels == cls)]])
            rows.sort()
            forest = RandomForestClassifier(n_estimators=self.n_estimators,
                class_weight=self.class_weight, min_samples_leaf=self.min_samples_leaf,
                random_state=seed, n_jobs=self.n_jobs)
            forest.fit(X.iloc[rows], labels[rows])
            importances.append(forest.feature_importances_)
            self.seeds_.append(seed)
            self.resample_ids_.append(X.index[rows].tolist())
            self.resample_sizes_.append(len(rows))
        self.importances_ = np.asarray(importances)
        self.ranks_ = np.asarray([rankdata(-values, method="average") for values in self.importances_])
        self.mean_ranks_ = self.ranks_.mean(axis=0)
        self.mean_importances_ = self.importances_.mean(axis=0)
        # Identifiers are saved as supplied; string keys only resolve rank ties.
        order = sorted(range(X.shape[1]), key=lambda i: (self.mean_ranks_[i], str(X.columns[i])))
        count = X.shape[1] if self.top_k == "all" else min(int(self.top_k), X.shape[1])
        # Keep the original fitted schema order, including for the all control.
        chosen = set(order[:count])
        self.selected_features_ = [name for i, name in enumerate(X.columns) if i in chosen]
        self.actual_selected_count_ = len(self.selected_features_)
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_features_")
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("tree_importance prediction requires unique named expression columns")
        missing = set(self.selected_features_) - set(X.columns)
        if missing:
            raise ValueError(f"Prediction lacks tree-selected features: {sorted(missing, key=str)[:5]}")
        return X.loc[:, self.selected_features_].copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_features_")
        return np.asarray(self.selected_features_, dtype=object)

    def selection_artifact(self):
        check_is_fitted(self, "selected_features_")
        return dict(method="tree_importance", importance="impurity", settings=self.get_params(deep=False),
            eligible_features=self.feature_names_in_.tolist(), mean_ranks=self.mean_ranks_.tolist(),
            mean_importance=self.mean_importances_.tolist(), resample_ranks=self.ranks_.tolist(),
            resample_importance=self.importances_.tolist(), seeds=self.seeds_,
            fit_ids=self.fit_ids_, resample_ids=self.resample_ids_,
            selected_features=self.selected_features_, actual_selected_count=self.actual_selected_count_,
            tie_break="feature identifier lexical order; output in fitted expression order",
            small_class_fallback="max(1, floor(class size * fraction)) per class, without replacement")


def fitted_tree_selectors(model):
    """Find fitted selectors through partition, calibration and stack wrappers."""
    from omiclass.train.scoped import PartitionClassifier
    if isinstance(model, TreeImportanceSelector):
        return [model] if hasattr(model, "selected_features_") else []
    if isinstance(model, PartitionClassifier):
        selector = getattr(model, "selector_", None)
        return [selector] if selector is not None else []
    children = [getattr(item, "estimator", getattr(item, "base_estimator", None))
                for item in getattr(model, "calibrated_classifiers_", [])]
    children += [step for _, step in getattr(model, "steps", [])]
    children += [estimator for _, estimator in getattr(model, "estimators", [])]
    prep = getattr(model, "passthrough_preprocessor_", None)
    if prep is not None:
        children.append(prep)
    return [selector for child in children if child is not None
            for selector in fitted_tree_selectors(child)]
