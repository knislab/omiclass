# omiclass/train/cv_engine.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, log_loss, roc_auc_score, average_precision_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import get_scorer

from skopt import BayesSearchCV
from omiclass.train.selection import fold_selection_score
from omiclass.errors.errors import CVError
from omiclass.utils.resource_phase import phased,owner
from omiclass.train.execution import fit_search, fit_grid, jobs, serial_estimator, allocate_estimator, Store, scientific, scope, worker_region, current_context, inside_parallel


def _bulkformer_representation_from_model(model):
    candidates = [model]
    candidates.extend(
        getattr(item, "estimator", None)
        for item in (getattr(model, "calibrated_classifiers_", None) or [])
    )
    for candidate in candidates:
        if candidate is None:
            continue
        candidate = getattr(candidate, 'estimator_', candidate)
        named = getattr(candidate, "named_steps", {})
        representation = named.get("bulkformer_representation")
        if representation is not None:
            return representation
    return None


# ---------- data structures ----------

@dataclass
class FoldRecipe:
    outer_fold: int
    selected_cols: Optional[List[str]]
    best_params: Dict[str, Any]
    fs_best_score: Optional[float] = None
    fs_scoring: Optional[str] = None

    def __getstate__(self):
        from omiclass.utils.artifacts import pack_provenance
        return pack_provenance(vars(self))

    def __setstate__(self, state):
        from omiclass.utils.artifacts import expand_provenance
        self.__dict__.update(expand_provenance(state))


@dataclass
class CVResult:
    oof_true: np.ndarray
    oof_pred: np.ndarray
    oof_proba: Optional[np.ndarray]
    per_fold_metrics: List[Dict[str, Any]]
    fold_recipes: List[FoldRecipe]
    classes: Optional[np.ndarray] = None

    def __getstate__(self):
        from omiclass.utils.artifacts import pack_provenance
        return pack_provenance(vars(self))

    def __setstate__(self, state):
        from omiclass.utils.artifacts import expand_provenance
        self.__dict__.update(expand_provenance(state))


# ---------- safe CV helpers ----------

def _safe_stratified_kfold(y: Union[pd.Series, np.ndarray], desired_splits: int, seed: int) -> Union[StratifiedKFold, int]:
    y = pd.Series(y)
    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        return 0
    min_count = int(counts.min())
    n_splits = max(2, min(int(desired_splits), min_count))
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))


def require_stratified_cv(y, desired_splits: int, seed: int, *, context: str):
    cv = _safe_stratified_kfold(y, desired_splits, seed)
    if int(desired_splits) < 2 or cv == 0:
        counts = pd.Series(y).value_counts().to_dict()
        raise CVError(
            f"{context} requires at least two classes, two folds and two samples per class; "
            f"requested_splits={desired_splits}, training_class_counts={counts}. "
            "No in-sample predictions or uncalibrated fallback will be used."
        )
    return cv


def _partition_fit_kwargs(fit_kwargs, indices):
    values = dict(fit_kwargs or {})
    for key in values:
        if key.endswith("sample_weight"):
            values[key] = np.asarray(values[key])[indices]
    return values


def _normalize_proba_rows(p: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, eps, 1.0 - eps)
    s = p.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return p / s


def _align_proba_to_canonical(
    proba: np.ndarray,
    fitted_classes: Sequence[Any],
    canonical_classes: Sequence[Any],
) -> np.ndarray:
    fitted_classes = list(fitted_classes)
    canonical_classes = list(canonical_classes)
    out = np.zeros((proba.shape[0], len(canonical_classes)), dtype=float)
    for j, cls in enumerate(canonical_classes):
        if cls in fitted_classes:
            src = fitted_classes.index(cls)
            out[:, j] = proba[:, src]
    return out


def _safe_prob_metrics(y_true: np.ndarray, proba_aligned: Optional[np.ndarray], classes: np.ndarray) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"logloss": None, "brier": None, "auroc_macro": None, "auprc_macro": None}
    if proba_aligned is None:
        return out

    y_true = np.asarray(y_true)
    p = np.asarray(proba_aligned, dtype=float)

    if p.ndim != 2 or p.shape[0] != y_true.shape[0] or p.shape[1] != len(classes):
        return out

    p = _normalize_proba_rows(p)

    try:
        out["logloss"] = float(log_loss(y_true, p, labels=list(classes)))
    except Exception:
        out["logloss"] = None

    try:
        if p.shape[1] == 2:
            pos_prob = p[:, 1]
            y01 = (y_true == classes[1]).astype(float)
            out["brier"] = float(np.mean((pos_prob - y01) ** 2))
    except Exception:
        out["brier"] = None

    try:
        if len(np.unique(y_true)) < 2:
            return out

        if p.shape[1] == 2:
            pos_prob = p[:, 1]
            out["auroc_macro"] = float(roc_auc_score(y_true, pos_prob))
            out["auprc_macro"] = float(average_precision_score((y_true == classes[1]).astype(int), pos_prob))
        else:
            out["auroc_macro"] = float(roc_auc_score(y_true, p, multi_class="ovr", average="macro"))
            Y = (y_true[:, None] == classes[None, :]).astype(int)
            out["auprc_macro"] = float(average_precision_score(Y, p, average="macro"))
    except Exception:
        out["auroc_macro"] = None
        out["auprc_macro"] = None

    return out

# ---------- feature selection ----------

def _seeded_ranking(estimator):
    from numbers import Integral
    # A mutable or global RNG would advance when fitting. A cache hit or a
    # skipped fraction must not silently remove that state transition.
    return all(isinstance(v,Integral) for k,v in estimator.get_params(deep=True).items()
               if k.split('__')[-1] in {'random_state','random_seed'})

def _feature_rank_by_importance(
    model_builder: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    tuned_params: Dict[str, Any],
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    reduce_sampler_pipelines: bool = True,
    fit_kwargs: Optional[Dict[str, Any]] = None,
) -> Optional[np.ndarray]:
    # A ranking belongs to this exact training population/transformation and
    # effective estimator. In particular, never substitute an outer-fit rank
    # for an inner/calibration-fit rank.
    estimator = model_builder()
    from sklearn.base import clone
    effective=clone(estimator)
    if tuned_params:
        try:effective.set_params(**tuned_params)
        except (ValueError,TypeError):
            return _feature_rank_uncached(model_builder,X,y,tuned_params,inner_splits,
                reduce_sampler_pipelines=reduce_sampler_pipelines,fit_kwargs=fit_kwargs)
    if not _seeded_ranking(effective):
        return _feature_rank_uncached(model_builder,X,y,tuned_params,inner_splits,
            reduce_sampler_pipelines=reduce_sampler_pipelines,fit_kwargs=fit_kwargs)
    payload = (scientific(estimator, X.index), X, y, tuned_params, inner_splits,
               bool(reduce_sampler_pipelines), fit_kwargs)
    return Store('importance-rankings').compute(payload, lambda: _feature_rank_uncached(
        model_builder, X, y, tuned_params, inner_splits,
        reduce_sampler_pipelines=reduce_sampler_pipelines, fit_kwargs=fit_kwargs))


def _feature_rank_uncached(model_builder, X, y, tuned_params, inner_splits,
                          reduce_sampler_pipelines=True, fit_kwargs=None):
    # Rank features using mean feature_importances_ across inner folds (fold-train only).
    imps: List[np.ndarray] = []
    for tr_idx, _va_idx in inner_splits:
        Xtr = X.iloc[tr_idx]
        ytr = y.iloc[tr_idx]

        est = model_builder()
        if inside_parallel():
            est = serial_estimator(est)
        named_steps = getattr(est, "named_steps", {})
        sampler = named_steps.get("sampler")
        if (
            not reduce_sampler_pipelines
            and sampler is not None
            and hasattr(sampler, "fit_resample")
        ):
            # Historical compatibility: the old implementation did not look
            # through imbalanced-learn pipelines for feature_importances_.
            return None
        if tuned_params:
            try:
                est.set_params(**tuned_params)
            except Exception:
                return None

        from omiclass.train.measurements import estimator_fit
        with estimator_fit('ranking'):
            est.fit(Xtr, ytr, **_partition_fit_kwargs(fit_kwargs, tr_idx))

        importance_estimator = est
        # Walk through sklearn/imblearn pipelines to the fitted classifier.
        while not hasattr(importance_estimator, "feature_importances_"):
            named_steps = getattr(importance_estimator, "named_steps", None)
            if not named_steps:
                break
            importance_estimator = list(named_steps.values())[-1]
        if not hasattr(importance_estimator, "feature_importances_"):
            return None
        imp = np.asarray(importance_estimator.feature_importances_, dtype=float)
        if imp.shape[0] != X.shape[1]:
            return None
        imps.append(imp)

    if not imps:
        return None

    mean_imp = np.mean(imps, axis=0)
    ranked_idx = np.argsort(-mean_imp, kind="mergesort")
    return ranked_idx


def equivalent_fractions(prototype, fractions, X, y, splits, feature_cfg):
    """Prove equality in every search/refit/calibration input schema.

    Ranking fits do not use subset_fraction. Their output ordering is therefore
    identical for identical estimator parameters. Equal k in every relevant
    schema proves identical ordered subsets for every adaptive proposal. The
    first configured fraction is kept, matching the strict '>' winner rule.
    Restrict eager schema discovery to cached native DE, where it will be reused.
    """
    from sklearn.base import clone
    from omiclass.train.execution import emit
    if not _seeded_ranking(prototype):
        return list(map(float,fractions))
    prep = prototype.preprocessor
    bound = X.shape[1]
    scopes = 'all_possible_feature_widths'
    if (prep is not None and getattr(prep, 'de', False)
            and prep.cfg.de.geneset_selection and prototype.selector is None):
        # select_marker_genes always deduplicates/truncates to target K. This
        # upper bound holds for every inner, calibration and final training
        # population, including partitions not fitted yet. No eager DE fits.
        from omiclass.de.gene_selection import compute_target_gene_count
        gs = prep.cfg.de_gene_selection
        bound = min(bound, compute_target_gene_count(n_classes=len(pd.unique(y)),
            min_genes=gs.min_genes, max_genes_per_class=gs.max_genes_per_class,
            max_genes=gs.max_genes))
        scopes = dict(proof='DE selector output is at most target K for every subfit',
                      target_k=bound, classes=len(pd.unique(y)), settings=scientific(gs))
    widths = range(1, bound + 1)
    representatives, signatures, aliases = [], {}, []
    widths = list(widths)
    for fraction in fractions:
        cfg = feature_cfg.model_copy(update={'subset_fracs': [float(fraction)]})
        signature = tuple(_candidate_feature_sizes(cfg, n)[0] for n in widths)
        if signature not in signatures:
            signatures[signature] = float(fraction)
            representatives.append(float(fraction))
        else:
            aliases.append(dict(fraction=float(fraction), representative=signatures[signature]))
    if aliases:
        proof = dict(fractions=list(map(float, fractions)), representatives=representatives,
                     aliases=aliases, widths=widths, scopes=scopes,
                     rule='first_configured_fraction_on_equal_score')
        Store('feature-fraction-equivalence').compute((scientific(prototype, X.index), X, y,
                    splits, scientific(feature_cfg), proof), lambda: proof)
        emit('feature_fraction_aliases', aliases=aliases, scopes=len(widths))
    return representatives


def _candidate_feature_sizes(feature_cfg: Any, n_features_total: int) -> List[int]:
    subset_fracs = list(getattr(feature_cfg, "subset_fracs", [0.1, 0.2, 0.3]))
    min_features = int(getattr(feature_cfg, "min_features", 10))
    max_features_cfg = getattr(feature_cfg, "max_features", None)
    max_features = int(max_features_cfg) if max_features_cfg is not None else n_features_total

    sizes = set()
    for frac in subset_fracs:
        try:
            f = float(frac)
        except Exception:
            continue
        if f <= 0:
            continue
        k = int(round(f * n_features_total))
        k = max(min_features, min(k, max_features))
        if 1 <= k <= n_features_total:
            sizes.add(k)

    out = sorted(sizes)
    if not out:
        out = [min(n_features_total, max(min_features, 1))]
    return out

# ---------- inner selection ----------

def inner_select_recipe(
    *,
    model_builder: Callable[[], Any],
    Xtr: pd.DataFrame,
    ytr: pd.Series,
    tune_space: Dict[str, Any],
    tune_iter: int,
    tune_scoring: str,
    tune_inner_cv: int,
    seed: int,
    n_jobs: int,
    feature_cfg: Any,
    fit_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[List[str]], Dict[str, Any], Optional[float], Optional[str]]:
    inner_cv = _safe_stratified_kfold(ytr, desired_splits=int(tune_inner_cv), seed=int(seed))
    if inner_cv == 0 or int(tune_iter) <= 0:
        return None, {}, None, None

    splits = list(inner_cv.split(Xtr, ytr))

    fs_enabled = bool(getattr(feature_cfg, "enabled", False)) if feature_cfg is not None else False
    from omiclass.train.scoped import PartitionClassifier
    prototype = model_builder()
    if isinstance(prototype, PartitionClassifier) and getattr(prototype, 'selector', None) is not None:
        # Each search clone fits preprocessing, ranking and the downstream model
        # on its own inner training rows. Never materialize an outer-fit ranking.
        from sklearn.model_selection import GridSearchCV
        from omiclass.features.tree_importance import candidate_sizes
        sizes = (candidate_sizes(prototype.selector.top_k_candidates, Xtr.shape[1])
                 if fs_enabled else [prototype.selector.top_k])
        best_score, best_params = -np.inf, {}
        for size in sizes:
            base = model_builder().set_params(selector__top_k=size)
            if tune_space:
                search = BayesSearchCV(base, tune_space, n_iter=int(tune_iter),
                    scoring='f1_macro', cv=splits, n_jobs=jobs(n_jobs), random_state=int(seed),
                    refit=False, error_score='raise')
            else:
                search = GridSearchCV(base, {}, scoring='f1_macro', cv=splits,
                    n_jobs=jobs(n_jobs), refit=False, error_score='raise')
            (fit_search(search, Xtr, ytr, **(fit_kwargs or {})) if isinstance(search, BayesSearchCV)
             else fit_grid(search, Xtr, ytr, **(fit_kwargs or {})))
            if float(search.best_score_) > best_score:
                best_score = float(search.best_score_)
                best_params = dict(search.best_params_, selector__top_k=size)
        return None, best_params, best_score, 'f1_macro'
    if fs_enabled and isinstance(model_builder(), PartitionClassifier):
        # Keep the same fraction candidates/search spaces, but fit each ranking
        # using only the training rows provided by that particular inner fit.
        best_score, best_params = -np.inf, {}
        fractions = [f for f in feature_cfg.subset_fracs if float(f) > 0] or [1.0]
        rank_settings = dict(rank_space={key.removeprefix('estimator__'): value for key, value in tune_space.items()},
                             rank_iterations=max(5, min(10, int(tune_iter))), scoring=tune_scoring)
        if not any(k.split('__')[-1] in {'random_state','random_seed'} for k in tune_space):
            fractions = equivalent_fractions(prototype, fractions, Xtr, ytr, splits, feature_cfg)
        for fraction in fractions:
            base = model_builder().set_params(subset_fraction=float(fraction), **rank_settings)
            search = BayesSearchCV(base, tune_space, n_iter=int(tune_iter), scoring=tune_scoring,
                cv=splits, n_jobs=jobs(n_jobs), random_state=int(seed), refit=False, error_score='raise')
            fit_search(search, Xtr, ytr, **(fit_kwargs or {}))
            if float(search.best_score_) > best_score:
                best_score = float(search.best_score_)
                best_params = dict(search.best_params_, subset_fraction=float(fraction), **rank_settings)
        return None, best_params, best_score, tune_scoring
    if not fs_enabled:
        # Tune directly on all features
        base = model_builder()
        search = BayesSearchCV(
            estimator=base,
            search_spaces=tune_space,
            n_iter=int(tune_iter),
            scoring=tune_scoring,
            cv=splits,
            n_jobs=jobs(n_jobs),
            random_state=int(seed),
            refit=False,
            verbose=0,
            error_score="raise",
        )
        fit_search(search, Xtr, ytr, **(fit_kwargs or {}))
        return None, dict(search.best_params_ or {}), float(search.best_score_), tune_scoring

    n_total = Xtr.shape[1]
    candidate_sizes = _candidate_feature_sizes(feature_cfg, n_total)

    base0 = model_builder()
    search0 = BayesSearchCV(
        estimator=base0,
        search_spaces=tune_space,
        n_iter=max(5, min(10, int(tune_iter))), 
        scoring=tune_scoring,
        cv=splits,
        n_jobs=jobs(n_jobs),
        random_state=int(seed),
        refit=False,
        verbose=0,
        error_score="raise",
    )
    fit_search(search0, Xtr, ytr, **(fit_kwargs or {}))
    tuned_for_rank = dict(search0.best_params_ or {})

    ranked_idx = _feature_rank_by_importance(
        model_builder,
        Xtr,
        ytr,
        tuned_for_rank,
        splits,
        reduce_sampler_pipelines=bool(
            getattr(feature_cfg, "reduce_sampler_pipelines", True)
        ),
        fit_kwargs=fit_kwargs,
    )
    if ranked_idx is None:
        # If no importances exist, fallback: tune on all features
        base = model_builder()
        search = BayesSearchCV(
            estimator=base,
            search_spaces=tune_space,
            n_iter=int(tune_iter),
            scoring=tune_scoring,
            cv=splits,
            n_jobs=jobs(n_jobs),
            random_state=int(seed),
            refit=False,
            verbose=0,
            error_score="raise",
        )
        fit_search(search, Xtr, ytr, **(fit_kwargs or {}))
        return None, dict(search.best_params_ or {}), float(search.best_score_), tune_scoring

    ranked_cols = Xtr.columns.to_numpy()[ranked_idx]

    best_score = -np.inf
    best_params: Dict[str, Any] = {}
    best_cols: Optional[List[str]] = None

    for k in candidate_sizes:
        cols_k = list(ranked_cols[:k])
        Xk = Xtr[cols_k]

        base = model_builder()
        search = BayesSearchCV(
            estimator=base,
            search_spaces=tune_space,
            n_iter=int(tune_iter),
            scoring=tune_scoring,
            cv=splits,
            n_jobs=jobs(n_jobs),
            random_state=int(seed),
            refit=False,
            verbose=0,
            error_score="raise",
        )
        fit_search(search, Xk, ytr, **(fit_kwargs or {}))

        score_k = float(search.best_score_)
        if score_k > best_score:
            best_score = score_k
            best_params = dict(search.best_params_ or {})
            best_cols = cols_k

    return best_cols, best_params, float(best_score), tune_scoring

# ---------- fold fit + optional calibration ----------

def fit_fold_model(
    *,
    model_builder: Callable[[], Any],
    Xtr_used: pd.DataFrame,
    ytr: pd.Series,
    best_params: Dict[str, Any],
    fit_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    est = model_builder()
    if inside_parallel():
        est = serial_estimator(est)
    if best_params:
        est.set_params(**best_params)
    est.fit(Xtr_used, ytr, **(fit_kwargs or {}))
    return est


@phased
def calibrate_within_training(
    *,
    fitted_or_builder: Any,
    Xtr_used: pd.DataFrame,
    ytr: pd.Series,
    method: str,
    cv: int,
    seed: int,
    use_prefit: bool = False,
    ensemble: bool = False,
    fit_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    if use_prefit:
        cal = CalibratedClassifierCV(fitted_or_builder, method=str(method), cv="prefit")
        cal.fit(Xtr_used, ytr, **(fit_kwargs or {}))
        return cal

    inner = require_stratified_cv(ytr, int(cv), int(seed), context="Calibration")
    requested = max([int(v) for k, v in fitted_or_builder.get_params(deep=True).items()
                     if k.split('__')[-1] == 'n_jobs' and isinstance(v, int)] or [1])
    if owner() and not inside_parallel():
        import os
        requested=int(os.environ['OMICLASS_POOL_MAX_CPUS'])
    capacity = jobs(requested)
    budget = min(capacity, inner.get_n_splits())
    if budget > 1 or inside_parallel():
        fitted_or_builder = allocate_estimator(fitted_or_builder, max(1, capacity // budget))
    cal = CalibratedClassifierCV(
        fitted_or_builder, method=str(method), cv=inner, ensemble=bool(ensemble),
        n_jobs=budget if budget > 1 else None
    )
    cal.fit(Xtr_used, ytr, **(fit_kwargs or {}))
    return cal

# ---------- overall CV engine ----------

@phased
def nested_oof_cv(
    *,
    model_builder: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    outer_splits: int,
    seed: int,
    tune_space: Dict[str, Any],
    tune_iter: int,
    tune_scoring: str,
    tune_inner_cv: int,
    n_jobs: int,
    feature_cfg: Any,
    eval_calibrated_in_cv: bool,
    calib_method: str,
    calib_cv: int,
    calibration_ensemble: bool = False,
    fit_kwargs: Optional[Dict[str, Any]] = None,
    pair_features: bool = False,
) -> CVResult:
    outer = require_stratified_cv(y, int(outer_splits), int(seed), context="OOF evaluation")

    canonical = np.array(sorted(pd.unique(y)))
    n = len(y)
    oof_pred = np.full(n, -1, dtype=int)
    oof_proba = np.full((n, len(canonical)), np.nan, dtype=float)

    per_fold_metrics: List[Dict[str, Any]] = []
    fold_recipes: List[FoldRecipe] = []

    partitions = list(enumerate(outer.split(X, y), start=1))
    budget = jobs(n_jobs)
    inherited_context = current_context()
    def execute_fold(fold_idx, tr_idx, va_idx):
        def calculate():
            Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
            ytr, yva = y.iloc[tr_idx], y.iloc[va_idx]
            fold_fit_kwargs = _partition_fit_kwargs(fit_kwargs, tr_idx)

            selected_cols, best_params, fs_best_score, fs_scoring = inner_select_recipe(
                model_builder=model_builder,
                Xtr=Xtr,
                ytr=ytr,
                tune_space=tune_space,
                tune_iter=int(tune_iter),
                tune_scoring=str(tune_scoring),
                tune_inner_cv=int(tune_inner_cv),
                seed=int(seed),
                n_jobs=int(n_jobs),
                feature_cfg=feature_cfg,
                fit_kwargs=fold_fit_kwargs,
            )

            if selected_cols is not None:
                Xtr_used = Xtr[selected_cols]
                Xva_used = Xva[selected_cols]
            else:
                Xtr_used = Xtr
                Xva_used = Xva

            if eval_calibrated_in_cv:
                base = model_builder()
                if best_params:
                    base.set_params(**best_params)
                model = calibrate_within_training(
                    fitted_or_builder=base,
                    Xtr_used=Xtr_used,
                    ytr=ytr,
                    method=calib_method,
                    cv=int(calib_cv),
                    seed=int(seed),
                    use_prefit=False,
                    ensemble=bool(calibration_ensemble),
                    fit_kwargs=fold_fit_kwargs,
                )
            else:
                model = fit_fold_model(
                    model_builder=model_builder,
                    Xtr_used=Xtr_used,
                    ytr=ytr,
                    best_params=best_params,
                    fit_kwargs=fold_fit_kwargs,
                )
            pred = model.predict(Xva_used)

            aligned = None
            prob_metrics = {"logloss": None, "brier": None, "auroc_macro": None, "auprc_macro": None}
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(Xva_used)
                fitted_classes = getattr(model, "classes_", canonical)
                aligned = _align_proba_to_canonical(np.asarray(proba), fitted_classes, canonical)
                prob_metrics = _safe_prob_metrics(yva.to_numpy(), aligned, canonical)

            m = {
                "fold": fold_idx,
                "f1_macro": float(f1_score(yva, pred, average="macro")),
                "accuracy": float(accuracy_score(yva, pred)),
                "n_features": int(Xtr_used.shape[1]),
                "selected_features": list(selected_cols) if selected_cols is not None else list(X.columns),
                "fs_best_score": fs_best_score,
                "fs_scoring": fs_scoring,
            }
            from omiclass.train.scoped import fitted_partitions
            partitions = fitted_partitions(model)
            if partitions:
                selected = list(dict.fromkeys(g for part in partitions for g in part.selected_features_))
                m.update(selected_features=selected, n_features=len(selected),
                         preprocessing_fit_ids=[part.fit_ids_ for part in partitions])
            from omiclass.features.tree_importance import fitted_tree_selectors
            tree_selectors = fitted_tree_selectors(model)
            if tree_selectors:
                m['marker_selection_method'] = 'tree_importance'
                m['tree_selection'] = [dict(member=i, **s.selection_artifact())
                                       for i, s in enumerate(tree_selectors)]
            if pair_features:
                from omiclass.features.pairs import fitted_pair_selectors
                selectors = fitted_pair_selectors(model)
                m["n_features"] = sum(len(s.selected_pairs_) for s in selectors)
                m["selected_features"] = [f"{a} > {b}" for s in selectors for a, b in s.selected_pairs_]
                m["pair_selection"] = [dict(member=i, **record) for i, s in enumerate(selectors)
                                       for record in s.selection_report_.to_dict("records")]
            representation = _bulkformer_representation_from_model(model)
            if representation is not None:
                m["bulkformer_reduction_strategy"] = representation.strategy
                m["bulkformer_input_dimensions"] = int(representation.n_features_in_)
                m["bulkformer_output_dimensions"] = int(representation.effective_n_features_)
                selector = getattr(representation, "selector_", None)
                if selector is not None:
                    m["bulkformer_selected_dimensions"] = list(selector.selected_features_)
                    m["bulkformer_close_pairs"] = list(selector.selected_close_pairs_)
            m.update(prob_metrics)
            m["selection_score"] = fold_selection_score(tune_scoring, model, Xva_used, yva, m)

            recipe = FoldRecipe(
                    outer_fold=fold_idx,
                    selected_cols=list(selected_cols) if selected_cols is not None else None,
                    best_params=dict(best_params or {}),
                    fs_best_score=fs_best_score,
                    fs_scoring=fs_scoring,
            )

            return pred, aligned, m, recipe
        payload = (scientific(model_builder(), X.index[tr_idx]), X.iloc[tr_idx], y.iloc[tr_idx],
                   X.iloc[va_idx], y.iloc[va_idx], tune_space, tune_iter, tune_scoring,
                   tune_inner_cv, seed, scientific(feature_cfg), eval_calibrated_in_cv,
                   calib_method, calib_cv, calibration_ensemble, fit_kwargs, pair_features, fold_idx)
        with scope(**dict(inherited_context, stage='outer_cv', outer_fold=fold_idx, outer_folds=len(partitions))):
            if budget > 1:
                with worker_region(max(1, budget // min(budget, len(partitions)))):
                    return Store('outer-folds', checkpoint=True).compute(payload, calculate)
            return Store('outer-folds', checkpoint=True).compute(payload, calculate)
    if budget > 1:
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend='loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=min(budget, len(partitions)))(
                delayed(execute_fold)(number, tr, va) for number, (tr, va) in partitions)
    else:
        results = [execute_fold(number, tr, va) for number, (tr, va) in partitions]
    for (_, (_, va)), (pred, aligned, metric, recipe) in zip(partitions, results):
        oof_pred[va] = pred
        if aligned is not None:
            oof_proba[va] = aligned
        per_fold_metrics.append(metric)
        fold_recipes.append(recipe)

    if not np.isfinite(oof_proba).any():
        oof_proba_out = None
    else:
        oof_proba_out = oof_proba

    return CVResult(
        oof_true=y.to_numpy(),
        oof_pred=oof_pred,
        oof_proba=oof_proba_out,
        per_fold_metrics=per_fold_metrics,
        fold_recipes=fold_recipes,
        classes=canonical,
    )
