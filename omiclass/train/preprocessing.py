"""Fitted state for existing preprocessing and limma marker selection."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from omiclass.utils.pipeline import maybe_log1p_expression


def load_training_counts(path, genes, train_ids):
    """Align independently supplied measured counts to training IDs only.

    No held-out count columns are required, inspected or fitted. The feature
    schema is fixed by measured assay availability before supervised selection.
    """
    from omiclass.utils.io import load_matrix
    counts = load_matrix(path)
    if set(genes) - set(counts.index) or set(train_ids) - set(counts.columns):
        raise ValueError('DE count source lacks required genes or training samples')
    counts = counts.loc[list(genes), list(train_ids)].copy()
    values = counts.to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values < 0).any()
            or (values % 1).any() or (values.sum(axis=0) <= 0).any()):
        raise ValueError('DE count source must contain finite nonnegative integer counts and nonempty training libraries')
    return counts


class TrainingPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, cfg, *, raw_expression=None, metadata=None, de=False,
                 covariates=None, already_logged=False, cptac=False, reference=False,
                 work_dir=None):
        self.cfg = cfg
        self.raw_expression = raw_expression
        self.metadata = metadata
        self.de = de
        self.covariates = covariates
        self.already_logged = already_logged
        self.cptac = cptac
        self.reference = reference
        self.work_dir = work_dir

    def __sklearn_clone__(self):
        # Fit reads these immutable inputs through local selections/copies.
        # sklearn's default clone would copy the entire cohort for every trial.
        values = self.get_params(deep=False).copy()
        values['cfg'] = self.cfg.model_copy(deep=True)
        return type(self)(**values)

    def __getstate__(self):
        state = self.__dict__.copy()
        # Unfitted clones need their inputs when transported to a CV process.
        # Fitted deployment transforms retain only learned state.
        if hasattr(self, 'fit_ids_'):
            state['raw_expression'] = None
            state['metadata'] = None
        return state

    def _cptac_fit(self, X):
        cfg = self.cfg.cptac_ms_preprocessing
        self.cptac_columns_ = list(X.columns if cfg.max_missing_fraction is None else
                                   X.columns[X.isna().mean() <= cfg.max_missing_fraction])
        values = X.loc[:, self.cptac_columns_]
        finite = values.to_numpy()[np.isfinite(values.to_numpy())]
        minimum = float(finite.min()) if finite.size else 1.0
        self.offset_ = abs(minimum) + cfg.pseudocount if minimum <= 0 else 0.0
        if cfg.log2_transform:
            values = np.log2(values + self.offset_)
        self.medians_ = values.median()
        return self._cptac_transform(X)

    def _cptac_transform(self, X):
        cfg = self.cfg.cptac_ms_preprocessing
        values = X.loc[:, self.cptac_columns_].copy()
        if cfg.log2_transform:
            if ((values + self.offset_) <= 0).any().any():
                raise ValueError('Prediction values are incompatible with the fitted CPTAC log2 offset')
            with np.errstate(invalid='ignore', divide='ignore'):
                values = np.log2(values + self.offset_)
        if cfg.imputation == 'median_by_feature':
            values = values.fillna(self.medians_)
        return values

    def fit(self, X, y=None):
        from omiclass.train.execution import Store, scientific, scope
        def calculate():
            self._fit_uncached(X, y)
            return {k: v for k, v in vars(self).items() if k.endswith('_')}
        store = Store('preprocessing')
        if not store.enabled:
            return self._fit_uncached(X, y)
        with scope(stage='preprocessing', samples=len(X), de=bool(self.de)):
            def historical():
                from omiclass_runtime.recovery import scientific as old_scientific
                return (old_scientific(self,X.index),X,y)
            state = store.compute((scientific(self, X.index), X, y), calculate,legacy=historical)
        self.__dict__.update(state)
        return self

    def _fit_uncached(self, X, y=None):
        if not isinstance(X, pd.DataFrame) or not X.index.is_unique:
            raise ValueError('Preprocessing requires a DataFrame with unique sample IDs')
        self.fit_ids_ = X.index.tolist()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        current = X.copy()
        self.reference_ = None
        if self.reference:
            from omiclass.batch.reference_pipeline import make_reference
            self.reference_ = make_reference(self.cfg)
            columns = list(dict.fromkeys([self.cfg.project.cluster_column] + (self.cfg.batch_correction.design_columns or [])))
            meta = self.metadata.loc[X.index].copy() if self.metadata is not None else pd.DataFrame(index=X.index)
            names = self.cfg.project.classes_names
            if meta.attrs.get('outcome_numeric'):
                values = meta.attrs.get('outcome_values', {})
                meta[self.cfg.project.cluster_column] = [values.get(int(v), v) for v in y]
            else:
                meta[self.cfg.project.cluster_column] = [names[int(v)] for v in y] if names else np.asarray(y)
            self.reference_.fit(current.T, meta.loc[:, columns] if self.cfg.batch_correction.algorithm != 'frozen_quantile' else None)
            current = self.reference_.transform(current.T).T
        if self.cptac:
            current = self._cptac_fit(current)
        current_t, self.did_log_, self.log_reason_ = maybe_log1p_expression(
            current.T, enabled=self.cfg.runtime.log_transform,
            already_normalized_or_logged=self.already_logged or self.reference or
                (self.cptac and self.cfg.cptac_ms_preprocessing.log2_transform))
        current = current_t.T
        self.selected_features_ = current.columns[current.nunique(dropna=False).gt(1)].tolist()
        self.de_fit_ids_ = []
        if self.de:
            if self.raw_expression is None:
                raise ValueError('DE requires fit-time raw expression')
            from omiclass.de.limma_voom_runner import LimmaVoomRunner
            from omiclass.utils.io import encode_meta_matrix
            # Construct outcome values solely from this fit call, never metadata outcomes.
            meta = self.metadata.loc[X.index].copy() if self.metadata is not None else pd.DataFrame(index=X.index)
            meta = encode_meta_matrix(meta)
            meta['cluster'] = np.asarray(y)
            raw = self.raw_expression.loc[:, X.index]
            if self.cfg.project.modality == 'cptac_ms':
                from omiclass.data.processor import DataProcessor
                raw, _ = DataProcessor(self.cfg).preprocess_cptac_ms(raw)
            root = Path(self.work_dir) if self.work_dir else None
            if root is not None:
                root.mkdir(parents=True, exist_ok=True)
            from omiclass.utils.scratch import fitting_directory
            with fitting_directory(prefix='de-fit-', fallback=root) as directory:
                runner = LimmaVoomRunner(self.cfg.de, self.cfg)
                common = dict(meta_df=meta, output_dir=directory, design_col='cluster',
                    covariates=self.covariates, surface_markers=self.cfg.surface_markers.enabled,
                    min_count=self.cfg.de.min_count if self.cfg.de.min_count is not None else 10,
                    min_samples_frac=self.cfg.de.min_samples_frac,
                    report=False)
                if self.cfg.project.modality == 'cptac_ms':
                    result = runner.run_limma(expr_df=raw, **common)
                else:
                    result = runner.run_limma_voom(raw_counts_df=raw, **common)
            selected = result.get('selected_features', result.get('selected_genes', []))
            self.selected_features_ = [g for g in selected if g in self.selected_features_]
            self.de_fit_ids_ = X.index.tolist()
        if not self.selected_features_:
            raise ValueError('No usable features remain in this training partition')
        return self

    def transform(self, X):
        # Full reference/CPTAC transformations require their fitted input schemas.
        required = (list(self.feature_names_in_) if self.reference else
                    self.cptac_columns_ if self.cptac else self.selected_features_)
        missing = set(required) - set(X.columns)
        if missing:
            raise ValueError(f'Prediction lacks fitted preprocessing features: {sorted(missing)[:5]}')
        current = X.loc[:, required].copy()
        if self.reference_ is not None:
            current = self.reference_.transform(current.T).T
        if self.cptac:
            current = self._cptac_transform(current)
        if self.did_log_:
            if (current <= -1).any().any():
                raise ValueError('Prediction values are incompatible with the fitted log1p transform')
            current = np.log1p(current)
        current = current.loc[:, self.selected_features_]
        # Retain the existing core finite-value cleaning after fitted transforms.
        return current.replace([np.inf, -np.inf], np.nan).fillna(0.0)
