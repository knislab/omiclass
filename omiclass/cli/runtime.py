# omiclass/cli/runtime.py
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Literal, List
import json
from omiclass.config.schema import Config
from omiclass.utils.clean_and_pred import has_leaderboard
from omiclass.features.embedding_backend import embedding_enabled



Mode = Literal["full", "train-only", "de-train", "batch-train", "clean_and_predict"]
InputMode = Literal["raw_counts", "batch_correction", "ready_for_training"]

@dataclass
class RuntimeOptions:
    mode: Mode = "full"
    input_mode: InputMode = "ready_for_training"

    # core data
    expression_path: Optional[Path] = None    # used for batch_corrected / ready_for_training
    counts_path: Optional[Path] = None        # used for raw_counts
    meta_path: Optional[Path] = None                 # labels
    gene_path: Optional[Path] = None          # optional gene list for DataProcessor
    surface_markers: bool = False

    # modules toggles
    run_batch: Optional[bool] = None
    run_de: Optional[bool] = None
    run_geneset_opt: Optional[bool] = None
    run_training: Optional[bool] = None
    run_prediction: Optional[bool] = None

    # split
    reuse_split: bool = False
    split_json: Optional[Path] = None


def create_runtime_options_from_path_conf_kwargs(
    cfg: Config,
    expression_path: Path,
    kwargs: dict,
) -> RuntimeOptions:
    """
    Helper to create RuntimeOptions from CLI-like arguments.
    """
    kwargs = dict(kwargs)
    for key in ('raw_count', 'reuse_split', 'run_de', 'run_batch', 'run_geneset_opt', 'run_prediction', 'surface_markers'):
        if key in kwargs and isinstance(kwargs[key], str):
            value = kwargs[key].strip().lower()
            if value not in {'true', 'false', '1', '0'}:
                raise ValueError(f'{key} must be a boolean')
            kwargs[key] = value in {'true', '1'}
    is_geneset = cfg.project.geneset_path is not None or kwargs.get('gene_path') is not None
    saved_scope = Path(cfg.project.out_dir) / 'preprocessing/scoped.json'
    if has_leaderboard(cfg.project.out_dir) and saved_scope.is_file():
        expected_raw = json.loads(saved_scope.read_text()).get('input_mode') == 'raw_counts'
        if 'raw_count' in kwargs and kwargs['raw_count'] != expected_raw:
            raise ValueError('Prediction input scale differs from saved preprocessing input mode')
        kwargs['raw_count'] = expected_raw
    is_raw_count = kwargs.get("raw_count", False)
    run_de = kwargs.get('run_de', is_raw_count or not is_geneset)
    run_batch = kwargs.get('run_batch', (cfg.batch_correction.batch_column is not None)
        or (cfg.batch_correction.covariates_path is not None) or (cfg.batch_correction.n_pcs is not None))
    geneset_opt = kwargs.get("run_geneset_opt", False) or cfg.runtime.feature_selection.enabled is True
    run_prediction = kwargs.get("run_prediction", False) or (cfg.runtime.survival_prediction.enabled is True)
    is_split = bool(kwargs.get("reuse_split", False))
    project_out_dir = Path(cfg.project.out_dir)
    embeddings_enabled = embedding_enabled(cfg)

    if cfg.marker_selection.method == 'tree_importance':
        if kwargs.get('run_de'):
            raise ValueError('tree_importance is independent of DE; run_de must be false')
        if kwargs.get('gene_path') or kwargs.get('geneset_path'):
            raise ValueError('tree_importance requires expression without a preselected geneset')
        run_de = False

    if cfg.marker_selection.method == "pairs":
        if is_raw_count:
            raise ValueError("pairs requires consistently normalized expression, e.g. TPM; normalize counts independently per sample first")
        if kwargs.get("gene_path") or kwargs.get("geneset_path") or kwargs.get("surface_markers"):
            raise ValueError("pairs requires the full expression gene universe, without DE preselection")
        return RuntimeOptions(
            mode="clean_and_predict" if has_leaderboard(project_out_dir) else "train-only",
            input_mode="ready_for_training", expression_path=expression_path,
            meta_path=cfg.project.meta_path, run_batch=False, run_de=False,
            run_training=True, run_prediction=run_prediction,
            reuse_split=bool(kwargs.get("reuse_split", False)), split_json=kwargs.get("split_json"),
        )

    if cfg.batch_correction.algorithm in {"frozen_quantile", "reference_ruv", "fsva_exact"}:
        if cfg.marker_selection.method == 'de' and cfg.classification.active and kwargs.get('run_de'):
            raise ValueError("Within-pipeline DE with frozen references is unsupported")
        if is_raw_count:
            raise ValueError("Frozen reference preprocessing requires TPM or log1p(TPM) input")
        return RuntimeOptions(
            mode="clean_and_predict" if has_leaderboard(project_out_dir) else "batch-train",
            input_mode="batch_correction", expression_path=expression_path,
            meta_path=cfg.project.meta_path, run_batch=True, run_de=False,
            gene_path=kwargs.get("gene_path") or cfg.project.geneset_path,
            surface_markers=kwargs.get("surface_markers", False) or cfg.surface_markers.enabled,
            run_training=True, run_prediction=run_prediction,
            reuse_split=bool(kwargs.get("reuse_split", False)),
            split_json=kwargs.get("split_json"),
        )
    if cfg.batch_correction.algorithm == "none":
        run_batch = False

    if embeddings_enabled:
        mode = "clean_and_predict" if has_leaderboard(project_out_dir) else "train-only"
        input_mode = "raw_counts"
        run_de = False
        run_batch = False
    elif has_leaderboard(project_out_dir):
        mode= "clean_and_predict"
        if is_raw_count:
            input_mode= "raw_counts"
        else:
            input_mode = "batch_correction"
    elif run_de and cfg.de.training_counts_path is not None:
        if is_raw_count:
            raise ValueError('Separate DE training counts require explicitly normalized classifier expression (raw_count=False)')
        mode = 'full' if run_batch else 'de-train'
        input_mode = 'batch_correction' if run_batch else 'ready_for_training'
    elif run_de and run_batch:
        mode = "full"
        input_mode = "raw_counts"
    elif run_de and not run_batch:
        mode = "de-train"
        input_mode = "raw_counts"
    elif not run_de and run_batch:
        mode = "batch-train"
        input_mode = "batch_correction"
    else:
        mode = "train-only"
        # A raw-count request still needs the existing normalization step when
        # supervised DE and cohort correction are both disabled. Saved-run
        # replay above remains governed by its recorded input mode.
        input_mode = "raw_counts" if is_raw_count else "ready_for_training"
    if input_mode == "raw_counts":
        expr_path = None
        counts_path = expression_path
    else:
        expr_path = expression_path
        counts_path = None

    meta_path = kwargs.get("meta_path", None)
    if meta_path is None:
        meta_path = cfg.project.meta_path

    gene_path: Optional[Path] = None
    if is_geneset:
        gene_path = kwargs.get("gene_path", None)
        if gene_path is None:
            gene_path = cfg.project.geneset_path

    out = {
        "mode" : mode,
        "input_mode" : input_mode,
        "expression_path" : expr_path,
        "counts_path" : counts_path,
        "meta_path" : meta_path,
        "gene_path" : gene_path,
        "surface_markers" : False if embeddings_enabled else (kwargs.get("surface_markers", False) or cfg.surface_markers.enabled),
        "run_batch": run_batch,
        "run_de": run_de,
        "run_geneset_opt": geneset_opt,
        "run_training": True,
        "run_prediction": run_prediction,
        "reuse_split": is_split,
        "split_json": kwargs.get("split_json", None),
    }
    return RuntimeOptions(**out)
