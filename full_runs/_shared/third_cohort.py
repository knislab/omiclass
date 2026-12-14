"""Prediction-only third cohorts. Source fits stay independent and immutable.

Planning is read-only and does not load expression values, models or encoders.
Execution requires a certified source receipt and never calls a training API.
"""
import copy
import json
from functools import lru_cache
from pathlib import Path

from .common import HOME, REPO, identity, read, sha256, atomic

SEEDS = (11, 61, 73, 80, 89)
SOURCES = {'brca/scanb': ('brca/internal', 'brca/apollo'),
           'ibd/gse235236': ('ibd/internal', 'ibd/ibdmdb'),
           'ra/peac': ('ra/internal', 'ra/r4ra')}


def prediction_implementation():
    from omiclass.train.execution import source_identity
    source=Path(__file__).resolve().parents[1]
    return dict(package=source_identity(),
        runner_files={str(p.relative_to(source)):sha256(p) for p in
                      [Path(__file__),source/'model_worker.py',source/'third_cohort_runner.py']})


def target_spec(task, definition):
    if task == 'brca/scanb':
        root = Path(definition['expression']).parents[1] / 'brca_scanb' / 'processed'
        return dict(expression=str(root / 'tpm.csv'), metadata=str(root / 'metadata.csv'),
                    input_scale='tpm', label='label', classes=definition['classes'],
                    raw_classes=definition['raw_classes'], expected_samples=3052,
                    cohort='brca_scanb', counts=None, endpoint_verified=True)
    if task == 'ibd/gse235236':
        return dict(expression=definition['expression'], metadata=definition['metadata'],
                    holdout=definition['split']['holdout'], input_scale='counts',
                    label=definition['label'], classes=definition['classes'],
                    raw_classes=definition['raw_classes'], expected_samples=48,
                    cohort='GSE235236', counts=definition['expression'], endpoint_verified=True)
    root = Path(definition['metadata']).parents[1] / 'ra_peac' / 'processed'
    return dict(expression=str(root / 'expression.csv'), metadata=str(root / 'metadata.csv'),
                input_scale='counts', label='label', classes=definition['classes'],
                raw_classes=definition['raw_classes'], expected_samples=None,
                annotated_eligible_samples=81, cohort='ra_peac', counts=None,
                endpoint_verified=False,
                endpoint_blocker='Processed expression absent; pathotype scoring-threshold and visit equivalence '
                'between STRAP/R4RA and PEAC remains unverified. No endpoint/label recoding inferred.')


@lru_cache(maxsize=32)
def gene_ids(path, signature):
    import pandas as pd
    path = Path(path)
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        schema = pq.read_schema(path)
        index = json.loads(schema.metadata[b'pandas'])['index_columns'][0]
        return tuple(pq.read_table(path, columns=[index]).column(0).to_pylist())
    return tuple(pd.read_csv(path, usecols=[0], dtype=str).iloc[:, 0])


def genes(path):
    p = Path(path)
    if not p.is_file():
        return None
    st = p.stat()
    return gene_ids(str(p), (st.st_size, st.st_mtime_ns, st.st_ino))


def source_locator(plan, job, legacy_root=None):
    from omiclass_runtime.config import root
    base_root = root('results', HOME)
    base = Path(legacy_root) if legacy_root else HOME
    base = Path(legacy_root) if legacy_root else base_root
    relative = Path(plan['seed_root']).relative_to(base_root)
    return str(base / relative / job['lane'] / job['id'] / 'state.json')


def compatibility(source, job, target):
    reasons, pending = [], []
    if not target['endpoint_verified']:
        return 'pending_dependency', [target['endpoint_blocker']]
    if not Path(target['expression']).is_file():
        pending.append('Target expression missing: ' + target['expression'])
    if source['definition'].get('data_ready') is False:
        pending.append(source['definition'].get('blocked_reason', 'Source inputs missing'))
    if job.get('blocked_reason'):
        pending.append('Source configuration blocked: ' + job['blocked_reason'])
    source_genes = genes(source['definition']['expression'])
    target_genes = genes(target['expression'])
    missing = set(source_genes or ()) - set(target_genes or ())
    if job['kind'] == 'foundation' and job['model'].startswith('cellfm') and not target.get('counts'):
        reasons.append('Target measured raw counts unavailable; fitted CellFM count/view protocol cannot use TPM.')
    if job['condition'] in {'frozen_quantile', 'fsva_exact'} and missing:
        reasons.append(f'Target lacks {len(missing)} of {len(source_genes)} source reference genes; '
                       'fitted full reference schema cannot be intersected, imputed or refitted.')
    if job['condition'] == 'limma':
        bc = job['kwargs']['batch_correction']
        if source['definition']['label'] in (bc.get('design_columns') or []):
            reasons.append('Configured external correction would require target outcomes in its design.')
        if missing:
            reasons.append(f'External limma re-correction requires the original full source input plus target; '
                           f'{len(missing)} source genes are unmeasured on target. Intersecting changes its configured procedure.')
        import pandas as pd
        if Path(target['metadata']).is_file():
            meta=pd.read_csv(target['metadata'],nrows=0)
            required=bc.get('design_columns') or []
            absent=set(required)-set(meta.columns)
            if absent:
                reasons.append('Target lacks configured correction design variables: '+', '.join(sorted(absent)))
    if job['lane'] == 'cpu' and job['condition'] == 'none' and missing:
        pending.append(f'Load fitted feature selections and passthrough: {len(missing)} source genes unmeasured; '
                       'only models whose required learned inputs are measured can predict.')
    if target['classes'] != source['definition']['classes']:
        reasons.append('Source and target canonical endpoints/class order differ.')
    return ('incompatible', reasons) if reasons else ('pending_dependency', pending + ['Certified final source model required'])


def build_prediction_plan(task, seed, n_jobs, *, settings=None, run_tag=None, legacy_root=None, source_run_tag=None):
    from .catalogue import registry,validate_schema
    from model_runner import build_plan
    data, _ = registry(settings)
    target = target_spec(task, data['tasks'][task])
    jobs = []
    implementation=prediction_implementation()
    from omiclass_runtime.config import root as configured_root
    root = configured_root('results', HOME) / task / 'predictions_v1'
    if run_tag:
        if not run_tag.replace('-', '').replace('_', '').isalnum():
            raise ValueError('Invalid prediction run tag')
        root /= run_tag
    root /= f'seed_{seed}'
    source_tag=run_tag if source_run_tag is None else (None if source_run_tag=='default' else source_run_tag)
    for source_key in SOURCES[task]:
        source = build_plan(source_key, seed, n_jobs, settings=settings,run_tag=source_tag)
        # Enumerate the effective GPU entrypoint configuration even when this
        # graph is requested from its CPU entrypoint or a catalogue tool.
        if Path(source['definition']['metadata']).is_file():
            from tools.dataset_labels import repair_plan
            source=repair_plan(source)
        for original in source['jobs']:
            candidate_incompatibilities={}
            effective=dict(configuration=validate_schema(original).model_dump(mode='json'),
                api_options={k:v for k,v in original['kwargs'].items() if k in
                             {'raw_count','run_de','run_batch','reuse_split','split_json'}},
                expression=original['expression'])
            status, reasons = compatibility(source, original, target)
            receipt = source_locator(source, original, legacy_root)
            artifact = read(receipt) if Path(receipt).is_file() else {}
            if artifact.get('status') == 'complete' and status != 'incompatible':
                reasons = [r for r in reasons if r != 'Certified final source model required']
                # New exports publish an inference schema without requiring
                # model unpickling during catalogue enumeration.
                result_path=Path(artifact['attempt'])/'worker_result.json'
                if original['lane']=='cpu' and result_path.is_file():
                    run=Path(read(result_path)['out_dir']);certificate=run/'export_verification.json'
                    if certificate.is_file():
                        from omiclass.utils.artifacts import expand_provenance
                        cert=expand_provenance(read(certificate));measured=set(genes(target['expression']) or ())
                        absent={name:len(set(row.get('required_features',[]))-measured) for name,row in cert.items()}
                        # Actual execution checks every loaded estimator again.
                        reasons=[r for r in reasons if not r.startswith('Load fitted feature selections')]
                        if absent and all(v>0 for v in absent.values()):
                            status='incompatible';reasons=['All saved source candidates lack required measured genes: '+str(absent)]
                        elif any(v>0 for v in absent.values()):
                            candidate_incompatibilities={k:v for k,v in absent.items() if v>0}
                if not reasons:
                    status = 'planned_prediction'
            job_id = source_key.replace('/', '_') + '__' + original['id']
            jobs.append(dict(id=job_id, lane=original['lane'], kind='prediction', seed=seed,
                source_workflow=source_key, source_configuration=original['id'],
                source_run_tag=source_tag,
                source_job=original, source_definition=source['definition'],
                source_receipt=receipt, source_configuration_id=identity(effective),
                source_read_root=str(Path(legacy_root) if legacy_root else configured_root('results', HOME)),
                source_plan_identity=source['identity'], target=target,
                prediction_implementation=implementation,
                full_pipeline_configuration=effective,
                status=status, reasons=reasons, required_source_fingerprint=artifact.get('fingerprint'),
                candidate_incompatibilities=candidate_incompatibilities,
                output=str(root / original['lane'] / job_id),
                training=False, tuning=False, marker_selection=False,
                evaluate_all_saved_candidates=True, preserve_source_selected_model=True))
    return dict(schema_version=2, task=task, seed=seed, mode='prediction_only', target=target,
                seed_root=str(root), jobs=jobs,
                expected={lane: [j['id'] for j in jobs if j['lane'] == lane] for lane in ('cpu','gpu')},
                identity=identity(dict(task=task, seed=seed, jobs=jobs)),
                cache_policy='Immutable raw embeddings/corrections shared only by compatible input/schema/seed; '
                             'fitted source models stay independent. Target outcomes only score predictions.')


def verified_source(job):
    """Fail closed on stale, incomplete, ambiguous or changed source artifacts."""
    from .verification import verify_receipt
    receipt = read(job['source_receipt'])
    expected = job.get('required_source_fingerprint')
    if not expected or expected != receipt.get('fingerprint'):
        raise ValueError('Replan against the completed source receipt before prediction')
    valid, reason = verify_receipt(receipt, expected, read_only_root=job['source_read_root'])
    if not valid:
        raise ValueError('Source completion verification failed: ' + str(reason))
    run = Path(read(Path(receipt['attempt']) / 'worker_result.json')['out_dir'])
    from omiclass.config.schema import Config
    import yaml
    cfg = Config(**yaml.safe_load((run / 'config.freeze.yaml').read_text()))
    if cfg.runtime.random_state != job['seed']:
        raise ValueError('Source model seed does not match prediction job')
    from .catalogue import validate_schema
    from omiclass.train.execution import scientific
    planned = validate_schema(job['source_job'])
    if scientific(cfg) != scientific(planned):
        raise ValueError('Source frozen settings differ from the enumerated pipeline; explicit compatibility proof required')
    spec = read(run / ('foundation.json' if job['source_job']['kind']=='foundation' else 'classification.json'))
    models = {k: run / v for k, v in spec['models'].items()}
    if not models or spec['selected_model'] not in models:
        raise ValueError('Missing fitted source candidates or source-selected model')
    return run, cfg, spec, models


def source_prepared_inputs(job):
    """Validate the actual prepared source population used by external replay."""
    seed=Path(job['source_receipt']).parents[2]
    context=seed/'shared/context.json'
    if not context.is_file():
        raise ValueError('Source preparation context missing; cannot verify original external replay inputs')
    document=read(context)
    if not document.get('prepared_hashes'):
        raise ValueError('Source preparation context lacks bound inputs')
    from omiclass.utils.artifacts import cached_checksum
    for p,expected in document['prepared_hashes'].items():
        if cached_checksum(p)!=expected:
            raise ValueError('Prepared source input changed: '+p)
    for name in ('expression','metadata','bert_tpm','foundation_counts'):
        p=job['source_definition'].get(name)
        if p:
            expected=document.get('source_identities',{}).get(p,{}).get('sha256')
            if not expected or cached_checksum(p)!=expected:
                raise ValueError('Declared source input is not bound to the fitted source: '+p)
    return document


def target_inputs(target):
    """Measured values and design metadata only; labels are deliberately removed."""
    import numpy as np
    import pandas as pd
    from omiclass.utils.io import load_matrix
    frame = load_matrix(target['expression'])
    meta = pd.read_csv(target['metadata'], index_col=0, dtype=str)
    ids = (Path(target['holdout']).read_text().splitlines() if target.get('holdout') else meta.index.tolist())
    if len(ids) != len(set(ids)) or set(ids) - set(frame.columns) or set(ids) - set(meta.index):
        raise ValueError('Target IDs/order are incomplete or duplicated')
    if target.get('expected_samples') is not None and len(ids) != target['expected_samples']:
        raise ValueError('Target cohort sample count changed')
    values = frame.loc[:, ids]
    if not values.index.is_unique or not np.isfinite(values.to_numpy()).all() or (values < 0).any().any():
        raise ValueError('Invalid measured target expression; no imputation')
    meta = meta.loc[ids].drop(columns=[target['label']], errors='ignore')
    return values, meta, ids


def scoring_labels(target, ids):
    import pandas as pd
    meta = pd.read_csv(target['metadata'], index_col=0, dtype=str)
    mapping = dict(zip(map(str, target['raw_classes']), range(len(target['classes']))))
    raw = meta.loc[ids, target['label']]
    if set(raw.dropna()) - set(mapping):
        raise ValueError('Unexpected target endpoint label; no inferred recoding')
    return raw.map(mapping)


def core_values(job, run, cfg, values, metadata, ids, out):
    if job['source_job']['condition']!='limma':
        return _core_values_uncached(job,run,cfg,values,metadata,ids,out)
    import joblib
    import os
    from uuid import uuid4
    from omiclass.train.execution import source_identity,scientific
    from omiclass.utils.artifacts import artifact_root,locked,atomic_json,checksum,deduplicate_tree
    from omiclass.foundation.io import save_frame,load_frame
    root=artifact_root()
    if root is None:raise ValueError('Shared native correction requires OMICLASS_ARTIFACT_ROOT')
    source=job['source_definition'];bc=cfg.batch_correction
    scope=read(run/'preprocessing/scoped.json')
    cols=[bc.batch_column,*(bc.design_columns or [])]
    design=metadata.loc[ids,[c for c in cols if c!=bc.batch_column]]
    key=joblib.hash((source_identity(),source['expression'],sha256(source['expression']),
        sha256(source['metadata']),job['seed'],job['target']['cohort'],values,design,scientific(cfg.normalization),scientific(bc),
        cfg.runtime.log_transform,job['source_job']['kwargs'].get('raw_count',False),
        {k:scope.get(k) for k in ('train_ids','test_ids','batch_input_log1p','correction_transductive')}),hash_name='sha1')
    directory=root/'native-prediction-corrections'/key
    with locked(directory.with_suffix('.lock')):
        if not (directory/'complete.json').is_file():
            temporary=directory.with_name('.'+key+'-'+uuid4().hex);temporary.mkdir(parents=True)
            result=_core_values_uncached(job,run,cfg,values,metadata,ids,temporary)
            save_frame(temporary/'external_corrected.npz',result)
            # Only the new exchange CSV is released. The canonical corrected
            # external matrix, source inputs/configuration and PCA/report bases
            # reproduce predictions and paper diagnostics without per-head copies.
            for csv in temporary.glob('limma_re-correction/*corrected_expression.csv'):
                csv.unlink()
            atomic_json(temporary/'retention.json',dict(source=source['expression'],source_sha256=sha256(source['expression']),
                target_sha256=sha256(job['target']['expression']),canonical='external_corrected.npz',
                full_exchange_csv_retained=False,regenerate_full_correction_from_inputs=True,labels_used=False))
            deduplicate_tree(temporary)
            files={str(p.relative_to(temporary)):checksum(p) for p in temporary.rglob('*') if p.is_file()}
            atomic_json(temporary/'complete.json',dict(files=files))
            os.replace(temporary,directory)
        manifest=read(directory/'complete.json')
        handles=[]
        for name,expected in manifest['files'].items():
            p=directory/name
            if checksum(p)!=expected:raise ValueError('Native prediction correction changed')
            handles.append(dict(path=str(p),sha256=expected))
        atomic(out/'native_correction.shared_artifacts.json',dict(dependencies=handles))
        return load_frame(directory/'external_corrected.npz')


def _core_values_uncached(job, run, cfg, values, metadata, ids, out):
    import numpy as np
    import pandas as pd
    from omiclass.data.processor import DataProcessor
    target = job['target']
    # Match the native loader's float32 count input and independently prepared
    # log1p(TPM) input, rather than treating TPM as counts or logging twice.
    X = (DataProcessor(cfg).normalize_raw_counts(values.astype('float32')) if target['input_scale']=='counts'
         else np.log1p(values).astype('float32'))
    if job['source_job']['condition'] != 'limma':
        return X.T
    # Exactly the DKFZ RebatchCorrectionStep, with a NEW output context. The
    # full source input cohort (including its old holdout) stays present.
    from omiclass.pipeline.orchestrator import RunContext
    from omiclass.cli.runtime import RuntimeOptions
    from omiclass.pipeline.steps.rebatch_step import RebatchCorrectionStep
    from omiclass.utils.io import load_matrix
    source = job['source_definition']
    context=source_prepared_inputs(job)
    prepared=Path(job['source_receipt']).parents[2]/'shared/expression.csv'
    original = DataProcessor(cfg).load_expression_and_genes(prepared).X.loc[:,context['sample_ids']]
    if job['source_job']['kwargs'].get('raw_count', False):
        original = DataProcessor(cfg).normalize_raw_counts(original)
    if set(original.index) - set(X.index):
        raise ValueError('Target lacks original limma input genes')
    if set(original.columns) & set(ids):
        raise ValueError('Source/target sample IDs overlap')
    meta = pd.read_csv(source['metadata'], index_col=0, dtype=str).drop(columns=[source['label']], errors='ignore')
    bc = cfg.batch_correction
    cols = [bc.batch_column, *(bc.design_columns or [])]
    if source['label'] in cols or target['label'] in cols:
        raise ValueError('External correction may not use target outcomes')
    metadata = metadata.copy(); metadata[bc.batch_column] = target['cohort']
    combined_meta = pd.concat([meta.loc[original.columns, cols], metadata.loc[ids, cols]])
    # The historical loader expects this column before discarding it. Supply a
    # constant placeholder, never target outcomes or a guessed target label.
    combined_meta[cfg.project.cluster_column] = 'prediction_only_unused'
    local = cfg.model_copy(deep=True)
    combined_meta.to_csv(out / 'correction_metadata.csv')
    local.project.meta_path = out / 'correction_metadata.csv'
    local.project.out_dir = local.project.split_data_dir = out
    (out / 'preprocessing').mkdir()
    atomic(out / 'preprocessing/scoped.json', read(run / 'preprocessing/scoped.json'))
    combined = pd.concat([original, X.loc[original.index]], axis=1)
    ctx = RunContext(local, RuntimeOptions(mode='clean_and_predict', input_mode='batch_correction'),
                     out, out, {}, dict(full_expr=combined, _did_raw_count_norm=True))
    RebatchCorrectionStep().run(ctx)
    return ctx.cache['X_recorrected'].loc[:, ids].T


def foundation_values(job, run, cfg, spec, values, metadata, ids, out):
    import numpy as np
    import pandas as pd
    from omiclass.foundation import extraction
    from omiclass.foundation.runner import _resource_digests
    from model_worker import cached_extraction
    if _resource_digests(cfg, spec['format_version']) != spec['encoder_assets']:
        raise ValueError('Saved encoder assets no longer match')
    source = job['source_definition']
    backend = extraction.backend_name(cfg)
    if extraction.input_identifier_protocol(cfg,spec)==extraction.LEGACY_INPUT_IDENTIFIERS:
        from omiclass.features.bulkrnabert import normalize_gene_ids,validate_expression
        values=values.copy();values.index=normalize_gene_ids(values.index)
        values=validate_expression(values)
    if backend == 'cellfm' and job['target']['input_scale'] != 'counts':
        raise ValueError('Fitted CellFM requires measured counts')
    # Convert the target using the source's configured sample-local procedure.
    if cfg.foundation.input_scale == 'tpm' and job['target']['input_scale'] == 'counts':
        from omiclass.data.processor import DataProcessor
        # normalize_raw_counts returns log1p(TPM), undo only this explicit log.
        values = np.expm1(DataProcessor(cfg).normalize_raw_counts(values))
    if cfg.foundation.input_scale == 'counts' and job['target']['input_scale'] != 'counts':
        raise ValueError('Source encoder was configured for counts; no TPM-as-counts replay')
    local = cfg.model_copy(deep=True)
    if backend == 'bulkrnabert':
        # Explicit TPM input was a source dataset path, not a fitted parameter.
        # It must point at THIS request, never silently reread source patients.
        local.bulkrnabert.tpm_input_path = None
    if cfg.foundation.correction != 'none':
        from omiclass.utils.io import load_matrix
        original_path = (source.get('foundation_counts') if backend=='cellfm' else
                         source.get('bert_tpm') if local.foundation.input_scale=='tpm' else source['expression'])
        context=source_prepared_inputs(job)
        original = load_matrix(original_path)
        if extraction.input_identifier_protocol(cfg,spec)==extraction.LEGACY_INPUT_IDENTIFIERS:
            original.index=normalize_gene_ids(original.index);original=validate_expression(original)
        if set(spec['source_ids'])-set(original.columns):
            raise ValueError('Prepared source expression lacks original foundation input IDs')
        original=original.loc[:,spec['source_ids']]
        if set(original.index)-set(values.index) or set(original.columns)&set(ids):
            raise ValueError('Original correction schema unavailable on third cohort or IDs overlap')
        meta = pd.read_csv(cfg.project.meta_path, index_col=0, dtype=str).drop(columns=[source['label']], errors='ignore')
        metadata = metadata.copy(); metadata[local.batch_correction.batch_column] = job['target']['cohort']
        values = pd.concat([original, values.loc[original.index]], axis=1)
        metadata = pd.concat([meta, metadata])
    from omiclass.utils.artifacts import artifact_root
    root = artifact_root()
    if root is None:
        raise ValueError('Prediction sharing requires OMICLASS_ARTIFACT_ROOT on durable storage')
    cached = cached_extraction(extraction.extract, root / 'third-cohort-extractions')
    options = {}
    if backend=='cellfm' and cfg.cellfm.num_views==1:
        strategy = spec.get('extraction_protocol', {}).get('cellfm_single_view', 'legacy_global_numpy_random_state')
        if strategy=='legacy_global_numpy_random_state':
            options['legacy_cellfm_single_view'] = True
    result = cached(values, local, out / 'extraction', metadata if cfg.foundation.correction!='none' else None, **options)
    if set(result.features.columns) != set(spec['raw_features']):
        raise ValueError('Prediction embedding differs from fitted feature schema')
    if _resource_digests(cfg, spec['format_version']) != spec['encoder_assets']:
        raise ValueError('Encoder assets changed during prediction')
    return result.features.loc[ids, spec['raw_features']]


def execute_prediction(job):
    """Only predict/transform/score. Every saved candidate remains traceable."""
    import joblib
    import numpy as np
    import pandas as pd
    from .worker import serializable
    from .verification import inventory, verify_shared_dependencies
    from omiclass.eval.prediction import match_features, predict_estimator, canonical_classes, align_probabilities
    from omiclass.eval.holdout import _metrics
    from omiclass.eval.thresholds import ordered_thresholds, apply_multiclass_thresholds
    if job['status']=='incompatible' or not job['target']['endpoint_verified']:
        raise ValueError('; '.join(job['reasons']))
    if job.get('prediction_implementation')!=prediction_implementation():
        raise ValueError('Prediction implementation/library identity changed; replan in a new namespace')
    run, cfg, spec, paths = verified_source(job)
    inputs={p:sha256(p) for p in [job['target']['expression'],job['target']['metadata'],
              str(run/'config.freeze.yaml'),job['source_receipt']]}
    if job['source_job']['condition']=='limma':
        prepared=source_prepared_inputs(job)
        inputs.update(prepared['prepared_hashes'])
        # Original schema/scale adapters may use the declared source file too.
        for p in (job['source_definition']['expression'],job['source_definition']['metadata']):
            inputs[p]=sha256(p)
    out = Path(job['output'])
    if out.exists():
        receipt_path = out / 'prediction_receipt.json'
        if not receipt_path.is_file():
            raise ValueError('Partial prediction preserved; choose a new run tag')
        receipt = read(receipt_path)
        if receipt['job_identity'] != identity(job):
            raise ValueError('Existing prediction belongs to another source/configuration')
        if receipt.get('input_identities') != inputs:
            raise ValueError('Prediction inputs changed; preserved prior output requires a new run tag')
        for name, expected in receipt['artifacts'].items():
            if sha256(out/name) != expected:
                raise ValueError('Prediction artifact changed: ' + name)
        verify_shared_dependencies(out)
        return receipt
    out.mkdir(parents=True)
    values, metadata, ids = target_inputs(job['target'])
    split=read(run/'split.json') if (run/'split.json').is_file() else spec.get('split',{})
    known=spec.get('source_ids',split.get('train_index',[])+split.get('test_index',[]))
    if set(ids)&set(known):
        raise ValueError('Third cohort overlaps source training/validation IDs')
    source_meta_path=job.get('source_definition',{}).get('metadata')
    if source_meta_path and Path(source_meta_path).is_file():
        source_meta=pd.read_csv(source_meta_path,index_col=0,dtype=str)
        for column in ('patient_id','original_patient_id'):
            if column in source_meta and column in metadata:
                if set(source_meta[column].dropna())&set(metadata[column].dropna()):
                    raise ValueError('Third cohort overlaps known source patient identifiers: '+column)
    X = (foundation_values(job,run,cfg,spec,values,metadata,ids,out)
         if job['source_job']['kind']=='foundation' else core_values(job,run,cfg,values,metadata,ids,out))
    thresholds_path = run / 'train_artifacts/thresholds.json'
    thresholds = read(thresholds_path) if thresholds_path.is_file() else {}
    frames, payloads, model_ids, incompatible = [], {}, {}, {}
    for name, path in paths.items():
        model_ids[name] = sha256(path)
        from omiclass.train.execution import cap_cached_resources
        model = cap_cached_resources(joblib.load(path))
        from omiclass.train.lifecycle import required_features
        missing=set(required_features(model))-set(X.columns)
        if missing:
            incompatible[name]=dict(fitted_model_id=model_ids[name],reason='Required fitted inputs absent',
                                    missing_features=sorted(missing))
            continue
        classes = canonical_classes(model)
        canonical = np.arange(len(job['target']['classes']))
        if set(classes) != set(canonical):
            raise ValueError('Source fitted classes differ from declared target mapping')
        pred, p = predict_estimator(model, match_features(X, model))
        if p is not None:
            p = align_probabilities(p, classes, canonical)
        table = pd.DataFrame(dict(sample_id=ids, model=name, y_pred=pred,
            predicted_label=[job['target']['classes'][int(v)] for v in pred],
            source_workflow=job['source_workflow'], source_configuration=job['source_configuration'],
            seed=job['seed'], fitted_model_id=model_ids[name],
            source_selected=name==spec['selected_model']))
        if p is not None:
            for i in canonical:
                table[f'probability_{i}'] = p[:,i]
            if name in thresholds and thresholds[name] is not None:
                table['threshold_y_pred'] = apply_multiclass_thresholds(p,
                    ordered_thresholds(thresholds[name],canonical),canonical)
        threshold_pred=table.get('threshold_y_pred')
        frames.append(table); payloads[name] = (pred,p,threshold_pred.to_numpy() if threshold_pred is not None else None)
        del model
    # Target outcomes are read only AFTER all feature transforms and decisions.
    truth = scoring_labels(job['target'],ids); known=truth.notna()
    for table in frames:
        table['y_true']=truth.to_numpy()
    scores = []
    for name,(pred,p,threshold_pred) in payloads.items():
        metric = _metrics(truth.loc[known].astype(int),pred[known],p[known] if p is not None else None,
                          list(range(len(job['target']['classes'])))) if known.any() else dict(n_test=0)
        scores.append(dict(model=name, decision='estimator', **serializable(metric)))
        if threshold_pred is not None and known.any():
            scores.append(dict(model=name, decision='source_training_OOF_thresholds', **serializable(_metrics(
                truth.loc[known].astype(int),threshold_pred[known],p[known],list(range(len(job['target']['classes'])))))))
    (pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=['sample_id','model','y_pred'])).to_csv(out/'predictions.csv',index=False)
    atomic(out/'metrics.json',dict(models=scores,selected_model=spec['selected_model'],
                                  incompatible_models=incompatible,selected_model_compatible=spec['selected_model'] not in incompatible))
    metric_rows=[]
    for row in scores:
        flat={key:row.get(key) for key in ('model','decision','n_test','accuracy','f1_macro','f1_weighted','auroc_ovr_macro','logloss')}
        macro=(row.get('report') or {}).get('macro avg',{})
        flat.update(precision_macro=macro.get('precision'),recall_macro=macro.get('recall'),
            source_workflow=job['source_workflow'],source_configuration=job['source_configuration'],
            seed=job['seed'],fitted_model_id=model_ids[row['model']])
        metric_rows.append(flat)
    pd.DataFrame(metric_rows,columns=['model','decision','n_test','accuracy','f1_macro','f1_weighted',
        'auroc_ovr_macro','logloss','precision_macro','recall_macro','source_workflow',
        'source_configuration','seed','fitted_model_id']).to_csv(out/'test_metrics.csv',index=False)
    documented=dict(job)
    documented['source_job']={k:v for k,v in job['source_job'].items() if k!='kwargs'}
    documented['full_pipeline_configuration']=dict(path=str(run/'config.freeze.yaml'),sha256=inputs[str(run/'config.freeze.yaml')])
    documented['api_options']={k:v for k,v in job['source_job'].get('kwargs',{}).items()
                               if k in {'raw_count','run_de','run_batch','reuse_split','split_json'}}
    atomic(out/'pipeline.json',dict(documented,model_ids=model_ids,classes=job['target']['classes'],
        sample_ids=ids,training=False,external_labels_used_for_fitting=False,
        reference_refitted=False,thresholds=thresholds,source_run=str(run)))
    verify_shared_dependencies(out)
    if {p:sha256(p) for p in inputs} != inputs:
        raise ValueError('Inputs changed during prediction; output is not certified')
    receipt=dict(status='complete',job_identity=identity(job),artifacts=inventory(out),model_ids=model_ids,
                 input_identities=inputs,predicted=len(ids) if frames else 0,scored=int(known.sum()) if frames else 0,
                 evaluated_models=list(payloads),incompatible_models=incompatible,base_fits=0,searches=0)
    atomic(out/'prediction_receipt.json',receipt)
    return receipt
