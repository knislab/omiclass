#!/usr/bin/env python3
"""One isolated API invocation, plus the recovered frozen DKFZ evaluation."""
import copy
import json
import os
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode=True
HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME.parent))
sys.path.insert(0,str(HOME))

from _shared.common import atomic, read, sha256, versions, owned
from _shared.verification import verify_training, require, table, inventory


def expected_candidates(cfg, plan):
    from omiclass.train.trainer import Trainer
    from omiclass.utils.io import load_labels
    labels=load_labels(plan['definition']['metadata'],plan['definition']['label'],cfg=cfg)
    split=read(Path(plan['shared'])/'split.json')
    trainer=object.__new__(Trainer)
    trainer.cfg=cfg
    native=list(trainer._model_keys_for_labels(labels.loc[split['train_index']]))
    if cfg.foundation.enabled and cfg.foundation.classifiers is not None:
        from omiclass.foundation.multiclassifier import model_key
        standalone=dict(svm='svm',lr='logistic_regression',
            mlp='bert_mlp' if cfg.foundation.model=='bulkrnabert' else 'article_mlp',
            mlp_smote='bert_mlp' if cfg.foundation.model=='bulkrnabert' else 'article_mlp')
        return [model_key(classifier,name) for classifier in cfg.foundation.classifiers
                for name in (native if classifier=='omiclass' else [standalone[classifier]])]
    if cfg.classification.active:
        return (native if 'omiclass' in cfg.classification.requested else []) + [
            'logistic_regression' if family=='lr' else family
            for family in cfg.classification.requested if family!='omiclass']
    return native


def resources(job, cfg):
    if job['kind']!='foundation':
        required=[cfg.normalization.gene_lengths_path]
        if job['kwargs'].get('run_de') or cfg.runtime.feature_selection.enabled:
            required.append(cfg.normalization.annotation_path)
        if job['condition']=='fsva_exact':
            from _shared.references import native_r_status
            info=native_r_status(job['kwargs']['batch_correction'])
            require(info['available'],info.get('reason','Native fSVA R setup is unavailable'))
    else:
        backend='cellfm' if job['model'].startswith('cellfm') else job['model']
        encoder=getattr(cfg,backend)
        if backend=='bulkformer':
            from omiclass.features.bulkformer import _validate_bulkformer_resources
            _validate_bulkformer_resources(encoder)
            required=[encoder.root_dir/'utils/BulkFormer.py',encoder.root_dir/'model/config.py']
        elif backend=='cellfm':
            from omiclass.features.cellfm import _validate_resources
            _validate_resources(encoder)
            required=[]
            with Path(job['expression']).open() as stream:
                stream.readline(); first_gene=stream.readline().split(',',1)[0].strip('"')
            mapping=cfg.cellfm.gene_mapping_path or HOME.parent/'omiclass/data/gencode_v34_GRCh38_hg38.csv'
            if first_gene.startswith('ENSG') and not mapping.is_file():
                raise ValueError(f'CellFM Ensembl mapping resource is absent: {mapping}')
        else:
            required=[encoder.python_executable,encoder.vocabulary_path,
                      encoder.checkpoint_directory/encoder.model_name/'config.json',
                      encoder.checkpoint_directory/encoder.model_name/'params.joblib',
                      encoder.root_dir/'multiomics_open_research/bulk_rna_bert/pretrained.py']
    missing=[str(p) for p in required if p is None or not Path(p).is_file()]
    if missing:
        raise FileNotFoundError('Required resources missing: '+', '.join(missing))


def serializable(value):
    import numpy as np
    if isinstance(value,dict):
        return {str(k):serializable(v) for k,v in value.items() if k!='plot_payload'}
    if isinstance(value,(list,tuple)):
        return [serializable(v) for v in value]
    if isinstance(value,np.ndarray):
        return serializable(value.tolist())
    if isinstance(value,np.generic):
        return serializable(value.item())
    if isinstance(value,float) and not np.isfinite(value):
        return None
    return value


def core_external(plan, cfg, trained, destination):
    """Call existing core correction, prediction and holdout evaluation functions.

    The recovered DKFZ protocol supplies TPM to frozen models trained on native
    log1p(TPM). api.run's new raw-count replay contract accepts counts only for
    those models. We therefore invoke the original correction/prediction stages
    explicitly on the original TPM scale, rather than misdeclare TPM as counts.
    """
    import joblib
    import pandas as pd
    from omiclass.cli.runtime import RuntimeOptions
    from omiclass.pipeline.orchestrator import RunContext
    from omiclass.pipeline.steps.rebatch_step import RebatchCorrectionStep
    from omiclass.data.processor import DataProcessor
    from omiclass.utils.pipeline import maybe_log1p_expression
    from omiclass.eval.prediction import match_features,predict_estimator
    from omiclass.eval.holdout import evaluate_holdout,write_holdout_csvs
    from _shared.inputs import external_ids
    spec=plan['definition']['external']
    meta,ids=external_ids(plan['definition'])
    # Preserve the original native loader's float32 and finite-value cleaning;
    # the strict measured-input rules for foundation encoders are separate.
    frame=DataProcessor(cfg).load_expression_and_genes(Path(spec['core_tpm'])).X
    source_ids=read(Path(plan['shared'])/'context.json')['sample_ids']
    require(not(set(source_ids+ids)-set(frame.columns)),'DKFZ merged TPM lacks reference/external patients')
    frame=frame.loc[:,source_ids+ids]
    frame,_,_=maybe_log1p_expression(frame,enabled=cfg.runtime.log_transform,
                                     already_normalized_or_logged=False)
    cfg=cfg.model_copy(deep=True)
    cfg.project.meta_path=Path(spec['metadata'])
    cfg.project.out_dir=trained
    cfg.project.split_data_dir=trained
    context=RunContext(cfg,RuntimeOptions(mode='clean_and_predict',input_mode='batch_correction'),
                       trained,trained,{},dict(full_expr=frame))
    RebatchCorrectionStep().run(context)
    values=context.cache['X_recorrected']
    require(not(set(ids)-set(values.columns)),'Correction removed an external patient')
    scope=read(trained/'preprocessing/scoped.json')
    if cfg.classification.active:
        from _shared.native_comparison import evaluate_external
        mapping=dict(zip(plan['definition']['raw_classes'],range(len(cfg.project.classes_names))))
        truth=meta.loc[ids,plan['definition']['label']].map(mapping)
        return evaluate_external(trained,values.loc[:,ids].T,truth,destination)
    model=joblib.load(trained/scope['model_path'])
    X=match_features(values.loc[:,ids].T,model)
    pred,probabilities=predict_estimator(model,X)
    classes=list(cfg.project.classes_names)
    mapping=dict(zip(plan['definition']['raw_classes'],range(len(classes))))
    truth=meta.loc[ids,plan['definition']['label']].map(mapping)
    known=truth.notna()
    metrics=evaluate_holdout(model,X.loc[known],truth.loc[known].astype(int))
    destination.mkdir(parents=True)
    frame=pd.DataFrame(dict(sample_id=ids,y_pred=pred,y_true=truth.to_numpy()))
    for i in range(probabilities.shape[1]):
        frame[f'probability_{i}']=probabilities[:,i]
    frame.to_csv(destination/'predictions.csv',index=False)
    write_holdout_csvs(destination,scope['selected_model'],metrics=metrics)
    atomic(destination/'metrics.json',serializable(metrics))
    return dict(predicted=len(ids),scored=int(known.sum()),selected_model=scope['selected_model'],
                fit=False,metric_implementation='omiclass.eval.holdout.evaluate_holdout')


def foundation_external(plan, job, trained, destination):
    import api
    import pandas as pd
    from _shared.inputs import prepare_external_foundation,external_ids
    from omiclass.eval.holdout import _metrics
    expression,metadata=prepare_external_foundation(plan,job['model'])
    overrides=dict(meta_path=metadata)
    if job['model']=='bulkrnabert':
        overrides['bulkrnabert_tpm_input_path']=expression
    result=api.predict(expression,model_dir=trained,output_dir=destination,**overrides)
    frame=pd.read_csv(result.artifacts['predictions'])
    manifest=read(trained/'foundation.json')
    meta,ids=external_ids(plan['definition'])
    mapping=dict(zip(plan['definition']['raw_classes'],range(len(manifest['classes']))))
    truth=meta.loc[ids,plan['definition']['label']].map(mapping)
    metrics=[]
    for name in manifest['models']:
        part=frame.loc[frame.model.eq(name)].set_index('sample_id')
        require(part.index.tolist()==ids,'External predictions differ from recovered DKFZ population')
        known=truth.notna(); selected=part.loc[truth.index[known]]
        score=_metrics(truth.loc[known].astype(int),selected.y_pred,
                       selected[[f'probability_{i}' for i in range(len(mapping))]].to_numpy(),
                       list(range(len(mapping))))
        metrics.append(dict(model=name,**serializable(score)))
    atomic(result.out_dir/'external_metrics.json',dict(selected_model=manifest['selected_model'],models=metrics))
    return dict(out_dir=str(result.out_dir),predicted=len(ids),scored=int(truth.notna().sum()),
                selected_model=manifest['selected_model'],fit=False,
                metric_implementation='omiclass.eval.holdout._metrics')


def execute(request):
    import api
    from omiclass.config.loaders import load_config,freeze_config
    from _shared.catalogue import validate_schema,api_kwargs
    from _shared.inputs import prepare_external_foundation
    plan,job=request['plan'],request['job']
    attempt=owned(request['attempt'])
    cfg=validate_schema(job)
    resources(job,cfg)
    if job.get('normalization_source'):
        from _shared.references import prepare_input
        prepare_input(plan,job,cfg)
    # Reject incompatible external foundation measurements before doing a costly
    # internal fit. The failures remain required and visible in seed status.
    if job['external'] and job['kind']=='foundation':
        prepare_external_foundation(plan,job['model'])
    expected=expected_candidates(cfg,plan) if job['kind']=='core' or job.get('classifier')=='omiclass' or job.get('classifiers') else None
    # The public loader deliberately rejects frozen knobs and obsolete early-
    # stopping CLI overrides. Its existing saved-config input path preserves
    # the historical values without weakening those guards or changing source.
    freeze_config(cfg,Path(job['kwargs']['project']['out_dir']))
    loaded=load_config(api_kwargs(job))
    require(loaded.model_dump(mode='json')==cfg.model_dump(mode='json'),
            'API frozen-config loading changed the planned experiment')
    trained=api.run(Path(job['expression']),**api_kwargs(job))
    run=owned(trained.out_dir)
    require(run.is_relative_to(attempt),'API output escaped its attempt directory')
    split=read(Path(plan['shared'])/'split.json')
    if job.get('normalization_source'):
        from _shared.references import fitted_scope_report
        fitted_scope_report(run,cfg,split,expected)
    verification=verify_training(run,job,split,expected)
    external=None
    if job['external']:
        if job['kind']=='core':
            if job.get('normalization_source'):
                from _shared.references import external_prediction
                external=external_prediction(plan,cfg,run,attempt/'external')
            else:
                external=core_external(plan,cfg,run,attempt/'external')
        else:
            external=foundation_external(plan,job,run,attempt/'external')
        require(external['predicted']==job['external']['expected_samples'] and
                external['scored']==job['external']['expected_labelled'],'Incomplete external evaluation')
    atomic(attempt/'worker_result.json',dict(status='complete',out_dir=str(run),
        verification=verification,external=external,versions=versions(),
        api_source=api.__file__,seed=plan['seed'],n_jobs=cfg.runtime.n_jobs,
        certified_artifacts=inventory(attempt)))


def main():
    request_path=Path(sys.argv[1])
    try:
        execute(read(request_path))
        return 0
    except Exception as exc:
        traceback.print_exc()
        atomic(request_path.parent/'failure.json',dict(status='failed',exception=type(exc).__name__,reason=str(exc)))
        return 1


if __name__=='__main__':
    raise SystemExit(main())
