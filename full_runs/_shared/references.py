"""Adapters for existing native normalization and training-fitted references.

No alternative correction, DE selection or statistical estimator is implemented.
"""
import os
from pathlib import Path
import subprocess
from functools import lru_cache

from .catalogue import REFERENCE_METHODS
from .common import atomic, owned, read, sha256


@lru_cache(maxsize=8)
def _probe_r(rscript, library, signatures):
    expression = ('for (p in c("sva", "jsonlite", "BiocParallel")) { '
        'loadNamespace(p); cat(p, as.character(packageVersion(p)), "\\n") }; '
        'cat("R", as.character(getRversion()), "\\n")')
    env = dict(os.environ, R_LIBS_USER=library)
    env.pop('R_HOME',None)  # Match FrozenSVA._run; this Rscript owns its R home.
    try:
        result = subprocess.run([rscript,'--vanilla','-e',expression],env=env,
            capture_output=True,text=True,timeout=30)
    except (OSError,subprocess.TimeoutExpired) as exc:
        return dict(available=False,reason='Native fSVA R dependency probe failed: '+str(exc))
    if result.returncode:
        return dict(available=False,reason='Native fSVA requires loadable sva, jsonlite and BiocParallel: '+result.stderr[-2500:])
    return dict(available=True,versions=dict(line.split() for line in result.stdout.splitlines() if len(line.split())==2))


def native_r_status(settings):
    rscript,library = str(settings['rscript_path']),str(settings['r_library_path'])
    if not Path(rscript).is_file() or not os.access(rscript,os.X_OK):
        return dict(available=False,reason='Native exact fSVA needs executable Rscript: '+rscript)
    if not (Path(library)/'sva/DESCRIPTION').is_file():
        return dict(available=False,reason='Native exact fSVA needs the sva R package in '+library)
    paths=[Path(rscript),Path(library)/'sva/DESCRIPTION',Path(library)/'genefilter/DESCRIPTION']
    signatures=tuple((str(path),path.stat().st_mtime_ns,path.stat().st_size) for path in paths if path.is_file())
    return dict(_probe_r(rscript,library,signatures),rscript=rscript,library=library)


def availability(plan):
    """Report missing R setup and strict DKFZ frozen-input incompatibilities."""
    jobs=[job for job in plan['jobs'] if job['condition'] in REFERENCE_METHODS]
    blocked,evidence={},{}
    for job in jobs:
        if job['condition']=='fsva_exact':
            info=native_r_status(job['kwargs']['batch_correction'])
            evidence['native_fsva_R']=info
            if not info['available']:blocked[job['id']]=info['reason']
            if plan['seed']>2**31-1:
                blocked[job['id']]='Native R set.seed requires a seed in [0, 2**31-1]; the supplied seed is retained, not remapped'
    if not jobs or plan['definition']['protocol']!='frozen_external':
        return blocked,evidence
    # Frozen transforms need their complete input gene schema, even genes that
    # would later be constant-filtered by a classifier. Existing core limma is
    # intentionally left on its historical external path.
    import pandas as pd
    from omiclass.data.processor import DataProcessor
    from .catalogue import validate_schema
    task=plan['definition']
    try:
        genes=pd.read_csv(task['expression'],usecols=[0],dtype=str).iloc[:,0].tolist()
        cfg=validate_schema(jobs[0])
        lengths=DataProcessor(cfg).load_precomputed_gene_lengths(cfg.normalization.gene_lengths_path)
        expected=set(genes)&set(lengths.index)
        present=set(pd.read_csv(task['external']['core_tpm'],usecols=[0],dtype=str).iloc[:,0])
        missing=sorted(expected-present)
        evidence['frozen_external_TPM']=dict(source=task['external']['core_tpm'],
            normalized_reference_gene_count=len(expected),missing_genes=missing,
            unused_external_genes=len(present-expected))
        if missing:
            for job in jobs:
                reason=(f'DKFZ native TPM lacks {len(missing)} of {len(expected)} normalized reference genes. '
                    'Frozen references require the full fitted gene schema; no imputation or changed training gene universe is applied.')
                blocked[job['id']]='; '.join(filter(None,[blocked.get(job['id']),reason]))
    except (OSError,ValueError,KeyError) as exc:
        for job in jobs:blocked[job['id']]='Frozen external TPM preflight failed: '+str(exc)
    return blocked,evidence


def prepare_input(plan,job,cfg):
    """One sample-local normalization export, immutable across compatible heads.

    Reference fitting is still inside each training partition. Only this
    deterministic, label-free input conversion can be shared across seeds.
    """
    from omiclass.utils.artifacts import artifact_root,locked,checksum,atomic_json
    root=artifact_root()
    if root is None:
        return _prepare_input_uncached(plan,job,cfg)
    import joblib
    import os
    import copy
    from uuid import uuid4
    from omiclass.train.execution import scientific,source_identity
    from omiclass.utils.artifacts import cached_checksum
    key=joblib.hash((source_identity(),cached_checksum(job['normalization_source']),
        scientific(cfg.normalization),job.get('normalization_input_scale'),cfg.de.k_genes),hash_name='sha1')
    canonical=root/'reference-inputs'/key
    with locked(canonical.with_suffix('.lock')):
        if not (canonical/'complete.json').is_file():
            temporary=canonical.with_name('.'+key+'-'+uuid4().hex)
            local=copy.deepcopy(job);local['expression']=str(temporary/'log1p_tpm.csv')
            local_cfg=cfg.model_copy(deep=True);local_cfg.batch_correction.training_samples_path=temporary/'train_ids.txt'
            _prepare_input_uncached(plan,local,local_cfg)
            # The normalization is seed independent; the per-job reference
            # populations are written separately below and never shared here.
            (temporary/'train_ids.txt').unlink()
            (temporary/'provenance.json').unlink()
            files={p.name:checksum(p) for p in temporary.iterdir() if p.is_file()}
            atomic_json(temporary/'complete.json',dict(files=files))
            os.replace(temporary,canonical)
        split=read(Path(plan['shared'])/'split.json')
        from .inputs import matrix_columns
        if set(matrix_columns(canonical/'log1p_tpm.csv'))!=set(split['train_index']+split['test_index']):
            raise ValueError('Shared normalization input does not cover this exact source population')
        directory=owned(Path(job['expression']).parent);directory.mkdir(parents=True,exist_ok=False)
        handles=[]
        for name,expected in read(canonical/'complete.json')['files'].items():
            path=canonical/name
            if checksum(path)!=expected:raise ValueError('Shared normalization input changed')
            mode=os.environ.get('OMICLASS_HARDLINKS','required')
            if path.stat().st_dev!=directory.stat().st_dev or mode=='off':
                if mode=='required':
                    raise ValueError('Shared normalization and task outputs require the same durable filesystem')
                import shutil
                shutil.copyfile(path,directory/name)
                if checksum(directory/name)!=expected:raise ValueError('Copied normalized input checksum changed')
            else:
                os.chmod(path,0o444);os.link(path,directory/name)
            handles.append(dict(path=str(path),sha256=expected))
        Path(cfg.batch_correction.training_samples_path).write_text('\n'.join(split['train_index'])+'\n')
        atomic(directory/'normalization.shared_artifacts.json',dict(dependencies=handles,
            source=job['normalization_source'],source_sha256=cached_checksum(job['normalization_source']),
            train_ids=split['train_index'],test_ids=split['test_index'],reference_fitted_during_preparation=False))


def _prepare_input_uncached(plan,job,cfg):
    """Prepare log1p(TPM) without refitting or renormalizing declared TPM inputs."""
    import joblib
    from omiclass.data.processor import DataProcessor
    split=read(Path(plan['shared'])/'split.json')
    directory=owned(Path(job['expression']).parent)
    directory.mkdir(parents=True,exist_ok=False)
    already_logged = job.get('normalization_input_scale') == 'log1p_tpm'
    if already_logged:
        from omiclass.batch.reference_pipeline import read_expression
        source = read_expression(job['normalization_source'])
        normalization = 'Declared log1p(TPM) input retained without normalization or another log transform'
    else:
        dp=DataProcessor(cfg)
        source=dp.load_expression_and_genes(Path(job['normalization_source'])).X
        normalization = 'DataProcessor.load_expression_and_genes + normalize_raw_counts (fixed gene lengths, sample-local)'
    required=split['train_index']+split['test_index']
    if set(source.columns)!=set(required):
        raise ValueError('Reference normalization input differs from the shared labelled population')
    normalized=source if already_logged else dp.normalize_raw_counts(source)
    normalized.to_csv(job['expression'])
    if not already_logged:
        joblib.dump(dp.normalization_gene_lengths_,directory/'gene_lengths.joblib')
    Path(cfg.batch_correction.training_samples_path).write_text('\n'.join(split['train_index'])+'\n')
    atomic(directory/'provenance.json',dict(source_counts=None if already_logged else job['normalization_source'],
        source_counts_sha256=None if already_logged else sha256(job['normalization_source']),
        source_expression=job['normalization_source'],
        source_expression_sha256=sha256(job['normalization_source']),input_sha256=sha256(job['expression']),
        normalization=normalization,
        input_scale='log1p_tpm',train_ids=split['train_index'],test_ids=split['test_index'],
        gene_count=len(normalized),seed=cfg.runtime.random_state,n_jobs=cfg.runtime.n_jobs,
        reference_fitted_during_preparation=False))


def fitted_scope_report(run,cfg,split,models):
    """Worker-only inspection of trusted native model artifacts; never refits."""
    import joblib
    from omiclass.train.preprocessing import TrainingPreprocessor
    from omiclass.train.scoped import PartitionClassifier
    from omiclass.models.stacked import HonestStackingClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline
    from .verification import require,safe_file
    allowed=set(split['train_index'])
    def walk(obj,seen):
        if id(obj) in seen:return []
        seen.add(id(obj))
        if isinstance(obj,TrainingPreprocessor):
            ref=getattr(obj,'reference_',None)
            require(ref is not None and ref.method==cfg.batch_correction.algorithm,'Missing/wrong fitted reference')
            require(ref.input_scale=='log1p_tpm' and not obj.de,'Reference input scale or DE protocol changed')
            require(ref.training_samples_==obj.fit_ids_ and set(obj.fit_ids_)<=allowed,
                'Reference fitting escaped its training partition')
            if ref.method=='fsva_exact':require(ref.random_state==cfg.runtime.random_state,'fSVA seed differs from runtime seed')
            return [dict(method=ref.method,fit_ids=obj.fit_ids_,gene_count=len(ref.genes_),
                         reference_seed=getattr(ref,'random_state',None),
                         diagnostics=getattr(ref,'diagnostics_',{}))]
        if isinstance(obj,PartitionClassifier):return walk(obj.preprocessor_,seen)
        if isinstance(obj,Pipeline):return [row for _,item in obj.steps for row in walk(item,seen)]
        if isinstance(obj,CalibratedClassifierCV):
            return [row for item in obj.calibrated_classifiers_ for row in walk(item.estimator,seen)]
        if isinstance(obj,HonestStackingClassifier):
            rows=[row for _,item in obj.estimators for row in walk(item,seen)]
            if obj.passthrough:rows+=walk(obj.passthrough_preprocessor_,seen)
            return rows
        return []
    scope=read(run/'preprocessing/scoped.json')
    result={}
    comparison=read(run/'classification.json') if (run/'classification.json').is_file() else None
    for key in models:
        paths=([safe_file(run,comparison['models'][key])] if comparison is not None else
               sorted((run/'train_artifacts').glob(key+'*.joblib')))
        require(len(paths)==1,'Ambiguous native artifact for '+key)
        rows=walk(joblib.load(paths[0]),set())
        require(bool(rows),'No fitted reference in native candidate '+key)
        result[key]=rows
    safe_file(run,scope['model_path'])
    atomic(run/'preprocessing/reference_scopes.json',dict(method=cfg.batch_correction.algorithm,
        models=result,allowed_train_ids=split['train_index'],holdout_used_for_reference_fit=False,
        native_reference_fitted_inside_estimators=True))


def external_prediction(plan,cfg,trained,destination):
    """Replay the selected estimator's stored reference on external TPM only."""
    import joblib
    import numpy as np
    import pandas as pd
    from omiclass.batch.reference_pipeline import read_expression
    from omiclass.eval.prediction import match_features,predict_estimator
    from omiclass.eval.holdout import evaluate_holdout,write_holdout_csvs
    from .inputs import external_ids
    from .verification import require
    from .worker import serializable
    meta,ids=external_ids(plan['definition'])
    spec=plan['definition']['external']
    # Strict finite measurements: unlike historical limma replay, no implicit
    # filling can satisfy a new reference's complete measured-gene contract.
    tpm=read_expression(spec['core_tpm'])
    lengths=joblib.load(Path(cfg.batch_correction.training_samples_path).with_name('gene_lengths.joblib'))
    require(not(set(lengths.index)-set(tpm.index)),'External TPM lacks fitted normalization/reference genes')
    require(set(ids)<=set(tpm.columns),'External TPM lacks required DKFZ samples')
    X=np.log1p(tpm.loc[lengths.index,ids]).T
    scope=read(trained/'preprocessing/scoped.json')
    require(scope.get('reference') is True and scope.get('correction_transductive') is False,
            'External reference prediction requires a training-fitted native estimator')
    if cfg.classification.active:
        from .native_comparison import evaluate_external
        mapping=dict(zip(plan['definition']['raw_classes'],range(len(cfg.project.classes_names))))
        truth=meta.loc[ids,plan['definition']['label']].map(mapping)
        return evaluate_external(trained,X,truth,destination)
    model=joblib.load(trained/scope['model_path'])
    X=match_features(X,model)
    pred,probabilities=predict_estimator(model,X)
    mapping=dict(zip(plan['definition']['raw_classes'],range(len(cfg.project.classes_names))))
    truth=meta.loc[ids,plan['definition']['label']].map(mapping)
    known=truth.notna()
    metrics=evaluate_holdout(model,X.loc[known],truth.loc[known].astype(int))
    destination.mkdir(parents=True,exist_ok=False)
    frame=pd.DataFrame(dict(sample_id=ids,y_pred=pred,y_true=truth.to_numpy()))
    for i in range(probabilities.shape[1]):frame[f'probability_{i}']=probabilities[:,i]
    frame.to_csv(destination/'predictions.csv',index=False)
    write_holdout_csvs(destination,scope['selected_model'],metrics=metrics)
    atomic(destination/'metrics.json',serializable(metrics))
    atomic(destination/'reference_prediction.json',dict(method=cfg.batch_correction.algorithm,
        input_scale='log1p_tpm',reference_refitted=False,external_labels_used_for_fitting=False,
        model_path=scope['model_path'],selected_model=scope['selected_model'],sample_ids=ids))
    return dict(predicted=len(ids),scored=int(known.sum()),fit=False,selected_model=scope['selected_model'],
        reference_refitted=False,metric_implementation='omiclass.eval.holdout.evaluate_holdout')
