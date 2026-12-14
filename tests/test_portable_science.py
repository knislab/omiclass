"""Small real fits and controlled failures; never open article datasets."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from omiclass_runtime.config import ROOTS, activate, load
from omiclass_runtime.io import atomic, identity, read
from omiclass_runtime.signals import InterruptedRun

SOURCE=Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path):
    return load(overrides=dict(source_root=str(SOURCE),
        roots={k:str(tmp_path/k) for k in ROOTS},run_tag='science_fixture'),environ={})


@pytest.fixture
def population():
    X=pd.DataFrame(np.random.RandomState(8).normal(size=(40,5)),
        index=['s'+str(i) for i in range(40)],columns=['g'+str(i) for i in range(5)])
    y=pd.Series([0,1]*20,index=X.index)
    return X,y


class BaseProcedure:
    cfg={'families':['lr','tree'],'seed':11}
    preprocessor=None
    def __init__(self,stop=None):self.calls=[];self.stop=stop
    def fit(self,X,y):
        self.calls.append(X.index.tolist())
        if len(self.calls)==self.stop:raise InterruptedRun('controlled interruption')
        return [('lr',LogisticRegression(random_state=11).fit(X,y)),
                ('tree',DecisionTreeClassifier(max_depth=2,random_state=11).fit(X,y))],{'fit_ids':X.index.tolist()}


def stack(population,procedure):
    from omiclass.train.stacking_engine import train_oof_stacker
    X,y=population
    return train_oof_stacker(base_specs=[],X=X,y=y,outer_splits=2,seed=11,
        tune_iter=0,tune_scoring='f1_macro',tune_inner_cv=2,n_jobs=1,feature_cfg=None,
        meta_builder=lambda:LogisticRegression(random_state=11),fit_bases=procedure.fit)


def test_stacking_outer_and_oof_resume_exactly(tmp_path,monkeypatch,population):
    monkeypatch.delenv('OMICLASS_CHECKPOINT_ROOT',raising=False)
    baseline_procedure=BaseProcedure();baseline,baseline_Z=stack(population,baseline_procedure)
    assert len(baseline_procedure.calls)==8
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'checkpoints'))
    interrupted=BaseProcedure(stop=4)
    with pytest.raises(InterruptedRun):stack(population,interrupted)
    assert len(list((tmp_path/'checkpoints/stacking-outer-folds').glob('*/complete.json')))==1
    resumed=BaseProcedure();result,Z=stack(population,resumed)
    # First completed outer fold (including its two OOF base procedures) is reused.
    assert len(resumed.calls)==5
    np.testing.assert_array_equal(result.oof_pred,baseline.oof_pred)
    np.testing.assert_array_equal(result.oof_proba,baseline.oof_proba)
    np.testing.assert_array_equal(Z,baseline_Z)
    assert result.per_fold_metrics==baseline.per_fold_metrics
    again=BaseProcedure();stack(population,again);assert again.calls==[]
    changed=copy.deepcopy(population);changed[0].iloc[0,0]+=1
    invalidated=BaseProcedure();stack(changed,invalidated);assert invalidated.calls


def test_unknown_stacking_callbacks_do_not_share_checkpoints(tmp_path,monkeypatch,population):
    from omiclass.train.stacking_engine import train_oof_stacker
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'checkpoints'))
    X,y=population;calls=[];meta_constructions=[]
    def callback(X,y):
        calls.append(1);return [('tree',DecisionTreeClassifier(random_state=11).fit(X,y))],{}
    def meta_builder():
        meta_constructions.append(1);return LogisticRegression(random_state=11)
    kwargs=dict(base_specs=[],X=X,y=y,outer_splits=2,seed=11,tune_iter=0,
        tune_scoring='f1_macro',tune_inner_cv=2,n_jobs=1,feature_cfg=None,
        meta_builder=meta_builder,fit_bases=callback)
    train_oof_stacker(**kwargs);n=len(calls);train_oof_stacker(**kwargs)
    assert len(calls)==2*n
    assert len(meta_constructions)==4


def test_foundation_fold_recovery_preserves_probabilities(tmp_path,monkeypatch,population):
    from omiclass.config.loaders import load_config
    from omiclass.foundation import heads,multiclassifier
    X,y=population
    cfg=load_config(dict(meta_path=tmp_path/'meta.csv',classification_column='label',
        cv_folds=2,random_state=11,n_jobs=1,foundation=dict(enabled=True,model='bulkformer',classifier='svm')))
    for name in ('baseline','interrupted','resumed'):(tmp_path/name).mkdir()
    baseline=multiclassifier._fixed_protocol_cv(cfg,X,y,['a','b'],None,tmp_path/'baseline')
    original=heads.fit;calls=[]
    def fit(*args,**kwargs):
        calls.append(1)
        if len(calls)==2:raise InterruptedRun('controlled fold failure')
        return original(*args,**kwargs)
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'checkpoint'))
    monkeypatch.setattr(heads,'fit',fit)
    with pytest.raises(InterruptedRun):
        multiclassifier._fixed_protocol_cv(cfg,X,y,['a','b'],None,tmp_path/'interrupted')
    monkeypatch.setattr(heads,'fit',original)
    result=multiclassifier._fixed_protocol_cv(cfg,X,y,['a','b'],None,tmp_path/'resumed')
    np.testing.assert_array_equal(result.oof_pred,baseline.oof_pred)
    np.testing.assert_array_equal(result.oof_proba,baseline.oof_proba)
    assert result.per_fold_metrics==baseline.per_fold_metrics


def test_prediction_recovery_all_candidates_without_refitting(config,tmp_path,monkeypatch,population):
    from omiclass_runtime.catalogue import bootstrap
    from omiclass_runtime.prediction import recoverable_predictions,prepare_attempt
    from omiclass.eval import prediction
    bootstrap(config);X,y=population
    models=[LogisticRegression(random_state=11).fit(X,y),DecisionTreeClassifier(random_state=11).fit(X,y)]
    expected=[prediction.predict_estimator(m,X) for m in models]
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'checkpoint'))
    original=prediction.predict_estimator;calls=[]
    def interrupted(model,X):
        calls.append(1)
        if len(calls)==2:raise InterruptedRun('controlled external prediction failure')
        return original(model,X)
    monkeypatch.setattr(prediction,'predict_estimator',interrupted)
    with pytest.raises(InterruptedRun),recoverable_predictions(tmp_path):
        for model in models:prediction.predict_estimator(model,X)
    monkeypatch.setattr(prediction,'predict_estimator',lambda m,X:calls.append(1) or original(m,X))
    with recoverable_predictions(tmp_path):actual=[prediction.predict_estimator(m,X) for m in models]
    assert len(calls)==3
    for (p,q),(a,b) in zip(expected,actual):
        np.testing.assert_array_equal(p,a);np.testing.assert_array_equal(q,b)
    output=Path(config['roots']['results'])/'target';output.mkdir(parents=True)
    (output/'partial.csv').write_text('incomplete')
    with activate(config):prepare_attempt({'output':str(output)})
    assert not output.exists() and len(list(output.parent.glob('target.interrupted-*')))==1


def test_atomic_input_preparation_recovers_unpublished_tree(config,tmp_path,monkeypatch):
    from omiclass_runtime.catalogue import bootstrap
    bootstrap(config)
    from _shared import inputs
    shared=Path(config['roots']['results'])/'fixture/shared'
    plan=dict(shared=str(shared),definition={})
    calls=[]
    def prepare(plan,hashes):
        directory=Path(plan['shared']);directory.mkdir(parents=True)
        (directory/'partial').write_text('measurement')
        calls.append(1)
        if len(calls)==1:raise InterruptedRun('input conversion interrupted')
        from omiclass_runtime.io import sha256
        return dict(prepared_hashes={str(directory/'partial'):sha256(directory/'partial')})
    monkeypatch.setattr(inputs,'_prepare_shared_impl',prepare)
    with activate(config):
        with pytest.raises(InterruptedRun):inputs.prepare_shared(plan,{})
        assert not shared.exists()
        context=inputs.prepare_shared(plan,{})
    assert (shared/'context.json').is_file()
    assert list(context['prepared_hashes'])==[str(shared/'partial')]
    assert len(list(shared.parent.glob('.shared-pending-*')))==1


def test_real_native_plan_is_relocated_without_scientific_changes(config):
    from omiclass_runtime.catalogue import bootstrap,training_plan
    from omiclass_runtime.graph import job_identity
    with activate(config):
        bootstrap(config)
        from model_runner import build_plan
        native=build_plan('als/internal',11,1,within_task_jobs=1,run_tag=config['run_tag'])
        portable=training_plan('als/internal',11,config)
    assert native['definition']==portable['definition']
    for left,right in zip(native['jobs'],portable['jobs']):
        left=copy.deepcopy(left)
        if left['lane']=='gpu':left['kwargs']['project']['cluster_column']=native['definition']['label']
        assert job_identity(left)==job_identity(right)


def test_stage_worker_records_interrupt_resume_and_releases_scratch(config,monkeypatch):
    from omiclass_runtime import stages
    from omiclass_runtime.graph import build
    graph=build(config,tasks=['als/internal'],seeds=[11],lanes=['cpu'],classifiers=['lr'])
    node=graph['nodes'][0];calls=[]
    def execute(config,node,directory,cpus):
        calls.append(1)
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and cpus>=1
        assert Path(os.environ['OMICLASS_SCRATCH_ROOT']).is_dir()
        if len(calls)==1:raise InterruptedRun('controlled worker interruption')
        return {'synthetic_complete':True}
    monkeypatch.setattr(stages,'execute',execute)
    with pytest.raises(InterruptedRun):stages.run_node(graph,node['id'])
    directory=stages.node_directory(config,node)
    assert read(directory/'state.json')['status']=='interrupted'
    assert stages.run_node(graph,node['id'])['status']=='complete'
    assert read(directory/'state.json')['attempt_number']==2
    assert not list(Path(config['roots']['scratch']).glob('omiclass-*'))
    assert read(directory/'measurements.json')['sampled']['samples']>=1


def test_native_article_cpu_stages_use_original_receipts(config,tmp_path,monkeypatch):
    from omiclass_runtime import stages
    from omiclass_runtime.catalogue import training_plan
    from omiclass_runtime.graph import job_identity
    X,y=pd.DataFrame(np.random.RandomState(2).randint(20,100,(8,40)),
        index=['g'+str(i) for i in range(8)],columns=['s'+str(i) for i in range(40)]),['a','b']*20
    expression,metadata,lengths=[tmp_path/name for name in ('counts.csv','metadata.csv','lengths.csv')]
    X.to_csv(expression);pd.DataFrame({'label':y},index=X.columns).to_csv(metadata)
    pd.DataFrame({'length':[1000]*8},index=X.index).to_csv(lengths)
    with activate(config):plan=training_plan('als/internal',11,config)
    job=next(j for j in plan['jobs'] if j['classifier']=='lr' and j['lane']=='cpu' and not j['kwargs']['run_de'])
    plan['definition'].update(expression=str(expression),metadata=str(metadata),label='label',
        raw_classes=['a','b'],classes=['a','b'],patient_column=None,split={'kind':'native','holdout':None},
        correction_na='Synthetic uncorrected fixture')
    job=copy.deepcopy(job);job['kwargs']['project'].update(meta_path=str(metadata),cluster_column='label',classes_names=['a','b'])
    job['kwargs']['runtime'].update(cv_folds=2,bayesian_iterations=0,min_features=2)
    job['kwargs']['runtime']['tuning']['inner_cv']=2
    job['kwargs']['runtime']['feature_selection']['enabled']=False
    job['kwargs']['normalization'].update(gene_lengths_path=str(lengths),annotation_path=str(lengths))
    job['kwargs']['cellfm']['gene_mapping_path']=str(lengths)
    job['kwargs']['classification']['lr_c_values']=[1.0]
    plan['jobs']=[job];plan['identity']=identity({k:v for k,v in plan.items() if k!='identity'})
    monkeypatch.setattr(stages,'training_plan',lambda *args:copy.deepcopy(plan))
    prepare=dict(id='prepare:fixture:11',stage='prepare',task='fixture',seed=11,key='',
        backend='cpu',dependencies=[],availability='eligible',reasons=[])
    classify=dict(id='classify:fixture:11:lr',stage='classify',task='fixture',seed=11,key=job['id'],
        backend='cpu',lane='cpu',dependencies=[prepare['id']],availability='eligible',reasons=[],
        job={'id':job['id'],'signature':job_identity(job)})
    graph=dict(identity='fixture',config=config,nodes=[prepare,classify])
    stages.run_node(graph,prepare['id']);record=stages.run_node(graph,classify['id'])
    from _shared.verification import verify_receipt
    with activate(config):
        receipt=read(record['result']['receipt'])
        assert verify_receipt(receipt,receipt['fingerprint'])[0]
        again=stages.run_node(graph,classify['id'])
        assert again['result']==record['result']
    result=read(Path(receipt['attempt'])/'worker_result.json')
    assert result['verification']['models']==['logistic_regression']


def test_managed_standalone_uses_api_and_supports_safe_cleanup(config,tmp_path,population):
    from omiclass_runtime.standalone import plan
    from omiclass_runtime.stages import run_node
    from omiclass_runtime.storage import cleanup
    X,y=population
    expression,metadata=tmp_path/'standalone.csv',tmp_path/'meta.csv'
    # Ordinary prepared-expression mode preserves this exact numeric matrix.
    (X.T+4).to_csv(expression);pd.DataFrame({'label':y.map({0:'a',1:'b'})}).to_csv(metadata)
    graph=plan(config,expression,dict(meta_path=str(metadata),classification_column='label',
        classes_names=['a','b'],raw_count=False,run_de=False,run_batch=False,
        feature_selection_enabled=False,cv_folds=2,tuning_inner_cv=2,random_state=11,n_jobs=1,
        classification={'classifiers':['lr'],'lr_c_values':[1.0]}))
    first=run_node(graph,graph['nodes'][0]['id'])
    second=run_node(graph,graph['nodes'][0]['id'])
    assert first['result']==second['result']
    report=cleanup(config,graph,policy='prediction')
    assert report['release'] and report['dry_run']
    cleanup(config,graph,policy='prediction',execute=True)
    from omiclass_runtime.storage import verified_exports
    assert verified_exports(first['result']['out_dir'])
    # The original standalone native layout has a leaderboard/certificate but
    # no classification.json. Exercise that inference inventory with real exports.
    manifest=Path(first['result']['out_dir'])/'classification.json'
    content=manifest.read_bytes();manifest.unlink()
    try:assert verified_exports(first['result']['out_dir'])
    finally:manifest.write_bytes(content)
