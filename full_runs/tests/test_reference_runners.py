"""CPU reference orchestration: synthetic input/models only; no research fits."""
import copy
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME));sys.path.insert(0,str(HOME.parent))
from _shared.catalogue import build_plan,registry,remap,validate_schema,api_kwargs,REFERENCE_METHODS
from _shared.common import atomic,read,sha256
from _shared import references,runner,worker
from _shared.verification import verify_training,verify_receipt,inventory


def test_retained_original_jobs_are_unchanged_under_evaluation_rule():
    path=HOME/'validation/reference_corrections/baseline_plans_seed11_jobs16.json'
    if not path.is_file():pytest.skip('Historical audit reference not installed')
    baseline=read(path)
    for task,old in baseline.items():
        if task.startswith('brca/'):
            continue  # BRCA now uses the explicitly versioned SCAN-B training design.
        plan=build_plan(task,11,16)
        if plan.get('mode')=='prediction_only':
            assert all(not job['training'] for job in plan['jobs'])
            continue
        byid={job['id']:job for job in plan['jobs']}
        for job in old['jobs']:
            if task.endswith('/internal') and job['condition'] != 'none':
                assert job['id'] not in byid
                continue
            current=copy.deepcopy(byid[job['id']])
            if job['lane']=='cpu':
                current.pop('classifiers',None);current['kwargs'].pop('classification',None)
            assert current==job
        assert plan['expected']['gpu']==[j['id'] for j in old['jobs'] if j['lane']=='gpu'
            and (not task.endswith('/internal') or j['condition']=='none')]
        new=[j for j in plan['jobs'] if j['id'] not in old['expected']['cpu']+old['expected']['gpu']]
        assert len(new)==(0 if plan['definition']['correction_na'] else 2)
        if new:
            for job in new:
                cfg=validate_schema(job)
                template=next(j for j in old['jobs'] if j['id']=='expression__limma')
                for key in ['runtime','models','de','de_gene_selection','normalization']:
                    assert job['kwargs'][key]==template['kwargs'][key]
                assert cfg.batch_correction.reference_random_state==cfg.runtime.random_state==11
                assert cfg.runtime.n_jobs==16 and cfg.batch_correction.input_scale=='log1p_tpm'
                assert job['kwargs']['raw_count'] is False and job['kwargs']['run_de'] is False
                assert cfg.batch_correction.design_columns==template['kwargs']['batch_correction']['design_columns']


def test_de_reference_requests_are_explicitly_unsupported_not_substituted():
    plan=build_plan('brca/apollo',61,7)
    assert {entry['configuration'] for entry in plan['exclusions'] if entry.get('status')=='unsupported'}=={
        'de__frozen_quantile','de__fsva_exact'}
    for method in REFERENCE_METHODS:
        job=copy.deepcopy(next(j for j in plan['jobs'] if j['condition']==method))
        job['kwargs']['run_de']=True
        with pytest.raises(ValueError,match='DE is not supported'):validate_schema(job)


def tiny_request(tmp_path,method):
    base=build_plan('als/hiseq',61,2)
    plan=remap(base,{base['seed_root']:str(tmp_path/'seed_61')})
    job=copy.deepcopy(next(j for j in plan['jobs'] if j['condition']==method))
    attempt=tmp_path/'attempt';attempt.mkdir()
    job=remap(job,{str(Path(plan['seed_root'])/'cpu'/job['id']/'ATTEMPT'):str(attempt)})
    shared=Path(plan['shared']);shared.mkdir(parents=True)
    ids=[f's{i:02}' for i in range(64)]
    counts=pd.DataFrame(np.random.RandomState(9).randint(10,100,(8,64)),
                        index=[f'g{i}' for i in range(8)],columns=ids)
    counts.to_csv(shared/'expression.csv')
    meta=tmp_path/'metadata.csv'
    pd.DataFrame({'label':['a','b']*32},index=ids).to_csv(meta)
    lengths=tmp_path/'gene_lengths.csv'
    pd.DataFrame({'length':np.arange(1,9)*1000},index=counts.index).to_csv(lengths)
    split=dict(train_index=ids[:48],test_index=ids[48:])
    atomic(shared/'split.json',split)
    task=plan['definition']
    task.update(metadata=str(meta),label='label',classes=['a','b'],raw_classes=['a','b'])
    cfg=job['kwargs']
    cfg['project'].update(meta_path=str(meta),cluster_column='label',classes_names=['a','b'],hold_out_path=None)
    cfg['normalization']['gene_lengths_path']=str(lengths)
    cfg['runtime'].update(cv_folds=2,bayesian_iterations=0)
    cfg['classification']['mlp']['epochs']=1
    cfg['classification']['lr_c_values']=[1.0]
    cfg['runtime']['tuning']['inner_cv']=2
    plan['jobs']=[job]
    return dict(plan=plan,job=job,attempt=str(attempt)),counts,split


def small_native_builders(monkeypatch):
    import omiclass.train.trainer as trainer
    original=trainer.get_builder
    def small(key,**kwargs):
        if key=='stacked_ensemble':return original(key,**kwargs)
        params=dict(kwargs.pop('override_params',{}) or {},n_estimators=3,max_depth=2)
        if 'light_gbm' in key:params.update(verbosity=-1,min_child_samples=2,num_leaves=4)
        return original(key,override_params=params,**kwargs)
    monkeypatch.setattr(trainer,'get_builder',small)


@pytest.mark.parametrize('method',REFERENCE_METHODS)
def test_actual_api_reference_scope_native_models_html_and_receipt(tmp_path,monkeypatch,method):
    from omiclass.batch.reference import FrozenQuantile
    from omiclass.batch.fsva import FrozenSVA
    request,counts,split=tiny_request(tmp_path,method)
    # This test audits Python calls through process-local monkeypatches. Real
    # process-parallel R fitting is exercised separately without mocked bridges.
    request['job']['kwargs']['runtime']['n_jobs'] = 1
    seen=[]
    klass=FrozenQuantile if method=='frozen_quantile' else FrozenSVA
    original=klass.fit
    def fit(self,X,metadata=None):
        seen.append(X.columns.tolist())
        return original(self,X,metadata)
    monkeypatch.setattr(klass,'fit',fit)
    if method=='fsva_exact':
        # Exercise all Python/native-estimator orchestration without dozens of
        # R subprocesses. Separate existing native-R tests use the real sva code.
        def bridge(self,operation,values,samples,metadata=None):
            if operation=='fit':
                self.r_state_=np.array([1],dtype=np.uint8)
                self.diagnostics_={'implementation':'mocked R bridge for orchestration only'}
            return values.copy()
        monkeypatch.setattr(FrozenSVA,'_run',bridge)
    small_native_builders(monkeypatch)
    before=sha256(request['job']['normalization_source'])
    worker.execute(request)
    assert before==sha256(request['job']['normalization_source'])
    result=read(Path(request['attempt'])/'worker_result.json')
    run=Path(result['out_dir'])
    assert result['status']=='complete' and len(result['verification']['models'])==7
    assert seen and all(set(ids)<=set(split['train_index']) for ids in seen)
    assert any(len(ids)<24 for ids in seen)  # CV/calibration/stacking scopes
    assert max(map(len,seen))==48 and split['test_index']==read(run/'split.json')['test_index']
    proof=read(run/'preprocessing/reference_scopes.json')
    assert set(proof['models'])=={'plain_random_forest','light_gbm','xgboost','stacked_ensemble','mlp','svm','logistic_regression'}
    assert proof['holdout_used_for_reference_fit'] is False
    assert (run/'final_report.html').is_file() and len(list((run/'reports').glob('*.html')))==7
    assert Path(request['job']['kwargs']['batch_correction']['training_samples_path']).read_text().splitlines()==split['train_index']
    verify_training(run,request['job'],split,result['verification']['models'])
    receipt=runner.complete_receipt(Path(request['attempt']),request['job'],'reference-fixture',split)
    assert verify_receipt(receipt,'reference-fixture')[0]
    # One reference success cannot complete a seed that still requires the other.
    plan=request['plan'];other=copy.deepcopy(request['job'])
    other['id']='expression__other_reference'
    plan['jobs']=[request['job'],other]
    plan['expected']={'cpu':[request['job']['id'],other['id']],'gpu':[]}
    atomic(runner.state_path(plan,request['job']),receipt)
    atomic(Path(plan['shared'])/'context.json',dict(prepared_hashes={
        str(Path(plan['shared'])/'split.json'):sha256(Path(plan['shared'])/'split.json')}))
    fingerprints={request['job']['id']:'reference-fixture',other['id']:'not-yet-run'}
    report=runner.status(plan,fingerprints)
    assert not report['entire_seed_complete'] and other['id'] in report['missing_configurations']
    report=runner.status(plan,fingerprints,blocked={other['id']:'native dependency unavailable'})
    assert report['runnable_subset_complete'] and not report['entire_seed_complete']
    monkeypatch.setattr(runner.subprocess,'run',lambda *a,**kw:pytest.fail('Restart repeated a verified reference fit'))
    assert runner.launch(plan,request['job'],'reference-fixture',{'split':split},None)
    del proof['models']['xgboost']
    atomic(run/'preprocessing/reference_scopes.json',proof)
    with pytest.raises(ValueError,match='coverage changed'):verify_training(run,request['job'],split)
    assert not verify_receipt(receipt,'reference-fixture')[0]


def test_preparation_delegates_sample_local_normalization_without_fitting_a_reference(tmp_path,monkeypatch):
    from omiclass.batch.reference import FrozenQuantile
    from omiclass.data.processor import DataProcessor
    request,counts,split=tiny_request(tmp_path,'frozen_quantile')
    monkeypatch.setattr(FrozenQuantile,'fit',lambda *a,**k:pytest.fail('Reference fit during preparation'))
    cfg=validate_schema(request['job'])
    references.prepare_input(request['plan'],request['job'],cfg)
    observed=pd.read_csv(request['job']['expression'],index_col=0)
    expected=DataProcessor(cfg).normalize_raw_counts(counts.astype('float32'))
    np.testing.assert_allclose(observed,expected,rtol=1e-14)
    provenance=read(Path(request['job']['expression']).with_name('provenance.json'))
    assert provenance['reference_fitted_during_preparation'] is False
    altered=counts.copy();altered.loc[:,split['test_index']]*=1000
    reference=DataProcessor(cfg).normalize_raw_counts(altered.astype('float32'))
    pd.testing.assert_frame_equal(expected.loc[:,split['train_index']],reference.loc[:,split['train_index']])


def test_missing_native_r_is_visible_without_removing_the_required_job(monkeypatch):
    plan=build_plan('brca/apollo',11,16)
    monkeypatch.setattr(references,'native_r_status',lambda settings:dict(available=False,reason='sva unavailable'))
    blocked,evidence=references.availability(plan)
    assert blocked=={'expression__fsva_exact':'sva unavailable'}
    assert 'expression__fsva_exact' in plan['expected']['cpu']
    assert 'expression__frozen_quantile' not in blocked
    assert evidence['native_fsva_R']['available'] is False


def test_native_r_runtime_is_available_in_the_configured_existing_library():
    job=next(j for j in build_plan('brca/apollo',11,16)['jobs'] if j['condition']=='fsva_exact')
    info=references.native_r_status(job['kwargs']['batch_correction'])
    assert info['available'],info
    assert {'sva','BiocParallel','jsonlite','R'}<=set(info['versions'])


def test_frozen_external_prediction_uses_only_saved_reference_and_known_labels(tmp_path,monkeypatch):
    from sklearn.ensemble import RandomForestClassifier
    from omiclass.batch.reference import FrozenQuantile
    from omiclass.train.preprocessing import TrainingPreprocessor
    from omiclass.train.scoped import PartitionClassifier
    request,counts,split=tiny_request(tmp_path,'frozen_quantile')
    cfg=validate_schema(request['job'])
    from omiclass.config.schema import ClassificationCfg
    cfg.classification=ClassificationCfg()  # Existing selected-only saved-model route.
    references.prepare_input(request['plan'],request['job'],cfg)
    X=pd.read_csv(request['job']['expression'],index_col=0).T
    y=pd.Series([i%2 for i in range(64)],index=X.index)
    model=PartitionClassifier(RandomForestClassifier(n_estimators=2,random_state=61),
        TrainingPreprocessor(cfg,reference=True)).fit(X.loc[split['train_index']],y.loc[split['train_index']])
    trained=tmp_path/'trained';(trained/'train_artifacts').mkdir(parents=True)
    model_path=trained/'train_artifacts/plain_random_forest.joblib';joblib.dump(model,model_path)
    atomic(trained/'preprocessing/scoped.json',dict(reference=True,correction_transductive=False,
        selected_model='plain_random_forest',model_path='train_artifacts/plain_random_forest.joblib'))
    external=['x1','x2','x3','x4']
    metadata=tmp_path/'external_meta.csv'
    pd.DataFrame(dict(cohort=['DKFZ']*4,label=['a','b','a',None]),index=external).to_csv(metadata)
    # Use genuine TPM converted from the already-tested native fixed normalizer.
    tpm=np.expm1(X.iloc[:4].T);tpm.columns=external
    source=tmp_path/'external_tpm.csv';tpm.to_csv(source)
    task=request['plan']['definition']
    task.update(external=dict(metadata=str(metadata),cohort_column='cohort',cohort_value='DKFZ',
        expected_samples=4,expected_labelled=3,core_tpm=str(source)))
    before=sha256(model_path)
    monkeypatch.setattr(TrainingPreprocessor,'fit',lambda *a,**k:pytest.fail('External preprocessing refit'))
    monkeypatch.setattr(FrozenQuantile,'fit',lambda *a,**k:pytest.fail('External reference refit'))
    for attempt in range(2):
        destination=tmp_path/f'external_{attempt}'
        result=references.external_prediction(request['plan'],cfg,trained,destination)
        assert result['predicted']==4 and result['scored']==3 and result['fit'] is False
        assert result['reference_refitted'] is False and sha256(model_path)==before
        if attempt==0:
            prediction=pd.read_csv(destination/'predictions.csv')
            labels=pd.read_csv(metadata,index_col=0)
            labels.loc[external[:3],'label']=['b','a','b'];labels.to_csv(metadata)
        else:
            current=pd.read_csv(destination/'predictions.csv')
            np.testing.assert_array_equal(prediction.y_pred,current.y_pred)
            np.testing.assert_allclose(prediction[['probability_0','probability_1']],current[['probability_0','probability_1']])
    tpm=tpm.iloc[:-1];tpm.to_csv(source)
    with pytest.raises(ValueError,match='lacks fitted normalization/reference genes'):
        references.external_prediction(request['plan'],cfg,trained,tmp_path/'missing_gene')
