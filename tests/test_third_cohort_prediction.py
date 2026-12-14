"""Prediction-only graph coverage, frozen decisions and label isolation."""
import copy
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'full_runs'))
from _shared.third_cohort import build_prediction_plan, SEEDS, SOURCES, execute_prediction
from _shared.common import sha256
from model_runner import build_plan
from omiclass.config.schema import Config
from omiclass.config.loaders import freeze_config


def test_graph_covers_each_source_configuration_and_seed_once():
    for task in SOURCES:
        for seed in SEEDS:
            plan=build_prediction_plan(task,seed,2)
            assert len(plan['jobs'])==332 and len({j['id'] for j in plan['jobs']})==332
            for source in SOURCES[task]:
                expected={j['id'] for j in build_plan(source,seed,1)['jobs']}
                observed={j['source_configuration'] for j in plan['jobs'] if j['source_workflow']==source}
                assert expected==observed
            assert all(j['kind']=='prediction' and not j['training'] and not j['tuning']
                       and not j['marker_selection'] for j in plan['jobs'])
            if task=='brca/scanb':
                assert sum(j['status']=='incompatible' for j in plan['jobs'])==196
            if task=='ra/peac':
                assert all(not j['target']['endpoint_verified'] for j in plan['jobs'])


def test_prediction_namespace_follows_or_explicitly_selects_source_tag():
    same=build_prediction_plan('brca/scanb',11,2,run_tag='resource_v1')
    assert all('/resource_v1/' in j['source_receipt'] for j in same['jobs'])
    legacy=build_prediction_plan('brca/scanb',11,2,run_tag='new_predictions',source_run_tag='default')
    assert all('/new_predictions/' not in j['source_receipt'] for j in legacy['jobs'])
    assert all('/new_predictions/' in j['output'] for j in legacy['jobs'])


def test_frozen_source_predictions_do_not_depend_on_target_labels(tmp_path,monkeypatch):
    import _shared.third_cohort as third
    from _shared import common
    # Exercise the production prediction/scoring body with a small certified
    # frozen source. The source verification boundary is independently tested
    # by receipt tests; no source fit is allowed during either target replay.
    rng=np.random.RandomState(11)
    X=pd.DataFrame(rng.uniform(0,4,size=(24,3)),columns=['a','b','c'])
    model=LogisticRegression(random_state=11).fit(X,[0,1]*12)
    run=tmp_path/'source';run.mkdir();path=run/'model.joblib';joblib.dump(model,path)
    (run/'train_artifacts').mkdir()
    (run/'train_artifacts/thresholds.json').write_text(json.dumps({'logistic_regression':dict(
        classes=[0,1],thresholds={'0':.4,'1':.8},source='OOF training predictions')}))
    (run/'config.freeze.yaml').write_text('test frozen configuration')
    receipt=tmp_path/'source_receipt.json';receipt.write_text('{}')
    target=tmp_path/'target.csv';metadata=tmp_path/'metadata.csv'
    values=pd.DataFrame(np.expm1(X.iloc[:4].to_numpy()).T,index=X.columns,columns=[f't{i}' for i in range(4)])
    values.to_csv(target);pd.DataFrame({'label':['A','B','A','B']},index=values.columns).to_csv(metadata)
    cfg=Config(project=dict(meta_path=metadata,cluster_column='label',classes_names=['A','B'],out_dir=tmp_path))
    spec=dict(models={'logistic_regression':'model.joblib'},selected_model='logistic_regression')
    monkeypatch.setattr(third,'verified_source',lambda job:(run,cfg,spec,{'logistic_regression':path}))
    monkeypatch.setattr(third,'atomic',lambda p,x:Path(p).write_text(json.dumps(x)))
    monkeypatch.setattr(common,'HOME',tmp_path)
    job=dict(status='planned_prediction',reasons=[],seed=11,source_workflow='test/internal',
        source_configuration='expression__none__lr',source_receipt=str(receipt),source_job=dict(kind='core',condition='none'),
        target=dict(expression=str(target),metadata=str(metadata),label='label',classes=['A','B'],raw_classes=['A','B'],
                    expected_samples=4,input_scale='tpm',endpoint_verified=True),output=str(tmp_path/'one'))
    job['prediction_implementation']=third.prediction_implementation()
    monkeypatch.setattr(LogisticRegression,'fit',lambda *a,**k:pytest.fail('Target prediction refitted classifier'))
    first=execute_prediction(job);assert first['base_fits']==first['searches']==0
    one=pd.read_csv(Path(job['output'])/'predictions.csv')
    assert 'threshold_y_pred' in one
    metrics=pd.read_csv(Path(job['output'])/'test_metrics.csv')
    assert set(metrics.decision)=={'estimator','source_training_OOF_thresholds'}
    pd.DataFrame({'label':['B','B','B','B']},index=values.columns).to_csv(metadata)
    second=copy.deepcopy(job);second['output']=str(tmp_path/'two');execute_prediction(second)
    two=pd.read_csv(Path(second['output'])/'predictions.csv')
    np.testing.assert_array_equal(one.y_pred,two.y_pred)
    np.testing.assert_array_equal(one.threshold_y_pred,two.threshold_y_pred)
    np.testing.assert_array_equal(one[['probability_0','probability_1']],two[['probability_0','probability_1']])
    with pytest.raises(ValueError,match='inputs changed'):execute_prediction(job)


def test_native_external_correction_shared_across_heads(tmp_path,monkeypatch):
    import _shared.third_cohort as third
    from _shared import common
    monkeypatch.setattr(common,'HOME',tmp_path)
    from omiclass.pipeline.steps.rebatch_step import RebatchCorrectionStep
    from _shared.verification import verify_shared_dependencies
    source=tmp_path/'source.csv';meta_path=tmp_path/'source_metadata.csv';run=tmp_path/'run'
    (run/'preprocessing').mkdir(parents=True)
    original=pd.DataFrame([[1.,2.],[3.,4.]],index=['a','b'],columns=['s1','s2']);original.to_csv(source)
    pd.DataFrame(dict(label=['A','B'],cohort=['source','old_target'],sex=['M','F']),index=original.columns).to_csv(meta_path)
    (run/'preprocessing/scoped.json').write_text(json.dumps(dict(train_ids=['s1'],test_ids=['s2'],batch_input_log1p=False,correction_transductive=True)))
    cfg=Config(project=dict(meta_path=meta_path,cluster_column='label',out_dir=run),
        batch_correction=dict(algorithm='limma',batch_column='cohort',design_columns=['sex']))
    values=pd.DataFrame([[3.,4.],[2.,3.]],index=['a','b'],columns=['t1','t2'])
    metadata=pd.DataFrame(dict(sex=['M','F']),index=values.columns)
    target=tmp_path/'target.csv';values.to_csv(target)
    job=dict(seed=11,target=dict(input_scale='tpm',label='label',cohort='third',expression=str(target)),
             source_definition=dict(expression=str(source),metadata=str(meta_path),label='label'),
             source_job=dict(condition='limma',kwargs=dict(raw_count=False)))
    shared=tmp_path/'seed/shared';shared.mkdir(parents=True);original.to_csv(shared/'expression.csv')
    job['source_receipt']=str(tmp_path/'seed/cpu/configuration/state.json')
    monkeypatch.setattr(third,'source_prepared_inputs',lambda job:dict(sample_ids=['s1','s2']))
    calls=[]
    def correction(self,ctx):
        calls.append(1);m=pd.read_csv(ctx.cfg.project.meta_path,index_col=0)
        assert set(m.label)=={'prediction_only_unused'}
        ctx.cache['X_recorrected']=ctx.cache['full_expr'].loc[:,['t1','t2']]+.25
        d=ctx.out_dir/'limma_re-correction';d.mkdir();ctx.cache['full_expr'].to_csv(d/'limma_corrected_expression.csv')
    monkeypatch.setattr(RebatchCorrectionStep,'run',correction)
    monkeypatch.setenv('OMICLASS_ARTIFACT_ROOT',str(tmp_path/'artifacts'))
    outputs=[]
    for i in range(2):
        out=tmp_path/f'head{i}';out.mkdir();outputs.append(third.core_values(job,run,cfg,values,metadata,list(values.columns),out))
    pd.testing.assert_frame_equal(outputs[0],outputs[1],check_exact=True)
    assert len(calls)==1
    verify_shared_dependencies(tmp_path)
