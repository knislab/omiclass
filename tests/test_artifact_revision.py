import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from skopt import BayesSearchCV
from skopt.space import Integer

from omiclass.config.schema import Config
from omiclass.train.preprocessing import TrainingPreprocessor
from omiclass.train.scoped import PartitionClassifier
from omiclass.train.execution import fit_search, Store
from omiclass.utils.artifacts import put, get, durable_dump, pack_provenance, expand_provenance


def data():
    X = pd.DataFrame(np.random.RandomState(11).normal(size=(36,12)),
                     index=[f'p{i}' for i in range(36)],columns=[f'g{i}' for i in range(12)])
    return X,pd.Series([0,1]*18,index=X.index)


def test_immutable_checksum_and_provenance(tmp_path,monkeypatch):
    monkeypatch.setenv('OMICLASS_ARTIFACT_ROOT',str(tmp_path/'cas'))
    x = {'genes':[f'g{i}' for i in range(1000)]}
    a = pack_provenance(x);b=pack_provenance(x)
    assert a==b and len(list((tmp_path/'cas').rglob('*.joblib')))==1
    assert expand_provenance(a)==x
    h=put(np.arange(24).reshape(6,4));np.testing.assert_equal(get(h,mmap=True),np.arange(24).reshape(6,4))
    p=Path(h['path']);p.chmod(0o644);p.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='changed'):get(h)


def test_export_drops_only_unused_calibration_prototype(tmp_path,monkeypatch):
    X,y=data()
    cfg=Config(project=dict(meta_path=tmp_path/'meta.csv',cluster_column='class',out_dir=tmp_path),
               runtime=dict(log_transform=False))
    prep=TrainingPreprocessor(cfg,raw_expression=X.T,metadata=pd.DataFrame(index=X.index))
    base=PartitionClassifier(RandomForestClassifier(n_estimators=3,random_state=11),prep)
    model=CalibratedClassifierCV(base,cv=2,ensemble=False).fit(X,y)
    before=model.predict_proba(X)
    plain=tmp_path/'plain.joblib';slim=tmp_path/'slim.joblib'
    joblib.dump(model,plain);durable_dump(model,slim)
    loaded=joblib.load(slim)
    assert loaded.estimator.preprocessor.raw_expression is None
    assert model.estimator.preprocessor.raw_expression is prep.raw_expression
    np.testing.assert_array_equal(before,loaded.predict_proba(X))
    assert slim.stat().st_size < plain.stat().st_size
    # Worker transport retains raw inputs: this is NOT the export boundary.
    worker=joblib.loads if hasattr(joblib,'loads') else None
    joblib.dump(base,tmp_path/'worker.joblib')
    assert joblib.load(tmp_path/'worker.joblib').preprocessor.raw_expression is not None


def test_completed_search_keeps_trace_and_resumes_without_fit(tmp_path,monkeypatch):
    X,y=data();monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'checkpoints'))
    def search():return BayesSearchCV(RandomForestClassifier(random_state=11),
        {'n_estimators':Integer(2,4)},n_iter=2,cv=StratifiedKFold(2,shuffle=True,random_state=11),
        random_state=11,refit=False,n_jobs=2)
    first=fit_search(search(),X,y)
    files=list((tmp_path/'checkpoints'/'searches').glob('*/value.joblib'));assert len(files)==1
    saved=joblib.load(files[0]);assert 'optimizer_results_' not in saved
    assert len(saved['cv_results_']['params'])==2 and saved['search_provenance_']['training_ids']==X.index.tolist()
    second=search();monkeypatch.setattr(second,'fit',lambda *a,**k:pytest.fail('unexpected fit'))
    fit_search(second,X,y)
    assert first.best_params_==second.best_params_
    np.testing.assert_array_equal(first.cv_results_['mean_test_score'],second.cv_results_['mean_test_score'])


def test_ranking_cache_keeps_population_labels_and_settings(tmp_path,monkeypatch):
    import omiclass.train.cv_engine as cv
    X,y=data();monkeypatch.setenv('OMICLASS_CACHE_ROOT',str(tmp_path/'cache'))
    splits=list(StratifiedKFold(3,shuffle=True,random_state=11).split(X,y))
    original=cv._feature_rank_uncached;calls=[]
    def audited(*a,**k):calls.append(1);return original(*a,**k)
    monkeypatch.setattr(cv,'_feature_rank_uncached',audited)
    builder=lambda:RandomForestClassifier(n_estimators=3,random_state=11)
    a=cv._feature_rank_by_importance(builder,X,y,{},splits)
    b=cv._feature_rank_by_importance(builder,X,y,{},splits)
    np.testing.assert_equal(a,b);assert len(calls)==1
    cv._feature_rank_by_importance(builder,X,y[::-1].set_axis(X.index),{},splits)
    assert len(calls)==2
    cfg=Config(project=dict(meta_path=tmp_path/'m',cluster_column='class',out_dir=tmp_path))
    fs=cfg.runtime.feature_selection.model_copy(update=dict(min_features=10,max_features=10))
    prototype=PartitionClassifier(builder(),feature_cfg=fs)
    assert cv.equivalent_fractions(prototype,[.1,.2,.3],X,y,splits,fs)==[.1]
    unseeded=lambda:RandomForestClassifier(n_estimators=2)
    cv._feature_rank_by_importance(unseeded,X,y,{},splits)
    cv._feature_rank_by_importance(unseeded,X,y,{},splits)
    assert len(calls)==4  # Unseeded fitting must advance its RNG on every request.
    assert cv.equivalent_fractions(PartitionClassifier(unseeded(),feature_cfg=fs),[.1,.2,.3],X,y,splits,fs)==[.1,.2,.3]


def test_old_inline_checkpoint_alias_remains_readonly(tmp_path,monkeypatch):
    from omiclass.train.execution import source_identity,key_for,digest
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'new'))
    payload=('same scientific payload',[1,2,3])
    key=key_for(payload);legacy=tmp_path/'legacy';legacy.mkdir()
    path=legacy/'value.joblib';joblib.dump({'best_params_':{'x':3},'optimizer_results_':['legacy optional state']},path)
    sha=digest(path);(legacy/'complete.json').write_text(json.dumps(dict(source='legacy-source',sha256=sha)))
    manifest=tmp_path/'aliases.json';manifest.write_text(json.dumps(dict(format_version=1,new_source_identity=source_identity(),
        entries=[dict(namespace='searches',new_key=key,path=str(path),old_source_identity='legacy-source',
                      sha256=sha,scientific_payload_verified=True)])))
    before={p:p.read_bytes() for p in legacy.iterdir()}
    monkeypatch.setenv('OMICLASS_VERIFIED_CACHE_ALIASES',str(manifest))
    monkeypatch.setenv('OMICLASS_VERIFIED_CACHE_ALIASES_SHA256',digest(manifest))
    result=Store('searches',checkpoint=True).compute(payload,lambda:pytest.fail('Unexpected recomputation'))
    assert result['best_params_']=={'x':3} and before=={p:p.read_bytes() for p in legacy.iterdir()}
    assert not (legacy/'lock').exists()


def test_release_requires_whole_seed_verification_and_usable_exports():
    from omiclass.train.lifecycle import release_eligibility
    assert release_eligibility({}, {})['eligible'] is False
    assert release_eligibility(dict(entire_seed_complete=True,artifacts_fully_reverified=True,
        shared_inputs_verified=False),{})['eligible'] is False


def test_corrected_matrix_shares_only_matching_values_and_design(tmp_path,monkeypatch):
    import omiclass.foundation.extraction as extraction
    cfg=Config(project=dict(meta_path=tmp_path/'m',cluster_column='class',out_dir=tmp_path),
        foundation=dict(enabled=True,model='bulkformer',representation='full',pooling='mean',
                        correction='limma',allow_transductive_correction=True),
        batch_correction=dict(algorithm='limma',batch_column='batch',design_columns=['sex']))
    frame=pd.DataFrame(np.arange(12,dtype=float).reshape(3,4),index=list('abc'),columns=list('wxyz'))
    meta=pd.DataFrame(dict(batch=['A','A','B','B'],sex=['M','F','M','F'],class_=[0,1,0,1]),index=frame.columns)
    monkeypatch.setenv('OMICLASS_ARTIFACT_ROOT',str(tmp_path/'artifacts'))
    calls=[]
    def correction(frame,cfg,out,metadata):
        calls.append(1);(out/'limma').mkdir();frame.to_csv(out/'limma/corrected.csv');return frame+0.123456789012345
    monkeypatch.setattr(extraction,'_correct_input_uncached',correction)
    results=[]
    for i in range(2):
        out=tmp_path/f'out{i}';out.mkdir()
        results.append(extraction.correct_input(frame,cfg,out,meta.assign(class_=[9,9,9,9] if i else [0,1,0,1])))
    assert len(calls)==1
    pd.testing.assert_frame_equal(results[0],results[1],check_exact=True)
    pd.testing.assert_frame_equal(results[0],frame+0.123456789012345,check_exact=True)
    changed=meta.copy();changed.loc['w','sex']='F';out=tmp_path/'out2';out.mkdir()
    extraction.correct_input(frame,cfg,out,changed);assert len(calls)==2


def test_three_heads_share_one_extraction_and_fail_on_changed_audit(tmp_path,monkeypatch):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'full_runs'))
    import model_worker as worker
    from omiclass.foundation.extraction import Extraction
    from omiclass.foundation.io import load_frame,save_shared_frame
    from _shared import verification
    monkeypatch.setattr(worker,'owned',lambda p:Path(p).resolve())
    monkeypatch.setattr(worker,'atomic',lambda p,x:Path(p).write_text(json.dumps(x)))
    from contextlib import contextmanager
    @contextmanager
    def no_lock(p):yield
    monkeypatch.setattr(worker,'lock',no_lock)
    import omiclass.foundation.assets as assets
    monkeypatch.setattr(assets,'encoder_identities',lambda cfg:{'test':'deterministic_fixture'})
    counts=pd.DataFrame(np.arange(24).reshape(6,4),index=[f'g{i}' for i in range(6)],columns=list('abcd'))
    cfg=Config(project=dict(meta_path=tmp_path/'m',cluster_column='class',out_dir=tmp_path),
               foundation=dict(enabled=True,model='bulkformer',representation='full',pooling='mean'))
    calls=[]
    def extract(counts,cfg,out,metadata=None,**options):
        calls.append(1);out.mkdir(parents=True)
        (out/'audit.npz').write_bytes(b'canonical audit bytes')
        return Extraction(pd.DataFrame(np.ones((4,3)),index=counts.columns),{'fixture':True})
    cached=worker.cached_extraction(extract,tmp_path/'cache')
    products=[]
    for i,head in enumerate(['lr','svm','omiclass']):
        cfg.foundation.classifier=head
        result=cached(counts,cfg,tmp_path/f'head{i}')
        save_shared_frame(tmp_path/f'head{i}'/'features.npz',result.shared_payload)
        pd.testing.assert_frame_equal(load_frame(tmp_path/f'head{i}'/'features.npz'),result.features)
        assert not (tmp_path/f'head{i}'/'audit.npz').exists()
        products.append(result.shared_payload)
    assert len(calls)==1 and products[0]==products[1]==products[2]
    verification.verify_shared_dependencies(tmp_path)
    audit=next((tmp_path/'cache').rglob('audit.npz'));audit.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):verification.verify_shared_dependencies(tmp_path)


def test_reference_input_has_one_physical_copy_and_per_seed_training_ids(tmp_path,monkeypatch):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'full_runs'))
    from _shared import common
    monkeypatch.setattr(common,'HOME',tmp_path)
    from _shared.references import prepare_input
    from _shared.verification import verify_shared_dependencies
    source=tmp_path/'source.csv'
    values=pd.DataFrame([[1.,2.,3.,4.],[4.,3.,2.,1.]],index=['a','b'],columns=list('wxyz'))
    values.to_csv(source);shared=tmp_path/'shared';shared.mkdir()
    cfg=Config(project=dict(meta_path=tmp_path/'meta',cluster_column='class',out_dir=tmp_path))
    monkeypatch.setenv('OMICLASS_ARTIFACT_ROOT',str(tmp_path/'artifacts'))
    inodes=[]
    for i,train in enumerate([list('wx'),list('wy')]):
        test=[x for x in values.columns if x not in train]
        (shared/'split.json').write_text(json.dumps(dict(train_index=train,test_index=test)))
        local=cfg.model_copy(deep=True);directory=tmp_path/f'job{i}'
        local.batch_correction.training_samples_path=directory/'train_ids.txt'
        job=dict(expression=str(directory/'log1p_tpm.csv'),normalization_source=str(source),normalization_input_scale='log1p_tpm')
        prepare_input(dict(shared=str(shared)),job,local)
        inodes.append((directory/'log1p_tpm.csv').stat().st_ino)
        assert local.batch_correction.training_samples_path.read_text().splitlines()==train
        pd.testing.assert_frame_equal(pd.read_csv(job['expression'],index_col=0),values)
    assert inodes[0]==inodes[1]
    verify_shared_dependencies(tmp_path)
