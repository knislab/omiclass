"""Physical file aliases must not choose an arbitrary historical cache key."""
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from omiclass_runtime import recovery
from omiclass_runtime.io import sha256


@pytest.fixture
def aliases(tmp_path):
    preserved=tmp_path/'preserved';path=preserved/'artifacts/counts/matrix.csv'
    path.parent.mkdir(parents=True);path.write_text('g,a,b\ngene,1,2\n')
    bindings={f'/historical/run/seed_{seed}/shared/expression.csv':
              dict(path=str(path),sha256=sha256(path)) for seed in (11,61)}
    return path,dict(bindings=bindings,path_roots={'/historical/run':str(preserved)},archive=str(preserved))


def test_inverse_relocation_preserves_canonical_spelling_for_all_alias_orders(aliases):
    path,doc=aliases
    expected='/historical/run/artifacts/counts/matrix.csv'
    for bindings in (doc['bindings'],dict(reversed(list(doc['bindings'].items())))):
        case=dict(doc,bindings=bindings)
        assert recovery.plain(str(path),case)==expected
        assert recovery.plain(path,case)==Path(expected)
        resource=recovery.plain(dict(path=str(path),sha256=sha256(path)),case)
        assert resource==dict(path=expected,sha256=sha256(path))
        assert recovery.plain(resource,case)==resource


def test_single_checkout_keeps_original_physical_name(aliases):
    path,doc=aliases;doc['path_roots']={str(path.parent):str(path.parent)}
    assert recovery.plain(path,doc)==path
    assert recovery.plain(str(path),doc)==str(path)


def test_explicit_historical_name_is_not_replaced_by_another_alias(aliases):
    path,doc=aliases
    alias=path.parent/'expression.csv';alias.symlink_to(path)
    doc['bindings'][str(alias)]=dict(path=str(path),sha256=sha256(path))
    assert recovery.plain(alias,doc)==alias


def test_unproven_alias_is_a_cache_miss_not_a_training_failure(aliases,tmp_path,monkeypatch):
    from omiclass.train.execution import Store
    path,doc=aliases;doc['path_roots']={}
    with pytest.raises(recovery.AmbiguousRecoveryAlias):recovery.plain(path,doc)
    monkeypatch.setattr(recovery,'session',lambda:doc)
    monkeypatch.setenv('OMICLASS_RECOVERY_MANIFEST','a checksum-bound fixture')
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'new'))
    calls=[]
    value=Store('candidates',checkpoint=True).compute(('same science',),lambda:calls.append(1) or .5,
        legacy=lambda:(recovery.plain(path,doc),))
    assert value==.5 and calls==[1]
    assert sha256(path)==next(iter(doc['bindings'].values()))['sha256']


@pytest.mark.parametrize('damage',['checksum','mutation','conflicting_alias'])
def test_alias_integrity_errors_are_never_treated_as_cache_misses(aliases,damage):
    path,doc=aliases;expected=sha256(path)
    if damage=='checksum':expected='0'*64
    elif damage=='mutation':path.write_text('corrupt input')
    else:next(iter(doc['bindings'].values()))['sha256']='0'*64
    with pytest.raises(ValueError,match='checksum differs'):
        recovery.plain(dict(path=str(path),sha256=expected),doc)


def test_native_candidate_adapter_does_not_wrap_legitimate_aliases_as_failure(aliases,tmp_path,monkeypatch):
    from omiclass.foundation.heads import fit_native
    from omiclass.config.schema import Config
    from omiclass.train.execution import Store
    path,doc=aliases
    monkeypatch.setattr(recovery,'session',lambda:doc)
    monkeypatch.setenv('OMICLASS_RECOVERY_MANIFEST','a checksum-bound fixture')
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'new'))
    doc.update(_old_identity='old',_index={})
    class Trainer:
        def __init__(self,cfg,artifacts_dir,**kwargs):
            self.root=artifacts_dir;self.root.mkdir(parents=True);self.cv_results={}
        def run(self,X,y):
            def calculate():
                model=self.root/'fitted.joblib';joblib.dump(SimpleNamespace(classes_=np.array([0,1])),model)
                return str(model)
            try:
                model=Store('candidates',checkpoint=True).compute(('tiny boundary fixture',),calculate,
                    legacy=lambda:(recovery.plain(path,doc),))
                return SimpleNamespace(metrics=pd.DataFrame([dict(model='fixture',status='ok')]),artifact_paths={'fixture':model})
            except Exception as error:
                return SimpleNamespace(metrics=pd.DataFrame([dict(model='fixture',status='failed',error=str(error))]),artifact_paths={})
    monkeypatch.setattr('omiclass.train.trainer.Trainer',Trainer)
    cfg=Config(project={'meta_path':str(path),'cluster_column':'label','classes_names':['A','B']})
    X=pd.DataFrame([[1.],[2.]],index=['a','b'],columns=['f']);y=pd.Series([0,1],index=X.index)
    out=tmp_path/'native';out.mkdir()
    models,board=fit_native(cfg,X,y,list(X.index),out)
    assert set(models)=={'fixture'} and board.status.tolist()==['ok']
