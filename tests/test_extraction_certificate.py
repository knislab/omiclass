import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omiclass.foundation.io import save_frame
from omiclass_runtime.io import atomic,identity,sha256,read
from omiclass_runtime.extraction_certificate import certify,contract,find


def product(tmp_path,seed,pooling='mean',offset=0):
    spec=dict(backend='bulkformer',output_kind='pooled',implementation='exact-source',
        input='exact-input',samples=['a','b'],genes=['g'],assets={'weights':'exact'},
        foundation=dict(pooling=pooling,extraction_seed=seed,seed_policy='run'),
        encoder=dict(random_state=seed,batch_size=4,device='cuda'))
    path=tmp_path/str(seed);path.mkdir()
    save_frame(path/'features.npz',pd.DataFrame(np.array([[1,2],[3,4]])+offset,index=['a','b']))
    atomic(path/'product.json',dict(status='complete',request_id=identity(spec),request=spec,
        producer={'packages':{'torch':'pinned'}},files={'features.npz':sha256(path/'features.npz')}))
    return path/'product.json'


def test_finite_seed_certification_binds_pooling_batching_and_all_witnesses(tmp_path):
    a=product(tmp_path,11);b=product(tmp_path,61)
    spec=read(a)['request'];path=tmp_path/'certified-seeds-v1'/(identity(contract(spec))+'.json')
    certify([a,b],path)
    assert find(spec,tmp_path)==a
    unseen=copy.deepcopy(spec);unseen['foundation']['extraction_seed']=73
    assert find(unseen,tmp_path) is None
    changed=copy.deepcopy(spec);changed['encoder']['batch_size']=8
    assert find(changed,tmp_path) is None
    changed=copy.deepcopy(spec);changed['foundation']['pooling']='max_mean_median'
    assert find(changed,tmp_path) is None
    b.write_text('{}')
    with pytest.raises(ValueError,match='witness changed'):find(spec,tmp_path)


def test_nonidentical_outputs_and_other_models_are_ineligible(tmp_path):
    a=product(tmp_path,11);b=product(tmp_path,61,offset=1)
    with pytest.raises(AssertionError):certify([a,b],tmp_path/'certificate.json')
    spec=read(a)['request']
    for backend in ('cellfm','bulkrnabert'):
        spec['backend']=backend
        assert find(spec,tmp_path) is None
        with pytest.raises(ValueError):contract(spec)
