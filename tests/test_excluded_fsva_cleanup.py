"""Excluded fSVA cleanup never fits, unpickles for discovery or touches real runs."""
import copy
from pathlib import Path

import pytest

from test_fsva_storage_retirement import case
from omiclass_runtime.benchmark_selection import restrict,is_fsva
from omiclass_runtime.fsva_exclusion_cleanup import cleanup
from omiclass_runtime.io import atomic,read,identity,sha256
from omiclass_runtime.pool_continuation import prepare,guard,certificate
from omiclass_runtime.stages import node_directory


def test_scope_covers_all_classifiers_representations_stages_and_seeds():
    nodes=[]
    for seed in (11,61,73,80,89):
        for family in ('omiclass','lr','svm','mlp','mlp_smote'):
            for stage in ('classify','normalize','extract','predict','predict-normalize','predict-extract','compare'):
                key='expression__fsva_exact__'+family
                nodes.append(dict(id=stage+':'+key+':'+str(seed),stage=stage,task='fixture',seed=seed,
                    key='opaque' if stage=='extract' else key,job=dict(id=key),dependencies=[]))
    for representation in ('full','pca','supervised','supervised_pca'):
        nodes.append(dict(id=representation,stage='extract',task='fixture',key='opaque',dependencies=[],
            job=dict(id='cellfm_20view__mean__fsva_exact__'+representation+'__lr')))
    kept=[dict(id=k,task='fixture',stage='classify',key=k,dependencies=[]) for k in
        ('expression__frozen_quantile__omiclass','expression__limma__lr','de__limma__omiclass','bulkformer__mean__none__full__mlp_smote')]
    cll=dict(id='cll',task='cll/dkfz',stage='classify',key='expression__fsva_exact__lr',dependencies=[])
    target,report=restrict(dict(nodes=nodes+kept+[cll]),exclude_fsva=True)
    assert target['nodes']==kept+[cll]
    assert len(report['fsva_excluded_stage_ids'])==len(nodes)
    assert not any(is_fsva(n) for n in target['nodes'])


def test_directory_witness_uses_nfs_identity_not_client_device(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from omiclass_runtime.fsva_exclusion_cleanup import _directory_version
    monkeypatch.setattr('omiclass_runtime.verification_cache.filesystem',lambda p,d:['nfs','server','/export'])
    actual=Path.stat;info=SimpleNamespace(st_dev=100,st_ino=9,st_size=10,st_mtime_ns=11,st_ctime_ns=12)
    def stat(path,*a,**kw):return info if path==tmp_path else actual(path,*a,**kw)
    with monkeypatch.context() as m:
        m.setattr(Path,'stat',stat)
        before=_directory_version(tmp_path);info.st_dev=200
        assert _directory_version(tmp_path)==before
        info.st_mtime_ns+=1
        assert _directory_version(tmp_path)!=before


@pytest.fixture
def excluded(case):
    original=Path(certificate(case['graph'])['producer_plan']['path'])
    old=read(original);old['nodes'][1]['dependencies']=[]
    old['identity']=identity({k:v for k,v in old.items() if k!='identity'});atomic(original,old)
    report=prepare(original,original.parent/'without-fsva',source_commit='fcdb654',execute=True,exclude_fsva=True)
    graph=read(report['manifest'])
    # The retained pipeline shares the CPU cache; only the excluded checkpoint
    # namespace is exclusively disposable. Its science/history payloads remain.
    pending=graph['nodes'][0]
    atomic(node_directory(graph['config'],pending)/'lifecycle.json',dict(cache=str(case['cache']),
        checkpoint=str(Path(graph['config']['roots']['checkpoints'])/'retained')))
    for root in (case['cache'],case['checkpoint']):
        payload=root/'preprocessing/key/value.joblib'
        atomic(payload.parent/'complete.json',dict(sha256=sha256(payload),source='fixture'))
    plan=Path(graph['config']['roots']['intermediates'])/'excluded-cleanup.json'
    keep=[case['model'],case['receipt'],node_directory(graph['config'],old['nodes'][0])/'state.json',
          case['cache']/'preprocessing/key/value.joblib',case['checkpoint']/'searches/key/value.joblib',
          Path(case['final']['path'])]
    return dict(case,graph=graph,plan=plan,keep={str(p):sha256(p) for p in keep})


def test_preview_execution_replay_and_observed_filesystem_report(excluded):
    g=excluded['graph'];report=cleanup(g,excluded['plan'])
    assert report['dry_run'] and report['references']==1 and report['corrected_blocks']==2
    assert Path(excluded['cv']['path']).exists()
    executed=cleanup(g,excluded['plan'],execute=True,settle_seconds=0)
    assert not executed['dry_run'] and 'filesystem_available_delta_bytes' in executed
    assert executed['available_after']-executed['available_before']==executed['filesystem_available_delta_bytes']
    assert not Path(excluded['cv']['path']).exists() and not Path(excluded['block']['path']).exists()
    assert not (excluded['checkpoint']/'preprocessing/key/value.joblib').exists()
    assert all(sha256(p)==sha for p,sha in excluded['keep'].items())
    guard(g)
    import joblib
    assert joblib.load(excluded['model']).predict([[0],[1]]).tolist()==[0,1]
    again=cleanup(g,excluded['plan'],execute=True,settle_seconds=0)
    assert again==executed


@pytest.mark.parametrize('damage',['payload','final','journal','new_pin','live'])
def test_changed_state_or_live_worker_prevents_any_deletion(excluded,damage):
    g=excluded['graph'];cleanup(g,excluded['plan']);lock=None
    if damage=='payload':Path(excluded['cv']['path']).write_bytes(b'changed')
    if damage=='final':Path(excluded['final']['path']).write_bytes(b'changed final')
    if damage=='journal':atomic(excluded['attempt']/'artifact_dependencies.json',dict(dependencies={}))
    if damage=='new_pin':atomic(excluded['attempt']/'extra/final_artifact_dependencies.json',dict(dependencies={}))
    if damage=='live':
        import fcntl
        lock=(Path(g['config']['roots']['results'])/'.lifecycle.lock').open('a+b')
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
    try:
        with pytest.raises((ValueError,OSError)):cleanup(g,excluded['plan'],execute=True,settle_seconds=0)
    finally:
        if lock:lock.close()
    assert Path(excluded['block']['path']).exists() and excluded['model'].exists()


def test_unknown_owners_and_unpinned_legacy_exports_are_protected(excluded):
    root=Path(excluded['graph']['config']['roots']['results'])
    atomic(root/'unknown/artifact_dependencies.json',dict(dependencies={excluded['cv']['path']:excluded['cv']}))
    report=cleanup(excluded['graph'],excluded['plan'])
    assert report['references']==0
    assert Path(excluded['cv']['path']).exists()


def test_unregistered_opaque_export_vetoes_disposal_without_unpickling(excluded):
    root=Path(excluded['graph']['config']['roots']['results'])
    (root/'unregistered-model.joblib').write_bytes(b'never unpickle this opaque export')
    report=cleanup(excluded['graph'],excluded['plan'])
    assert report['unregistered_serialized_outputs'] and report['files']==0


def test_persistent_cleanup_does_not_depend_on_login_node_scratch(excluded):
    cfg=excluded['graph']['config']
    (Path(cfg['roots']['scratch'])/'.omiclass-runtime-owner.json').unlink()
    assert cleanup(excluded['graph'],excluded['plan'])['references']==1


def test_interrupted_unlink_resumes_from_published_authority(excluded,monkeypatch):
    g=excluded['graph'];cleanup(g,excluded['plan']);original=Path.unlink;count=[]
    def interrupted(path,*a,**kw):
        if str(path) in read(excluded['plan'])['removed']:
            count.append(str(path))
            if len(count)==2:raise RuntimeError('simulated interruption')
        return original(path,*a,**kw)
    with monkeypatch.context() as m:
        m.setattr(Path,'unlink',interrupted)
        with pytest.raises(RuntimeError,match='simulated interruption'):
            cleanup(g,excluded['plan'],execute=True,settle_seconds=0)
    guard(g)
    base=Path(g['config']['roots']['artifacts'])/'fsva-retirements-v1'
    authorities=set(base.glob('*.json'))
    result=cleanup(g,excluded['plan'],execute=True,settle_seconds=0)
    assert set(base.glob('*.json'))==authorities
    assert result['files_unlinked_this_execution']>0
    assert all(sha256(p)==sha for p,sha in excluded['keep'].items())
