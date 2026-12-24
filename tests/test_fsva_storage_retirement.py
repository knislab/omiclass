"""Focused filesystem admission and quiescent fSVA dependency retirement."""
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import pytest

from omiclass_runtime.config import ROOTS,load,activate
from omiclass_runtime.io import atomic,identity,read,sha256
from omiclass_runtime.pool_queue import Queue,complete
from omiclass_runtime.pool_continuation import prepare,guard
from omiclass_runtime.profiles import GIB,reservation
from omiclass_runtime.stages import initialize,node_directory
from omiclass_runtime.fsva_retirement import retire

REPO=Path(__file__).resolve().parents[1]


def test_filesystem_admission_ignores_inode_cap_and_charges_all_live_reservations(tmp_path):
    config={'roots':{},'pool':{'storage':{'admission':'filesystem','budget_gib':1,'minimum_free_gib':100}}}
    queue=object.__new__(Queue);queue.config=config
    live=[{'reservation':{'persistent':20*GIB}},{'reservation':{'persistent':30*GIB}}]
    ledger={'allocated_bytes':900*GIB,'measurement_errors':68}
    assert queue.storage_room(live,10*GIB,current=ledger,free=160*GIB)[0]
    assert queue.storage_room(live,10*GIB,current=ledger,free=160*GIB-1)[1]=='persistent_free_space'
    assert queue.storage_room([],current={'initializing':True},free=101*GIB)[0]
    config['pool']['storage']['admission']='ledger'
    assert queue.storage_room([],current=ledger,free=500*GIB)[1]=='persistent_budget'


def test_diagnostic_read_failure_does_not_block_filesystem_admission(tmp_path,monkeypatch):
    queue=object.__new__(Queue);queue.root=tmp_path
    queue.config={'pool':{'storage':{'admission':'filesystem'}}}
    (tmp_path/'storage.json').write_text('broken diagnostic snapshot')
    assert queue.storage()['diagnostic_unavailable']
    monkeypatch.setattr('omiclass_runtime.pool_queue.disk_usage',lambda p:(_ for _ in ()).throw(OSError('NFS unavailable')))
    queue.config['roots']={k:str(tmp_path) for k in ('results','intermediates','artifacts','cache','checkpoints','logs')}
    with pytest.raises(OSError):queue.storage_room([],current={},free=None)


def test_filesystem_mode_does_not_wait_for_initial_diagnostic_walk(tmp_path,monkeypatch):
    from omiclass_runtime.storage_ledger import Ledger
    monkeypatch.setattr(Ledger,'reconcile',lambda self:pytest.fail('Synchronous diagnostic inventory'))
    monkeypatch.setattr('threading.Thread.start',lambda self:None)
    queue=object.__new__(Queue);queue.root=tmp_path;queue.config={'pool':{'storage':{'admission':'filesystem'}}}
    ledger=Ledger(queue)
    try:assert not ledger.initialized and ledger.thread is not None
    finally:ledger.owner.close()


@pytest.mark.parametrize('family,minimum',[('lr',64),('omiclass',128)])
def test_compact_graph_fsva_reservation_corrects_old_small_estimates(family,minimum):
    config={'resources':{'default':{'persistent_gib':.5}}}
    node=dict(stage='classify',task='fixture',backend='cpu',id='fixture',
              key='expression__fsva_exact__'+family,classifier=family,job={'id':'compact'})
    assert reservation(config,node)['persistent']==minimum*GIB
    node['key']='expression__none__'+family
    assert reservation(config,node)['persistent']==.5*GIB


@pytest.fixture
def case(tmp_path,monkeypatch):
    from omiclass_runtime.provenance import source_inventory,runtime_identity
    from omiclass_runtime.recovery import GitSource
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG',str(tmp_path/'unmanaged'))
    cfg=load(overrides=dict(source_root=str(REPO),roots={k:str(tmp_path/k) for k in ROOTS},
        commands={'python':sys.executable},run_tag='retirement',pool=dict(storage={'budget_gib':900},pools={
            'cpu':dict(kind='cpu',allocation=dict(time='00:10:00'))})),environ={})
    initialize(cfg)
    artifacts=Path(cfg['roots']['artifacts']);root=Path(cfg['roots']['results'])
    def blob(kind,data):
        digest=hashlib.sha256(data).hexdigest();path=artifacts/kind/(digest+'.joblib')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        return dict(format='omiclass-artifact-v1',path=str(path),sha256=digest)
    cv=blob('fsva-references',b'CV training state')
    final=blob('fsva-references',b'final prediction reference')
    block=blob('fsva-corrected-blocks',b'CV corrected values')
    final_block=blob('fsva-corrected-blocks',b'final corrected values')
    atomic(artifacts/'fsva-fit-keys/cv.json',cv)
    atomic(artifacts/'fsva-fit-keys/final.json',final)
    for name,ref,values in [('cv',cv,block),('final',final,final_block)]:
        doc=dict(reference_sha256=ref['sha256'],blocks={values['sha256']:values},entries={})
        doc['content_sha256']=hashlib.sha256(json.dumps(doc,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        atomic(artifacts/'fsva-correction-indices-v1'/(name+'.json'),doc)
    node=dict(id='completed',task='fixture',seed=11,stage='classify',key='expression__fsva_exact__lr',
              backend='cpu',availability='eligible',dependencies=[],reasons=[],inputs={})
    pending=dict(node,id='unfinished',stage='core',key='pending',dependencies=['completed'])
    git=GitSource(REPO,'fcdb654')
    before={p:hashlib.sha256(git.read(p)).hexdigest() for p in source_inventory(REPO) if p in git.entries}
    graph=dict(version=1,config=cfg,nodes=[node,pending],source_manifest=before,tasks=['fixture'],seeds=[11])
    graph['identity']=identity(graph)
    attempt=root/'fixture/cpu/config/attempt_0001';run=attempt/'output';run.mkdir(parents=True)
    import joblib
    from sklearn.tree import DecisionTreeClassifier
    model=run/'model.joblib'
    joblib.dump(DecisionTreeClassifier(max_depth=1,random_state=11).fit([[0],[1]],[0,1]),model)
    atomic(run/'classification.json',{'models':{'lr':'model.joblib'}})
    atomic(run/'export_verification.json',{'lr':dict(path='model.joblib',loaded=True,predicted=True,
        sample_ids=['heldout'],refitted=False,max_probability_difference=0,sha256=sha256(model))})
    atomic(attempt/'artifact_dependencies.json',{'dependencies':{h['path']:h for h in (cv,final)}})
    atomic(attempt/'final_artifact_dependencies.json',{'dependencies':{final['path']:final}})
    atomic(attempt/'worker_result.json',dict(status='complete',out_dir=str(run)))
    receipt=root/'fixture/cpu/config/state.json'
    atomic(receipt,dict(status='complete',fingerprint='fixture',attempt=str(attempt),
        worker_result_sha256=sha256(attempt/'worker_result.json'),
        artifacts={str(p.relative_to(attempt)):sha256(p) for p in attempt.rglob('*') if p.is_file()}))
    cache=Path(cfg['roots']['cache'])/'closed';checkpoint=Path(cfg['roots']['checkpoints'])/'closed'
    for path in (cache,checkpoint):
        atomic(path/'preprocessing/key/complete.json',{'sha256':'fixture'})
        (path/'preprocessing/key/value.joblib').write_bytes(b'completed checkpoint with CV handle')
        (path/'preprocessing/key/lock').touch()
    atomic(checkpoint/'searches/key/complete.json',{'sha256':'retained search history'})
    (checkpoint/'searches/key/value.joblib').write_bytes(b'ordered Bayesian proposals and fold scores')
    atomic(node_directory(cfg,node)/'lifecycle.json',dict(cache=str(cache),checkpoint=str(checkpoint)))
    with activate(cfg):runtime=runtime_identity(cfg)
    atomic(node_directory(cfg,node)/'state.json',dict(status='complete',node_identity=identity(node),
        source_identity=identity(before),runtime_identity=runtime,graph_identity=graph['identity'],
        result={'receipt':str(receipt),'sha256':sha256(receipt)}))
    original=Path(cfg['roots']['intermediates'])/'original.plan.json';atomic(original,graph)
    result=prepare(original,original.parent/'successor',source_commit='fcdb654',execute=True,filesystem_storage=True)
    graph=read(result['manifest'])
    return dict(graph=graph,manifest=Path(result['manifest']),cv=cv,final=final,block=block,final_block=final_block,
        model=model,receipt=receipt,attempt=attempt,cache=cache,checkpoint=checkpoint,
        originals={str(p):sha256(p) for p in (model,receipt,original,node_directory(cfg,node)/'state.json')})


def test_retirement_dry_run_then_execute_preserves_results_and_continuation(case):
    graph=case['graph'];guard(graph)
    storage=graph['config']['pool']['storage']
    assert storage['admission']=='filesystem' and storage['minimum_free_gib']==100 and 'budget_gib' not in storage
    planned=retire(graph)
    assert planned['references']==1 and planned['corrected_blocks']==1 and planned['logical_bytes']>0
    assert Path(case['cv']['path']).is_file() and case['model'].is_file()
    result=retire(graph,execute=True)
    assert Path(result['certificate']).is_file() and not Path(case['cv']['path']).exists()
    assert not Path(case['block']['path']).exists()
    assert Path(case['final']['path']).is_file() and Path(case['final_block']['path']).is_file()
    assert not (case['cache']/'preprocessing/key/complete.json').exists()
    assert (case['cache']/'preprocessing/key/lock').is_file()
    assert (case['checkpoint']/'searches/key/value.joblib').read_bytes()==b'ordered Bayesian proposals and fold scores'
    import joblib
    replay=joblib.load(case['model'])
    assert replay.predict([[0],[1]]).tolist()==[0,1]
    assert replay.predict_proba([[0],[1]]).tolist()==[[1.,0.],[0.,1.]]
    assert all(sha256(p)==d for p,d in case['originals'].items())
    guard(graph)  # Original continuation witnesses intentionally absent, certified.
    assert complete(graph,graph['nodes'][0])  # No completed configuration is retrained.
    assert retire(graph)['references']==0  # Idempotent, no missing-handle failure.


@pytest.mark.parametrize('damage',['model','cv','block','index','live'])
def test_corruption_or_live_worker_never_authorizes_deletion(case,damage):
    graph=case['graph'];cfg=graph['config'];stream=None
    if damage=='model':case['model'].write_bytes(b'corrupted model')
    if damage in {'cv','block'}:Path(case[damage]['path']).write_bytes(b'corrupted reference')
    if damage=='index':
        p=Path(cfg['roots']['artifacts'])/'fsva-correction-indices-v1/cv.json'
        doc=read(p);doc['entries']={'altered':True};atomic(p,doc)
    if damage=='live':
        p=Path(cfg['roots']['results'])/'.lifecycle.lock';p.touch();stream=p.open('rb');fcntl.flock(stream,fcntl.LOCK_SH)
    try:
        with pytest.raises((ValueError,OSError)):retire(graph,execute=True)
    finally:
        if stream:stream.close()
    assert Path(case['cv']['path']).exists() and Path(case['final']['path']).exists()


@pytest.mark.parametrize('shared_cache',[False,True,'nested'])
def test_unfinished_recovery_and_shared_caches_are_protected(case,shared_cache):
    graph=case['graph'];cfg=graph['config'];pending=graph['nodes'][1]
    directory=node_directory(cfg,pending)
    cache=case['cache'] if shared_cache else Path(cfg['roots']['cache'])/'unfinished'
    if shared_cache=='nested':cache=cache/'unfinished-child'
    atomic(directory/'lifecycle.json',dict(cache=str(cache),checkpoint=str(Path(cfg['roots']['checkpoints'])/'unfinished')))
    atomic(directory/'state.json',{'status':'interrupted'})
    if not shared_cache:
        atomic(directory/'artifact_dependencies.json',{'dependencies':{case['cv']['path']:case['cv']}})
    assert retire(graph,execute=True)['references']==0
    assert Path(case['cv']['path']).is_file() and Path(case['block']['path']).is_file()


def test_retirement_certificate_and_final_evidence_cannot_mask_corruption(case):
    graph=case['graph'];result=retire(graph,execute=True)
    Path(result['certificate']).write_text('{}')
    with pytest.raises(ValueError):guard(graph)
    assert not complete(graph,graph['nodes'][0])
