"""Continue a retired recovery without losing its new completions/checkpoints."""
import copy
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from test_stage_adoption import case,adopt
from test_adopted_dependencies import recovered
from omiclass_runtime import recovery,stage_adoption as adoption
from omiclass_runtime.config import activate
from omiclass_runtime.io import atomic,identity,read,sha256

REPO=Path(__file__).resolve().parents[1]
BEFORE='86ef0bb327e0ca287905902850271c8f1f78db3b'


@pytest.fixture
def retired(case,monkeypatch):
    from omiclass_runtime.provenance import source_inventory,runtime_identity
    from omiclass_runtime.stages import node_directory
    from omiclass.train import execution
    monkeypatch.setattr(execution,'_identity',None)
    git=recovery.GitSource(REPO,BEFORE)
    before={p:hashlib.sha256(git.read(p)).hexdigest() for p in source_inventory(REPO) if p in git.entries}
    target=case['target'];target['source_manifest']=before
    original=target['nodes'][0]
    fresh=dict(original,id='new-classification',key='new-classification',task='fresh-standalone')
    gpu=dict(original,id='new-extraction',key='frozen',stage='extract',backend='bulkformer',requires_gpu=True,dependencies=['ordinary'])
    failed=dict(original,id='failed',key='retry',task='failed-standalone')
    target['nodes'] += [fresh,gpu,failed]
    target['identity']=identity({k:v for k,v in target.items() if k!='identity'})
    report=adopt(case);assert report['valid'],report['errors']
    old=read(report['manifest']);certificate=read(old['config']['recovery']['manifest'])
    # Construct the pre-fix producer metadata from actual immutable Git blobs.
    cache=read(certificate['cache']['manifest']);cache['current_source']=git.inventory()
    atomic(certificate['cache']['manifest'],cache)
    certificate['cache']['sha256']=sha256(certificate['cache']['manifest'])
    atomic(old['config']['recovery']['manifest'],certificate)
    old['config']['recovery']['sha256']=sha256(old['config']['recovery']['manifest'])
    old['identity']=identity({k:v for k,v in old.items() if k!='identity'})
    atomic(report['manifest'],old)
    payload=Path(old['config']['roots']['results'])/'new-model';payload.parent.mkdir(parents=True,exist_ok=True)
    payload.write_text('already fitted classifier')
    receipt=payload.with_name('new-receipt.json');atomic(receipt,dict(files={str(payload):sha256(payload)}))
    products=Path(old['config']['roots']['artifacts'])/'new-bert';products.mkdir(parents=True)
    (products/'features.npz').write_bytes(b'completed GPU payload')
    spec={'input':'exact ordered source samples'}
    atomic(products/'product.json',dict(status='complete',request=spec,request_id=identity(spec),
        files={'features.npz':sha256(products/'features.npz')},producer={}))
    results={fresh['id']:dict(receipt=str(receipt),sha256=sha256(receipt)),
             gpu['id']:dict(products=[dict(manifest=str(products/'product.json'),sha256=sha256(products/'product.json'))])}
    for node in (fresh,gpu,failed):
        atomic(node_directory(old['config'],node)/'state.json',dict(
            status='failed' if node==failed else 'complete',node_identity=identity(node),
            source_identity=identity(before),runtime_identity=runtime_identity(old['config']),
            attempt_number=3,result=results.get(node['id'],{})))
    with activate(old['config']):
        from omiclass.train.execution import Store,key_for
        assert Store('new-checkpoint',checkpoint=True).obtain(key_for(('scientific payload',)),lambda:{'folds':3})=={'folds':3}
    preserved=[Path(report['manifest']),Path(old['config']['recovery']['manifest']),
               Path(certificate['index']['path']),Path(certificate['cache']['manifest']),
               Path(certificate['cache']['manifest']).with_name('cache-index.json'),payload,products/'features.npz']
    return dict(case=case,old=old,manifest=Path(report['manifest']),destination=case['destination'].with_name('continued'),
                before={str(p):sha256(p) for p in preserved},failed=failed)


def test_continuation_keeps_old_and_new_completions_and_checkpoint_keys(retired,monkeypatch):
    from omiclass_runtime.stages import run_node,node_directory
    result=adoption.continue_recovery(retired['manifest'],retired['destination'],source_commit=BEFORE,execute=True)
    assert result['valid'],result['errors']
    assert (result['inherited_completions'],result['new_completions'],result['remaining_stages'])==(1,2,1)
    graph=read(result['manifest']);frontier=adoption.preview(graph)
    assert frontier['current_completed']==3 and frontier['gpu_stages']==0
    monkeypatch.setattr('omiclass_runtime.stages.execute',lambda *a,**k:pytest.fail('Successful stage retrained'))
    assert run_node(graph,'new-extraction')['adoption']
    assert run_node(graph,'new-classification')['adoption']
    with activate(graph['config']):
        cache=recovery.session()
        assert cache['current_source']!=recovery.source_inventory(REPO)  # Explicit verified continuation, never silent acceptance.
        from omiclass.train.execution import Store
        assert Store('new-checkpoint',checkpoint=True).compute(('scientific payload',),lambda:pytest.fail('Checkpoint recomputed'))=={'folds':3}
    # Future retry state may change; the certificate keeps its immutable snapshot.
    state=node_directory(graph['config'],retired['failed'])/'state.json'
    atomic(state,dict(status='running',attempt_number=4))
    adoption.guard(graph,fresh=True)
    with activate(graph['config']):
        assert adoption.history(graph,retired['failed'])['history']['record']['attempt_number']==3
    script='''
import sys
sys.path.insert(0,sys.argv[1])
from omiclass_runtime.io import read
from omiclass_runtime.config import activate
from omiclass_runtime import stage_adoption,recovery
from omiclass.train.execution import Store
graph=read(sys.argv[2])
with activate(graph['config']):
    stage_adoption.guard(graph,fresh=True)
    recovery.session()
    def forbidden():raise AssertionError('New checkpoint recomputed')
    assert Store('new-checkpoint',checkpoint=True).compute(('scientific payload',),forbidden)=={'folds':3}
'''
    child=subprocess.run([sys.executable,'-I','-B','-c',script,str(REPO),result['manifest']],capture_output=True,text=True,timeout=60)
    assert child.returncode==0,child.stdout+child.stderr
    assert retired['before']=={p:sha256(p) for p in retired['before']}


@pytest.mark.parametrize('active',['worker','claim','allocation'])
def test_continuation_refuses_active_workers_or_allocations(retired,active):
    from omiclass_runtime.pool_queue import directory
    root=Path(retired['old']['config']['roots']['results'])
    path=root/'.lifecycle.lock' if active=='worker' else directory(retired['old'])/'claims/owner.lock'
    if active=='allocation':
        atomic(directory(retired['old'])/'allocations/live/status.json',{'status':'running'})
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') if active!='allocation' else open('/dev/null','rb') as held:
        if active!='allocation':fcntl.flock(held,fcntl.LOCK_SH if active=='worker' else fcntl.LOCK_EX)
        with pytest.raises(ValueError,match='active'):
            adoption.continue_recovery(retired['manifest'],retired['destination'],source_commit=BEFORE,execute=True)
    assert not retired['destination'].exists()


def test_continuation_rejects_scientific_source_changes(retired,monkeypatch):
    from omiclass_runtime import provenance
    original=provenance.source_inventory
    def altered(root):return dict(original(root),**{'omiclass/train/trainer.py':'0'*64})
    monkeypatch.setattr(provenance,'source_inventory',altered)
    with pytest.raises(ValueError,match='Unreviewed'):
        adoption.continue_recovery(retired['manifest'],retired['destination'],source_commit=BEFORE,execute=True)
    assert not retired['destination'].exists()


def test_continuation_rejects_corrupted_new_results(retired):
    payload=Path(retired['old']['config']['roots']['results'])/'new-model';payload.write_bytes(b'corrupt')
    report=adoption.continue_recovery(retired['manifest'],retired['destination'],source_commit=BEFORE,execute=True)
    assert not report['valid'] and report['errors']
    assert not retired['destination'].exists()


def test_continuation_verifies_new_classification_with_rebound_prepared_paths(recovered,tmp_path):
    from omiclass_runtime.provenance import source_inventory,runtime_identity
    from omiclass_runtime.graph import job_identity
    from omiclass_runtime.stages import node_directory
    graph=recovered['graph'];plan=recovered['plan'];job=plan['jobs'][1]
    node=dict(graph['nodes'][-1],id='new-classification',key=job['id'],job=dict(id=job['id'],signature=job_identity(job)))
    graph['nodes'].append(node)
    receipt=recovered['classifier_receipt'](plan,job['id'],.9)
    row=read(receipt);request=Path(row['attempt'])/'request.json';record=read(request)
    with activate(graph['config']):record['job']=adoption.rebind_job(plan,record['job'])
    atomic(request,record);row['artifacts']['request.json']=sha256(request);atomic(receipt,row)
    git=recovery.GitSource(REPO,BEFORE)
    graph['source_manifest']={p:hashlib.sha256(git.read(p)).hexdigest() for p in source_inventory(REPO) if p in git.entries}
    old_binding=graph['config']['recovery'];certificate=read(old_binding['manifest'])
    index=read(certificate['index']['path']);index['target_nodes'][node['id']]=node
    atomic(certificate['index']['path'],index);certificate['index']['sha256']=sha256(certificate['index']['path'])
    cache=read(certificate['cache']['manifest']);cache['current_source']=git.inventory()
    atomic(certificate['cache']['manifest'],cache);certificate['cache']['sha256']=sha256(certificate['cache']['manifest'])
    certificate['source_manifest']=graph['source_manifest'];atomic(old_binding['manifest'],certificate)
    graph['config']['recovery']['sha256']=sha256(old_binding['manifest'])
    graph['identity']=identity({k:v for k,v in graph.items() if k!='identity'})
    old_plan=tmp_path/'old.plan.json';atomic(old_plan,graph)
    atomic(node_directory(graph['config'],node)/'state.json',dict(status='complete',node_identity=identity(node),
        source_identity=identity(graph['source_manifest']),runtime_identity=runtime_identity(graph['config']),
        result=dict(receipt=str(receipt),sha256=sha256(receipt))))
    report=adoption.continue_recovery(old_plan,tmp_path/'continued',source_commit=BEFORE,execute=True)
    assert report['valid'],report['errors']
    assert (report['inherited_completions'],report['new_completions'],report['remaining_stages'])==(4,1,0)
    assert adoption.preview(read(report['manifest']))['current_completed']==5
