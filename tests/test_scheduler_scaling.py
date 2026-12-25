"""Focused scheduler equivalence, integrity, continuation and utilization checks."""
import copy
import fcntl
import hashlib
from pathlib import Path
import random
import sys

import pytest

from omiclass_runtime.config import ROOTS,activate,load
from omiclass_runtime.io import atomic,identity,read,sha256
from omiclass_runtime.pool_index import Index,scope
from omiclass_runtime.pool_policy import fair_order
from omiclass_runtime.pool_queue import complete,execution_identity
from omiclass_runtime.stages import node_directory

REPO=Path(__file__).resolve().parents[1]
PRODUCER='797d3e3'


def test_heap_order_exactly_matches_previous_policy():
    from collections import Counter
    rng=random.Random(89)
    for _ in range(20):
        nodes=[dict(id=str(i),task=str(rng.randrange(5)),seed=rng.randrange(5),
            priority=rng.randrange(4),estimate=rng.randrange(8)) for i in range(100)]
        records={n['id']:dict(status=rng.choice(['running','failed','interrupted'])) for n in nodes}
        counts=Counter({(str(i),j):rng.randrange(8) for i in range(5) for j in range(5)})
        remaining=list(nodes);expected=[];served=counts.copy()
        while remaining:
            chosen=min(remaining,key=lambda n:(-n['priority'],
                -int(records[n['id']]['status'] in {'failed','interrupted'}),
                counts[(n['task'],n['seed'])],-n['estimate'],n['id']))
            expected.append(chosen['id']);counts[(chosen['task'],chosen['seed'])]+=1;remaining.remove(chosen)
        calls=[]
        actual=fair_order(nodes,records,served,lambda n:calls.append(n['id']) or n['priority'],lambda n:n['estimate'])
        assert [n['id'] for n in actual]==expected and len(calls)==len(nodes)


@pytest.fixture
def producer(tmp_path,monkeypatch):
    from omiclass_runtime.provenance import source_inventory,runtime_identity
    from omiclass_runtime.recovery import GitSource
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG',str(tmp_path/'unmanaged'))
    cfg=load(overrides=dict(source_root=str(REPO),roots={k:str(tmp_path/k) for k in ROOTS},
        commands={'python':sys.executable},run_tag='continuation_test',pool=dict(pools={
            'cpu':dict(kind='cpu',allocation=dict(time='00:10:00'))})),environ={})
    expression=Path(cfg['roots']['inputs'])/'matrix';expression.parent.mkdir();expression.write_bytes(b'original input')
    node=dict(id='completed',task='fixture',seed=11,stage='core',key='core',backend='cpu',availability='eligible',
        dependencies=[],reasons=[],inputs={str(expression):sha256(expression)},options={'cv_folds':3})
    pending=dict(node,id='unfinished',key='unfinished',dependencies=['completed'])
    git=GitSource(REPO,PRODUCER)
    before={p:hashlib.sha256(git.read(p)).hexdigest() for p in source_inventory(REPO) if p in git.entries}
    graph=dict(version=1,config=cfg,nodes=[node,pending],source_manifest=before,scientific_method='fixture',tasks=['fixture'],seeds=[11])
    graph['identity']=identity(graph)
    directory=Path(cfg['roots']['results']);directory.mkdir()
    model=directory/'model.json';atomic(model,dict(features=['g'],probabilities=[.125,.875]))
    receipt=directory/'receipt.json';atomic(receipt,dict(files={str(model):sha256(model)}))
    with activate(cfg):
        runtime=runtime_identity(cfg)
        from omiclass.train.execution import Store
        checkpoint=Store('fixture',checkpoint=True).compute(('same scientific settings',),lambda:{'optimizer_trials':3})
    state=node_directory(cfg,node)/'state.json'
    atomic(state,dict(node=node['id'],node_identity=identity(node),graph_identity=graph['identity'],status='complete',
        source_identity=identity(before),runtime_identity=runtime,result=dict(receipt=str(receipt),sha256=sha256(receipt))))
    manifest=Path(cfg['roots']['intermediates'])/'original.plan.json';atomic(manifest,graph)
    return dict(graph=graph,manifest=manifest,model=model,state=state,expression=expression,
        destination=manifest.parent/'continued',checkpoint=checkpoint,runtime=runtime)


def test_verified_continuation_preserves_models_provenance_budget_and_checkpoints(producer,monkeypatch):
    from omiclass_runtime.pool_continuation import prepare,guard
    from omiclass_runtime.stages import run_node
    before={p:sha256(p) for p in (producer['model'],producer['state'],producer['manifest'])}
    result=prepare(producer['manifest'],producer['destination'],source_commit=PRODUCER,execute=True)
    assert (result['total_stages'],result['verified_completed'],result['remaining_stages'])==(2,1,1)
    graph=read(result['manifest']);guard(graph)
    assert execution_identity(graph)==execution_identity(producer['graph'])
    assert all(sha256(p)==digest for p,digest in before.items())
    monkeypatch.setattr('omiclass_runtime.stages.execute',lambda *a:pytest.fail('Completed model retrained'))
    assert complete(graph,graph['nodes'][0]) and run_node(graph,'completed')['status']=='complete'
    with activate(graph['config']):
        from omiclass.train.execution import Store
        assert Store('fixture',checkpoint=True).compute(('same scientific settings',),
            lambda:pytest.fail('Optimizer checkpoint repeated'))==producer['checkpoint']
    assert graph['nodes']==producer['graph']['nodes']


@pytest.mark.parametrize('damage',['payload','input','science','dependency','active'])
def test_continuation_rejects_corruption_changed_science_missing_dependencies_and_live_workers(producer,damage):
    from omiclass_runtime.pool_continuation import prepare
    from omiclass_runtime.pool_queue import directory
    graph=producer['graph'];stream=None
    if damage=='payload':producer['model'].write_bytes(b'changed')
    if damage=='input':producer['expression'].unlink()
    if damage=='science':graph['nodes'][0]['options']['cv_folds']=4
    if damage=='dependency':
        graph['nodes'][0]['dependencies']=['unfinished']
        graph['nodes'][1]['dependencies']=[]
    if damage in {'science','dependency'}:
        graph['identity']=identity({k:v for k,v in graph.items() if k!='identity'});atomic(producer['manifest'],graph)
    if damage=='active':
        path=directory(graph)/'admission.lock';path.parent.mkdir(parents=True);stream=path.open('a+b')
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        with pytest.raises((ValueError,FileNotFoundError)):
            prepare(producer['manifest'],producer['destination'],source_commit=PRODUCER,execute=True)
    finally:
        if stream:stream.close()
    assert not producer['destination'].exists()


@pytest.mark.parametrize('damage',['write','symlink'])
def test_changed_payload_and_symlink_are_detected_without_rehashing_unchanged_files(producer,damage):
    graph=producer['graph'];index=Index(graph);index.runtime=producer['runtime']
    with scope(graph,index):
        snapshot=index.snapshot.refresh();assert snapshot.done=={'completed'}
        hashed=index.verification.hashes
        snapshot.refresh();assert index.verification.hashes==hashed
        if damage=='write':producer['model'].write_bytes(b'changed payload')
        else:
            target=producer['model'].with_name('changed.json');target.write_text('{}')
            producer['model'].unlink();producer['model'].symlink_to(target)
        # Historical readiness is a cached hint. An explicit audit (and actual
        # dependency consumption) must still reject changed scientific bytes.
        snapshot.refresh(verify_all=True)
        assert 'completed' not in snapshot.done and 'unfinished' not in snapshot.ready


def test_resource_estimates_refine_only_successful_identical_history_and_keep_safety_floors(producer):
    from omiclass_runtime.pool_dispatch import Dispatcher,history_key
    cfg=producer['graph']['config'];cfg['resources']={'default':dict(cpus=4,memory='48G',scratch_gib=4)}
    graph=copy.deepcopy(producer['graph']);graph['source_manifest']={}
    d=Dispatcher(graph,producer['manifest'],'cpu');d.history={};d.memory_history={}
    n=producer['graph']['nodes'][1]
    assert d.resource_estimate(n,'scratch')==4*1024**3
    d.scratch_history[history_key(n)]=1024**2
    d.memory_history[history_key(n)]=2*1024**3
    assert d.resource_estimate(n,'scratch')==512*1024**2
    assert d.resource_estimate(n,'memory')==12*1024**3


def test_immutable_identity_and_profile_caches_are_allocation_scoped(producer,monkeypatch):
    from omiclass_runtime import profiles
    from omiclass_runtime.pool_index import profile
    graph=producer['graph'];node=graph['nodes'][0];calls=[];original=profiles.profile
    monkeypatch.setattr(profiles,'profile',lambda c,n:calls.append(n['id']) or original(c,n))
    index=Index(graph)
    with scope(graph,index):
        for _ in range(1000):
            assert execution_identity(graph)==index.execution_id
            profile(graph['config'],node)
    assert len(calls)==1
    old=execution_identity(graph);graph['nodes'][0]['seed']=61
    assert execution_identity(graph)!=old  # No global cache of mutable API dictionaries.


def test_gpu_readiness_does_not_wait_for_unrelated_cpu_work(producer):
    from omiclass_runtime.pool_supervisor import state
    graph=producer['graph'];gpu=dict(graph['nodes'][1],id='gpu',stage='extract',backend='bulkformer',requires_gpu=True)
    graph['nodes'].append(gpu)
    graph['config']['pool']['pools']['l4']=dict(kind='gpu',allocation=dict(time='01:00:00',gpus=1))
    with scope(graph):
        result=state(graph)
    assert result['unfinished']==2 and 'l4' in result['ready_pools'] and 'cpu' in result['ready_pools']


def test_cpu_lease_service_remains_responsive_during_slow_payload_verification(producer,monkeypatch):
    import time
    from omiclass_runtime import pool_queue
    index=Index(producer['graph']);calls=[];index.verification.service=lambda:calls.append(time.monotonic())
    def slow(*a,**k):time.sleep(.18);return False
    monkeypatch.setattr(pool_queue,'_complete',slow)
    assert not index.verification.check(producer['graph']['nodes'][0],producer['runtime'])
    assert len(calls)>=2


def test_live_monitor_reports_allocated_reserved_and_busy_cpus_without_history_scan(producer):
    from omiclass_runtime.pool_queue import directory
    from omiclass_runtime.pool_report import report,terminal
    graph=producer['graph'];root=directory(graph)
    atomic(root/'allocations/a/status.json',dict(pool='cpu',hostname='server',status='running',updated_at=1,
        cpu_utilization=dict(allocated_cpus=112,reserved_cpus=96,requested_maximum_cpus=160,
            busy_cpu_equivalents=84,worker_cpu_utilization_percent=75,sample_window_seconds=5)))
    # A corrupt historical attempt must not be opened by the lightweight view.
    bad=root/'attempts/old/1.json';bad.parent.mkdir(parents=True);bad.write_text('invalid historical JSON')
    result=report(graph,live_only=True)
    assert result['cpu_servers'][0]['busy_cpu_equivalents']==84
    assert '112 allocated, 96 leased/reserved, 84.0 busy' in terminal(result)


def test_corruption_after_continuation_is_rejected_before_dependency_consumption(producer):
    from omiclass_runtime.pool_continuation import prepare,guard
    from omiclass_runtime.pool_dispatch import Dispatcher
    result=prepare(producer['manifest'],producer['destination'],source_commit=PRODUCER,execute=True)
    graph=read(result['manifest']);producer['model'].write_text('{}')
    with pytest.raises(ValueError,match='artifact changed'):
        guard(graph)
    # Startup intentionally avoids a global payload walk. The actual ready
    # consumer still verifies its ancestry before admitting scientific work.
    controller=Dispatcher(graph,Path(result['manifest']),'cpu',
        popen=lambda *a,**kw:pytest.fail('Corrupted dependency reached a worker'))
    with pytest.raises(ValueError,match='Verified upstream dependency changed'):
        controller.verify_dependencies(graph['nodes'][1])


def test_ready_classification_takes_priority_over_excess_gpu_prefetch(producer):
    from omiclass_runtime.pool_dispatch import Dispatcher
    graph=copy.deepcopy(producer['graph']);graph['source_manifest']={}
    cfg=graph['config'];cfg['pool']['pools']['gpu']=dict(kind='gpu',allocation=dict(time='01:00:00',gpus=2))
    cfg['resources']=dict(stages={'normalize':{'priority':250}},classifiers={'lr':{'priority':10}})
    compute=dict(graph['nodes'][1],id='compute',stage='classify',classifier='lr')
    normalize=dict(compute,id='normalize',stage='normalize')
    gpus=[dict(compute,id='gpu'+str(i),stage='extract',backend='bulkformer',requires_gpu=True) for i in range(4)]
    graph['nodes']=[graph['nodes'][0],compute,normalize,*gpus]
    d=Dispatcher(graph,producer['manifest'],'cpu');d.history={}
    d.index.snapshot.change('completed',True)
    with scope(graph,d.index):
        assert d.ready([normalize,compute])[0]['id']=='compute'
        d.index.snapshot.change('gpu0',True)
        assert d.ready([normalize,compute])[0]['id']=='normalize'


def test_live_claims_do_not_trigger_more_paid_pools_and_unlocked_claims_can_resume(producer):
    from omiclass_runtime.pool_supervisor import state
    from omiclass_runtime.pool_queue import directory
    graph=producer['graph'];key=graph['nodes'][1]['id'];pool=directory(graph)
    path=pool/'claims'/(identity(key)+'.lock');path.parent.mkdir(parents=True)
    atomic(pool/'live-index.json',{key:identity(key)})
    with path.open('a+b') as stream,scope(graph):
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=state(graph)
        assert result['useful']==1 and not result['ready_pools']
    with scope(graph):assert state(graph)['ready_pools']==['cpu']
