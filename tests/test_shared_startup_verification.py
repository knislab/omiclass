"""Focused cross-allocation startup, consumption integrity and input reuse."""
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import os
from pathlib import Path
import signal
import time

import pytest

from test_scheduler_scaling import producer,PRODUCER
from test_allocation_pool import config,graph as pool_graph,node as pool_node
from omiclass_runtime.config import activate
from omiclass_runtime.io import atomic,identity,read,sha256
from omiclass_runtime.pool_index import Index,scope
from omiclass_runtime.pool_verify import Verification,generation
from omiclass_runtime.pool_continuation import prepare
from omiclass_runtime.stages import node_directory
from omiclass_runtime.verification_cache import Shared,portable


def test_nfs_versions_share_across_clients_but_not_exports_or_file_versions(monkeypatch):
    from omiclass_runtime import verification_cache as cache
    monkeypatch.setattr(cache,'_mounts',[(Path('/export'),'nfs','server:/dataset')])
    first=('/export/result',11,42,100,1000,1001)
    second=('/export/result',99,42,100,1000,1001)
    assert portable(first)==portable(second)
    assert portable(first)!=portable((*second[:-1],1002))
    assert portable(('/local/result',11,42,100,1000,1001))!=portable(('/local/result',99,42,100,1000,1001))
    original=portable(first)
    monkeypatch.setattr(cache,'_mounts',[(Path('/export'),'nfs','different-server:/dataset')])
    assert portable(second)!=original


def test_fresh_allocation_reuses_verified_payloads_and_rejects_changed_bytes(producer,monkeypatch):
    graph=producer['graph'];node=graph['nodes'][0]
    first=Verification(graph);assert first.check(node,producer['runtime']) and first.hashes>0
    second=Verification(graph)
    monkeypatch.setattr('omiclass_runtime.pool_queue._complete',lambda *a,**k:pytest.fail('Unchanged scientific payloads reverified'))
    assert second.check(node,producer['runtime']) and second.hashes==0 and second.shared_stage_hits==1
    # A generation change requires the ordinary full verifier, never a blind hit.
    producer['model'].write_bytes(b'changed scientific payload')
    second.begin()
    assert not second.check(node,producer['runtime'])


def test_same_payload_is_hashed_once_across_concurrent_verifiers(producer):
    graph=producer['graph'];path=producer['model'];stamp=generation(path);calls=[]
    def request(_):
        cache=Shared(graph)
        def calculate():calls.append(1);time.sleep(.08);return sha256(path)
        return cache.digest(path,stamp,calculate)
    with ThreadPoolExecutor(max_workers=6) as pool:values=list(pool.map(request,range(6)))
    assert values==[sha256(path)]*6 and len(calls)==1


def test_seed_old_certificates_only_for_exact_local_generations(producer):
    cache=Shared(producer['graph']);path=str(producer['model']);stamp=generation(path)
    cache.seed({path:{'generation':stamp,'sha256':sha256(path)}})
    assert cache.digest(path,stamp,lambda:pytest.fail('Previously attested file rehashed'))==sha256(path)
    foreign=list(stamp);foreign[1]+=1
    cache.seed({path:{'generation':foreign,'sha256':'untrusted foreign-device digest'}})
    assert cache.digest(path,stamp,lambda:pytest.fail('Valid proof overwritten'))==sha256(path)


def test_changed_or_corrupt_verification_evidence_fails_closed(producer):
    checker=Verification(producer['graph']);node=producer['graph']['nodes'][0]
    assert checker.check(node,producer['runtime'])
    path=checker.shared.path(node);doc=read(path);doc['data']['runtime']='altered';atomic(path,doc)
    with pytest.raises(ValueError,match='evidence changed'):
        Verification(producer['graph']).check(node,producer['runtime'],shallow=True)


def test_consumer_rechecks_changed_dependency_before_any_work(producer):
    from omiclass_runtime.pool_dispatch import Dispatcher
    graph=producer['graph'];first=Verification(graph)
    assert first.check(graph['nodes'][0],producer['runtime'])
    producer['model'].write_bytes(b'corrupted after verified readiness')
    dispatcher=Dispatcher(graph,producer['manifest'],'cpu')
    with pytest.raises(ValueError,match='upstream dependency changed'):
        dispatcher.verify_dependencies(graph['nodes'][1])


def test_initialization_is_visible_and_usr1_stops_before_runtime_guard(config,tmp_path,monkeypatch):
    from omiclass_runtime.pool_dispatch import Dispatcher
    from omiclass_runtime.pool_queue import directory
    graph=pool_graph(config,[pool_node('must-not-execute')]);before=signal.getsignal(signal.SIGUSR1)
    def guarded(_):
        status=read(next((directory(graph)/'allocations').glob('*/status.json')))
        assert status['status']=='initializing' and status['initialization_phase']=='source_and_runtime'
        assert status['cpu_utilization']['reserved_cpus']==0
        os.kill(os.getpid(),signal.SIGUSR1)
    monkeypatch.setattr('omiclass_runtime.stage_adoption.guard',guarded)
    result=Dispatcher(graph,tmp_path/'plan.json','cpu').run()
    assert result['status']=='drained' and result['wait_reason']=='startup_signal'
    assert signal.getsignal(signal.SIGUSR1)==before
    assert not node_directory(config,graph['nodes'][0]).exists()


def test_replacement_snapshot_22130_nodes_does_not_open_historical_payloads(producer,monkeypatch):
    graph=copy.deepcopy(producer['graph']);template=graph['nodes'][0];states=[]
    # One shared scientific result, 2041 independently certified completions and
    # the real benchmark's graph size. No training or dataset reads are needed.
    graph['nodes']=[dict(template,id=str(i),key=str(i),dependencies=[]) for i in range(22130)]
    graph['identity']=identity({k:v for k,v in graph.items() if k!='identity'})
    cache=Shared(graph)
    for node in graph['nodes'][:2041]:
        path=node_directory(graph['config'],node)/'state.json'
        atomic(path,dict(status='complete',node_identity=identity(node)))
        cache.save(node,producer['runtime'],generation(path),{str(producer['model']):generation(producer['model'])})
    monkeypatch.setattr('omiclass_runtime.pool_queue._complete',lambda *a,**kw:pytest.fail('Global scientific payload verification'))
    started=time.monotonic();index=Index(graph);index.runtime=producer['runtime']
    with scope(graph,index):snapshot=index.snapshot.refresh()
    elapsed=time.monotonic()-started
    assert len(snapshot.done)==2041 and len(snapshot.ready)==20089 and index.verification.hashes==0
    print(f'22130 nodes / 2041 historical completions, warm replacement snapshot: {elapsed:.3f}s; historical payload bytes hashed: 0')


@pytest.fixture
def historical_context(producer,monkeypatch):
    from omiclass_runtime.catalogue import bootstrap
    bootstrap(producer['graph']['config'])
    inputs=importlib.import_module('_shared.inputs');common=importlib.import_module('_shared.common')
    graph=producer['graph'];cfg=graph['config'];node=graph['nodes'][0]
    node['stage']='prepare'
    definition=dict(expression=str(producer['expression']),metadata='fixture metadata path',label='label',
                    split={'kind':'fixed'},classes=['a','b'])
    shared=Path(cfg['roots']['results'])/'shared';shared.mkdir()
    matrix=shared/'expression.csv';matrix.write_bytes(b'original prepared matrix')
    sources={str(producer['expression']):{'sha256':sha256(producer['expression']),'bytes':producer['expression'].stat().st_size}}
    plan=dict(task='fixture',definition=definition,seed=11,shared=str(shared),jobs=[])
    implementation=common.identity({p:d for p,d in graph['source_manifest'].items() if p.startswith(('omiclass/','full_runs/_shared/'))})
    context=dict(identity=common.identity(dict(task=definition,seed=11,inputs=sources,implementation=implementation)),
                 source_identities=sources,prepared_hashes={str(matrix):sha256(matrix)})
    path=shared/'context.json';atomic(path,context)
    from omiclass_runtime.pool_queue import directory
    from omiclass_runtime.pool_continuation import INPUT_IDENTITY_ERROR
    pending=graph['nodes'][1];pending['stage']='classify'
    graph['identity']=identity({k:v for k,v in graph.items() if k!='identity'})
    state=node_directory(cfg,node)/'state.json';record=read(state)
    record.update(node_identity=identity(node),graph_identity=graph['identity'],result={'context':str(path),'sha256':sha256(path)})
    atomic(state,record);atomic(producer['manifest'],graph)
    atomic(node_directory(cfg,pending)/'state.json',dict(status='failed',reason=INPUT_IDENTITY_ERROR,
        node_identity=identity(pending),source_identity=identity(graph['source_manifest'])))
    pool=directory(graph)
    for attempt,message in [(1,'genuine scientific failure'),(2,INPUT_IDENTITY_ERROR)]:
        row=dict(node=pending['id'],status='failed',failures=attempt,attempt=attempt,dispatcher='previous')
        atomic(pool/'attempts'/identity(pending['id'])/(str(attempt)+'.json'),row)
        log=pool/'allocations/previous'/(identity(pending['id'])+'-'+str(attempt)+'.log')
        log.parent.mkdir(parents=True,exist_ok=True);log.write_text('ValueError: '+message)
    atomic(pool/'claims'/(identity(pending['id'])+'.json'),row)
    monkeypatch.setattr('omiclass_runtime.catalogue.training_plan',lambda *a:plan)
    monkeypatch.setattr(inputs,'source_identities',lambda p:sources)
    with activate(cfg):
        with pytest.raises(ValueError,match='Input identities changed'):
            inputs.prepare_shared(plan,sources)
    result=prepare(producer['manifest'],producer['destination'],source_commit=PRODUCER,execute=True,retry_input_errors=True)
    return dict(producer,graph=read(result['manifest']),plan=plan,sources=sources,context=context,
                context_path=path,matrix=matrix,inputs=inputs,original_sha=sha256(path))


def test_reviewed_operational_digest_change_reuses_original_preparation(historical_context):
    case=historical_context
    with activate(case['graph']['config']):
        assert case['inputs'].prepare_shared(case['plan'],case['sources'])==case['context']
    assert sha256(case['context_path'])==case['original_sha']
    certificate=read(case['graph']['config']['continuation']['manifest'])
    assert certificate['prepared_contexts'][str(case['context_path'])]['identity']==case['context']['identity']


def test_only_proven_false_identity_failures_receive_retry_credit(historical_context):
    from omiclass_runtime.pool_continuation import certificate,failures
    from omiclass_runtime.pool_queue import directory
    graph=historical_context['graph'];node=graph['nodes'][1]
    path=directory(graph)/'claims'/(identity(node['id'])+'.json')
    original=sha256(path);row=read(path)
    assert certificate(graph)['retry_credits'][node['id']]['credits']==1
    assert row['failures']==2 and failures(graph,row)==1
    assert failures(graph,dict(row,failures=5))==4
    assert sha256(path)==original  # Raw attempts and failure counters never reset.


@pytest.mark.parametrize('change',['input','task','seed','prepared'])
def test_historical_preparation_does_not_accept_genuine_changes(historical_context,change):
    case=historical_context;plan=copy.deepcopy(case['plan']);sources=copy.deepcopy(case['sources'])
    if change=='input':sources[next(iter(sources))]['sha256']='changed input bytes'
    if change=='task':plan['definition']['label']='different scientific target'
    if change=='seed':plan['seed']=61
    if change=='prepared':case['matrix'].write_bytes(b'corrupted prepared matrix')
    with activate(case['graph']['config']):
        with pytest.raises(ValueError):case['inputs'].prepare_shared(plan,sources)
