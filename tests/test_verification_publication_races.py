"""Atomic evidence replacement and completion races must not lose paid pools."""
import copy
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from test_scheduler_scaling import producer
from test_allocation_pool import config,graph as pool_graph,node as pool_node
from omiclass_runtime.io import atomic,read,sha256
from omiclass_runtime.pool_dispatch import Dispatcher
from omiclass_runtime.pool_index import Index,scope
from omiclass_runtime.pool_queue import Queue
from omiclass_runtime.profiles import GIB
from omiclass_runtime.stages import node_directory
from omiclass_runtime.verification_cache import Shared,VerificationBusy


@pytest.mark.parametrize('when',['after_stat','while_open'])
def test_atomic_replacement_reads_one_valid_snapshot_and_refreshes_next_time(producer,monkeypatch,when):
    from omiclass_runtime import verification_cache as module
    shared=Shared(producer['graph']);path=shared.root/'snapshot.json'
    shared._write(path,{'version':'old'})
    if when=='after_stat':
        original=module.generation;fired=[]
        def changing(p):
            stamp=original(p)
            if p==path and not fired:fired.append(True);shared._write(path,{'version':'new'})
            return stamp
        monkeypatch.setattr(module,'generation',changing)
        assert shared._read(path,shared.maps)=={'version':'new'}
    else:
        original=module.json.load;fired=[]
        def changing(stream):
            document=original(stream)
            if not fired:fired.append(True);shared._write(path,{'version':'new'})
            return document
        monkeypatch.setattr(module.json,'load',changing)
        assert shared._read(path,shared.maps)=={'version':'old'}
    assert shared._read(path,shared.maps)=={'version':'new'}


def test_unstable_descriptor_has_bounded_retry_and_is_not_corruption(producer,monkeypatch):
    from omiclass_runtime import verification_cache as module
    from omiclass_runtime.signals import InterruptedRun
    shared=Shared(producer['graph']);path=shared.root/'snapshot.json';shared._write(path,{'valid':True})
    original=module.json.load;calls=[];delays=[]
    def changing(stream):
        result=original(stream);calls.append(True)
        s=path.stat();os.utime(path,ns=(s.st_atime_ns,s.st_mtime_ns+1_000_000))
        return result
    monkeypatch.setattr(module.json,'load',changing)
    monkeypatch.setattr(module.time,'sleep',delays.append)
    with pytest.raises(VerificationBusy,match='four reads') as error:shared._read(path,shared.maps)
    assert isinstance(error.value,InterruptedRun) and len(calls)==4 and delays==[.1,.25,.5]
    assert str(path) not in shared.maps


def test_corrupt_evidence_checksum_is_never_retried_as_publication(producer,monkeypatch):
    shared=Shared(producer['graph']);path=shared.root/'bad.json'
    atomic(path,{'data':{'not':'authorized'},'sha256':'wrong checksum'})
    monkeypatch.setattr('omiclass_runtime.verification_cache.time.sleep',lambda *_:pytest.fail('Corruption retry'))
    with pytest.raises(ValueError,match='evidence changed'):shared._read(path,shared.maps)


def test_same_inode_ctime_changes_are_not_ignored(producer,monkeypatch):
    from omiclass_runtime import verification_cache as module
    shared=Shared(producer['graph']);path=shared.root/'snapshot.json';shared._write(path,{'valid':True})
    original=module.os.fstat;calls=[]
    def changing(fd):
        info=original(fd);calls.append(True)
        fields={k:getattr(info,k) for k in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns')}
        if len(calls)%2==0:fields['st_ctime_ns']+=1
        return SimpleNamespace(**fields)
    monkeypatch.setattr(module.os,'fstat',changing)
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    with pytest.raises(VerificationBusy):shared._read(path,shared.maps)
    assert len(calls)==8


def dispatcher(producer):
    d=Dispatcher(producer['graph'],producer['manifest'],'cpu',deadline=time.time()+3600)
    d.deadline=time.time()+3600  # Unit fixture's ten-minute allocation equals its drain margin.
    from omiclass_runtime.pool_queue import DURABLE
    for key in DURABLE:Path(d.config['roots'][key]).mkdir(parents=True,exist_ok=True)
    d.capacity=dict(cpus=sorted(os.sched_getaffinity(0)),gpus=[],memory=128*GIB,scratch=64*GIB)
    d.history={};d.memory_history={}
    return d


def test_cached_negative_followed_by_completed_stage_is_freshly_verified(producer,monkeypatch):
    d=dispatcher(producer);original=d.verified;calls=[]
    def stale(node,*,fresh=False):
        calls.append(fresh)
        return original(node,fresh=True) if fresh else False
    monkeypatch.setattr(d,'verified',stale)
    before=sha256(producer['state'])
    assert d.claim(producer['graph']['nodes'][0]) is None
    assert calls==[False,True] and producer['graph']['nodes'][0]['id'] in d.index.snapshot.done
    assert sha256(producer['state'])==before


def test_completed_stage_recheck_still_rejects_real_corruption(producer,monkeypatch):
    d=dispatcher(producer);original=d.verified
    monkeypatch.setattr(d,'verified',lambda node,*,fresh=False:original(node,fresh=True) if fresh else False)
    producer['model'].write_bytes(b'corrupt scientific payload')
    before=sha256(producer['state'])
    with pytest.raises(ValueError,match='Completed scientific stage failed verification'):
        d.claim(producer['graph']['nodes'][0])
    assert sha256(producer['state'])==before
    assert d.index.verification.errors[producer['graph']['nodes'][0]['id']]


def test_completion_between_precheck_and_claim_lock_does_not_launch_again(producer,monkeypatch,tmp_path):
    d=dispatcher(producer);node=producer['graph']['nodes'][0]
    completed=read(producer['state']);atomic(producer['state'],dict(completed,status='running'))
    d.queue=Queue(producer['graph']);d.local=tmp_path/'scratch';d.local.mkdir()
    monkeypatch.setattr(d,'verified',lambda *a,**kw:False)
    monkeypatch.setattr(d,'verify_dependencies',lambda _:atomic(producer['state'],completed))
    assert d.claim(node) is None and d.wait_reason=='completion_published'
    assert read(producer['state'])==completed
    assert not (d.queue.path(node).with_suffix('.json')).exists()


def test_busy_verification_defers_claim_without_a_failed_attempt(producer,monkeypatch):
    d=dispatcher(producer)
    def busy(*a,**kw):raise VerificationBusy('temporary snapshot')
    monkeypatch.setattr(d,'verified',busy)
    before=sha256(producer['state'])
    assert d.claim(producer['graph']['nodes'][0]) is None and d.wait_reason=='verification_pending'
    assert sha256(producer['state'])==before


def test_busy_verification_defers_reap_without_releasing_ownership(producer,monkeypatch):
    d=dispatcher(producer);node=producer['graph']['nodes'][0]
    item={'node':node,'process':SimpleNamespace(poll=lambda:0)};d.running={node['id']:item}
    def busy(*a,**kw):raise VerificationBusy('temporary snapshot')
    monkeypatch.setattr(d,'verified',busy)
    d.reap()
    assert d.running[node['id']] is item and d.wait_reason=='verification_pending'


def test_busy_snapshot_does_not_memoize_a_scientific_failure(producer,monkeypatch):
    index=Index(producer['graph']);index.runtime=producer['runtime'];original=index.verification.shared.load
    def busy(*a,**kw):raise VerificationBusy('temporary snapshot')
    monkeypatch.setattr(index.verification.shared,'load',busy)
    with scope(producer['graph'],index):
        snapshot=index.snapshot.refresh()
        assert 'completed' not in snapshot.done and 'completed' not in index.verification.memo
        monkeypatch.setattr(index.verification.shared,'load',original)
        assert 'completed' in snapshot.refresh().done


def test_busy_worker_is_interrupted_and_returns_75_not_a_scientific_failure(config,tmp_path,monkeypatch):
    from omiclass_runtime.cli import main
    node=pool_node('metadata_busy');graph=pool_graph(config,[node]);manifest=tmp_path/'plan.json';atomic(manifest,graph)
    def busy(*args):raise VerificationBusy('temporary verification snapshot')
    monkeypatch.setattr('omiclass_runtime.stages.execute',busy)
    assert main(['worker','--manifest',str(manifest),'--node',node['id']])==75
    state=read(node_directory(config,node)/'state.json')
    assert state['status']=='interrupted' and state['reason']=='temporary verification snapshot'
