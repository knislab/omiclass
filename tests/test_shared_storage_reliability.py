"""Bounded shared-storage failures and allocation-local device ownership."""
import errno
import hashlib
from pathlib import Path

import pytest

from omiclass_runtime import io,shared_fs
from omiclass_runtime.pool_dispatch import fits,reservation_signature
from omiclass_runtime.pool_index import Index,scope
from omiclass_runtime.pool_verify import Verification
from test_scheduler_scaling import producer,PRODUCER


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    monkeypatch.setattr(shared_fs.time,'sleep',lambda seconds:None)


def test_read_reopens_after_estale_and_does_not_retry_invalid_json(tmp_path,monkeypatch):
    path=tmp_path/'state.json';path.write_text('{"status":"complete"}')
    original=Path.read_text;calls=[]
    def read(p,*a,**kw):
        calls.append(str(p))
        if len(calls)<3:raise OSError(errno.ESTALE,'stale')
        return original(p,*a,**kw)
    monkeypatch.setattr(Path,'read_text',read)
    with pytest.warns(RuntimeWarning):assert io.read(path)['status']=='complete'
    assert len(calls)==3
    path.write_text('invalid JSON');calls.clear()
    monkeypatch.setattr(Path,'read_text',lambda p,*a,**kw:calls.append(1) or original(p,*a,**kw))
    with pytest.raises(ValueError):io.read(path)
    assert len(calls)==1


@pytest.mark.parametrize('code',[errno.ESTALE,errno.EACCES])
def test_read_retry_is_bounded_and_only_estale_is_retried(tmp_path,monkeypatch,code):
    calls=[]
    def fail(*a,**kw):calls.append(1);raise OSError(code,'read failed')
    monkeypatch.setattr(Path,'read_text',fail)
    with pytest.raises(OSError):io.read(tmp_path/'state.json')
    assert len(calls)==(4 if code==errno.ESTALE else 1)


def test_exhausted_estale_is_not_cached_as_missing_or_incomplete(producer,monkeypatch):
    from omiclass_runtime import pool_verify
    verifier=Verification(producer['graph'])
    monkeypatch.setattr(pool_verify,'generation',lambda *a:(_ for _ in ()).throw(OSError(errno.ESTALE,'stale')))
    with pytest.raises(OSError):verifier.check(producer['graph']['nodes'][0],producer['runtime'])
    assert not verifier.memo and not verifier.entries


def test_partial_checksum_is_discarded_on_fresh_handle_retry(tmp_path,monkeypatch):
    path=tmp_path/'payload';path.write_bytes(b'complete bytes')
    original=Path.open;calls=[]
    class Stale:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,size):
            if not calls[-1]:calls[-1]=True;return b'partial stale bytes'
            raise OSError(errno.ESTALE,'stale read')
    def opening(p,*a,**kw):
        if p==path and not calls:calls.append(False);return Stale()
        return original(p,*a,**kw)
    monkeypatch.setattr(Path,'open',opening)
    with pytest.warns(RuntimeWarning):actual=io.sha256(path)
    assert actual==hashlib.sha256(b'complete bytes').hexdigest()


@pytest.mark.parametrize('mode',['slurm','same_job','legacy_same_job','local','uuid','cpu_overlap'])
def test_gpu_ordinals_are_local_but_uuid_and_cpu_ownership_remain_global(mode):
    namespace='slurm-job:2' if mode!='local' else 'host'
    device='GPU-one' if mode=='uuid' else '0'
    capacity=dict(cpus=[8,9],gpus=[device],memory=100,scratch=100,gpu_namespace=namespace)
    request=dict(cpus=1,gpus=1,memory=1,scratch=1,max_concurrent=0,group='extract')
    row=dict(node='other',hostname='same-node',allocation_id='1',cpus=[0,1],gpus=[device],
        gpu_namespace=namespace if mode in {'same_job','local'} else 'slurm-job:1',reservation=request,group='extract')
    if mode=='cpu_overlap':row['cpus']=[8,9]
    if mode=='legacy_same_job':
        row['allocation_id']='2';row.pop('gpu_namespace')
    result=fits(capacity,[row],request,hostname='same-node',allocation_id='2')
    assert (result is not None)==(mode=='slurm')


def test_unchanged_resource_conflict_defers_reallocation_until_ownership_changes(producer):
    from omiclass_runtime.pool_supervisor import resource_blocked
    graph=producer['graph'];index=Index(graph);snapshot=index.snapshot
    snapshot.change('completed',True);snapshot.claimed.add('completed')
    owner=dict(node='completed',hostname='node',allocation_id='1',cpus=[0],gpus=['0'],gpu_namespace='slurm-job:1')
    snapshot.claims['completed']=owner
    prior=dict(status='resource_blocked',hostname='node',blocked_ready=['unfinished'],
        reservation_signature=reservation_signature([owner],'node'))
    with scope(graph,index):
        assert resource_blocked(graph,'cpu',prior,{})
        owner['cpus']=[1]
        assert not resource_blocked(graph,'cpu',prior,{})


def test_successor_continuation_keeps_old_and_new_producers(producer):
    import shutil
    import subprocess
    from omiclass_runtime.pool_continuation import prepare,guard
    from omiclass_runtime.provenance import runtime_identity,source_inventory
    from omiclass_runtime.io import atomic,identity,read,sha256
    from omiclass_runtime.pool_queue import complete,execution_identity
    from omiclass_runtime.stages import node_directory
    from omiclass_runtime.config import activate
    original=producer['graph'];source=Path(original['config']['source_root'])
    clone=producer['manifest'].parent.parent/'source-clone'
    subprocess.run(['git','clone','--shared','--no-checkout',str(source),str(clone)],check=True,capture_output=True)
    names=list(source_inventory(source))+['installation/locks/linux-64/'+name for name in (
        'conda-explicit.txt','pip-requirements.txt','manifest.json')]
    for name in names:
        path=clone/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,path)
    subprocess.run(['git','add','--',*names],cwd=clone,check=True,capture_output=True)
    subprocess.run(['git','-c','user.name=Fixture','-c','user.email=fixture@example.invalid',
        'commit','--no-gpg-sign','-m','Test current runtime snapshot'],cwd=clone,check=True,capture_output=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=clone,text=True).strip()
    original['config']['source_root']=str(clone)
    original['identity']=identity({k:v for k,v in original.items() if k!='identity'})
    atomic(producer['manifest'],original)
    first=prepare(producer['manifest'],producer['destination'],source_commit=PRODUCER,execute=True)
    graph=read(first['manifest']);node=graph['nodes'][1]
    with activate(graph['config']):runtime=runtime_identity(graph['config'])
    state=node_directory(graph['config'],node)/'state.json'
    recorded=read(producer['state'])
    atomic(state,dict(recorded,node=node['id'],node_identity=identity(node),source_identity=identity(graph['source_manifest']),
        runtime_identity=runtime))
    old=execution_identity(graph)
    second=prepare(first['manifest'],producer['destination'].with_name('successor'),source_commit=commit,execute=True)
    continued=read(second['manifest']);guard(continued)
    assert second['verified_completed']==2 and second['remaining_stages']==0
    assert execution_identity(continued)==old
    assert complete(continued,continued['nodes'][0]) and complete(continued,continued['nodes'][1])
    assert read(producer['state'])==recorded
