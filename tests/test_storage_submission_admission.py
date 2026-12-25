"""No paid discovery allocations when ready work cannot fit persistent storage."""
import fcntl
from types import SimpleNamespace

import pytest

from test_scheduler_scaling import producer
from omiclass_runtime.io import atomic,identity
from omiclass_runtime.pool_index import scope
from omiclass_runtime.pool_queue import directory
from omiclass_runtime.pool_supervisor import state,storage_admission,watch
from omiclass_runtime.profiles import GIB


def configure(producer,monkeypatch,free):
    graph=producer['graph'];graph['config']['pool']['storage']=dict(admission='filesystem',minimum_free_gib=100)
    graph['config']['resources']={'default':{'persistent_gib':10}}
    monkeypatch.setattr('omiclass_runtime.shared_fs.disk_usage',lambda p:SimpleNamespace(free=free[0]))
    monkeypatch.setattr('omiclass_runtime.stages.initialize',lambda c:None)
    return graph


def test_live_lock_reservations_are_charged_before_paid_submission(producer,monkeypatch):
    free=[125*GIB];graph=configure(producer,monkeypatch,free);root=directory(graph)
    token=identity('live');(root/'claims').mkdir(parents=True,exist_ok=True)
    atomic(root/'live-index.json',{'live':token})
    atomic(root/'claims'/(token+'.json'),dict(reservation=dict(persistent=20*GIB),status='running'))
    with (root/'claims'/(token+'.lock')).open('a+b') as stream,scope(graph):
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        progress=state(graph)
        row=storage_admission(graph,['cpu'],progress['terminal'])['cpu']
        assert not row['admissible'] and row['reserved_bytes']==20*GIB
        free[0]=135*GIB
        assert storage_admission(graph,['cpu'],progress['terminal'])['cpu']['admissible']
    with scope(graph):
        progress=state(graph);free[0]=125*GIB
        assert storage_admission(graph,['cpu'],progress['terminal'])['cpu']['reserved_bytes']==0


def test_repeated_low_space_watch_never_submits_or_changes_budgets(producer,monkeypatch):
    graph=configure(producer,monkeypatch,[105*GIB]);root=directory(graph)
    monkeypatch.setattr('omiclass_runtime.pool_slurm.submit',lambda *a,**kw:pytest.fail('Paid storage discovery'))
    for _ in range(2):
        result=watch(graph,execute=True,timeout=1,interval=.1,
            runner=lambda *a,**kw:SimpleNamespace(stdout=''))
        assert result['status']=='configuration_blocker'
        assert result['pools']=={'cpu':'persistent_free_space'}
    assert not list(root.glob('budget-*.json'))


def test_space_recovery_rechecks_a_previous_storage_stop(producer,monkeypatch):
    graph=configure(producer,monkeypatch,[200*GIB]);root=directory(graph);calls=[]
    atomic(root/'allocations/old/status.json',dict(pool='cpu',graph_identity=graph['identity'],status='persistent_free_space'))
    monkeypatch.setattr('omiclass_runtime.pool_slurm.submit',lambda *a,**kw:calls.append(kw))
    class Stop(Exception):pass
    with pytest.raises(Stop):
        watch(graph,execute=True,timeout=1,interval=.1,runner=lambda *a,**kw:SimpleNamespace(stdout=''),
            sleep=lambda x:(_ for _ in ()).throw(Stop()))
    assert len(calls)==1 and calls[0]['only_pools']==['cpu']
