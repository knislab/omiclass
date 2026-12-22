"""Bounded policy, lease, incremental-ledger and spend-cap regression checks."""
import os
from pathlib import Path
import threading
import time

import pytest

from omiclass_runtime.pool_policy import terminal, fair_order, memory_charge, estimate_remaining
from omiclass_runtime.io import atomic, read


def test_terminal_closure_ignores_unrelated_live_work():
    nodes=[dict(id='gpu',dependencies=[]),dict(id='cpu-child',dependencies=['gpu']),
           dict(id='unrelated',dependencies=[])]
    assert terminal(nodes,{'gpu':{'failures':3}},lambda n:False,3)=={
        'gpu':'retry_limit','cpu-child':'blocked_by:gpu'}
    assert not terminal(nodes,{'gpu':{'status':'interrupted','failures':0}},lambda n:False,3)


def test_seed_fairness_and_partial_priority():
    nodes=[dict(id=str(i),task='x',seed=seed) for i,seed in enumerate([11,11,61,61])]
    order=fair_order(nodes,{}, {},lambda n:0,lambda n:1)
    assert [n['seed'] for n in order]==[11,61,11,61]
    assert fair_order(nodes,{'3':{'status':'interrupted'}},{('x',61):99},lambda n:0,lambda n:1)[0]['id']=='3'


def test_measured_charge_and_checkpoint_quantum():
    row={'reservation':{'memory':100}}
    assert memory_charge(row)==100
    assert memory_charge(dict(row,observed_memory=200))==240
    assert estimate_remaining({'estimated_seconds':90000},0,{'status':'interrupted'},300)==300


def test_root_only_boundary_handshake(tmp_path,monkeypatch):
    from omiclass.utils.resource_phase import phase
    monkeypatch.setenv('OMICLASS_PHASE_OWNER',str(os.getpid()))
    monkeypatch.setenv('OMICLASS_PHASE_DIRECTORY',str(tmp_path))
    monkeypatch.setenv('OMICLASS_POOL_MAX_CPUS','3')
    requests=[];stop=threading.Event()
    def coordinate():
        seen=None
        while not stop.wait(.005):
            p=tmp_path/'phase-request.json'
            if p.exists():
                request=read(p)
                if request['nonce']!=seen:
                    seen=request['nonce'];requests.append(request['jobs'])
                    atomic(tmp_path/'phase-grant.json',dict(nonce=seen,jobs=request['jobs']))
    thread=threading.Thread(target=coordinate);thread.start()
    try:
        with phase('outer'):
            with phase('nested'):pass
    finally:stop.set();thread.join()
    assert requests==[3,1]
    monkeypatch.setenv('OMICLASS_PHASE_OWNER','-1')
    with phase('child'):pass
    assert requests==[3,1]


def test_ledger_hardlinks_deletion_and_no_admission_walk(tmp_path,monkeypatch):
    from omiclass_runtime.storage_ledger import Ledger
    from omiclass_runtime.pool_queue import Queue,DURABLE
    roots={k:str(tmp_path/k) for k in DURABLE}
    for p in roots.values():Path(p).mkdir()
    config=dict(roots=roots,run_tag='ledger',pool=dict(storage_sample_seconds=999))
    q=Queue(dict(config=config))
    a=Path(roots['results'])/'a';a.write_bytes(b'x'*5000)
    b=a.with_name('b');os.link(a,b)
    ledger=Ledger(q)
    try:
        before=q.storage()['allocated_bytes']
        monkeypatch.setattr('omiclass_runtime.pool_queue.measure_paths',lambda p:pytest.fail('admission walked tree'))
        assert q.storage_room([])[0]
        b.unlink();ledger.update(b);ledger.publish()
        assert q.storage()['allocated_bytes']>=before # ledger's own snapshot now accounted
        a.unlink();ledger.update(a);ledger.publish()
        assert str(a) not in ledger.paths and str(b) not in ledger.paths
    finally:ledger.close()


def test_budget_caps_manual_cycles_too(tmp_path,monkeypatch):
    from omiclass_runtime.allocation_budget import Budget
    g=dict(config=dict(roots={'intermediates':str(tmp_path)},run_tag='budget',
        pool=dict(max_requeues=0,pools={'cpu':dict(allocation=dict(time='00:01:00'))})),nodes=[])
    monkeypatch.delenv('SLURM_RESTART_COUNT',raising=False)
    first=Budget(g,'cpu','one');first.acquire();first.finish()
    with pytest.raises(ValueError,match='budget exhausted'):Budget(g,'cpu','two').acquire()


def test_storage_owner_handover_and_cancelled_scan_preserve_snapshot(tmp_path):
    from omiclass_runtime.storage_ledger import Ledger
    from omiclass_runtime.pool_queue import Queue,DURABLE
    roots={k:str(tmp_path/k) for k in DURABLE}
    for p in roots.values():Path(p).mkdir()
    q=Queue(dict(config=dict(roots=roots,run_tag='handover',pool=dict(storage_sample_seconds=.1))))
    first=Ledger(q);second=Ledger(q)
    try:
        assert first.owner is not None and second.owner is None
        first.close()
        end=time.monotonic()+3
        while (second.owner is None or not second.initialized) and time.monotonic()<end:time.sleep(.02)
        assert second.owner is not None and second.initialized
        before=dict(second.paths);second.stop.set()
        assert second.reconcile() is False
        assert second.paths==before
    finally:first.close();second.close()


def test_aggregate_telemetry_survives_many_detailed_cache_names(tmp_path):
    from omiclass_runtime.telemetry import JobLog
    writer=JobLog(tmp_path,tmp_path/'writer.lock')
    for i in range(300):writer.emit('cache_hit',cache='custom-'+str(i),tier='memory')
    writer.emit('optimizer_fold_reused');writer.emit('bayesian_iteration',completed_trials=2)
    writer.flush()
    summary=read(tmp_path/'progress_summary.json')['execution']
    assert summary['total:cache_hit']==300
    assert summary['total:optimizer_fold_reused']==1
    assert summary['total:bayesian_trials_completed']==2
