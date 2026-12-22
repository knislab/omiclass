"""Operational BIU profiles adapt to their grant without changing science."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from omiclass_runtime.config import load
from omiclass_runtime.pool_capacity import detect
from omiclass_runtime.pool_dispatch import Dispatcher, fits
from omiclass_runtime.profiles import GIB, reservation

REPO=Path(__file__).resolve().parents[1]
EXAMPLE=REPO/'docs/migration/biu-cll-recovery-cpu512.example.json'


@pytest.fixture
def config(monkeypatch,tmp_path):
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG',str(tmp_path/'unmanaged'))
    return load(EXAMPLE,environ={})


@pytest.mark.parametrize('affinity,grant,expected',[(64,64,64),(112,112,112),(192,192,192),(64,112,64),(112,64,64)])
def test_cpu512_detection_respects_affinity_and_slurm(config,tmp_path,monkeypatch,affinity,grant,expected):
    from omiclass_runtime import pool_capacity
    monkeypatch.setattr(os,'sched_getaffinity',lambda pid:set(range(100,100+affinity)))
    monkeypatch.setenv('SLURM_CPUS_ON_NODE',str(grant))
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','1')
    monkeypatch.setattr(pool_capacity,'memory_bounds',lambda:(512*GIB,490*GIB))
    monkeypatch.setattr(pool_capacity.shutil,'disk_usage',lambda p:SimpleNamespace(free=80*GIB))
    pool=config['pool']['pools']['cpu']
    result=detect(pool,tmp_path)
    assert len(result['cpus'])==expected
    assert result['memory']==int(512*GIB*.8) and result['scratch']==48*GIB
    assert not {'cpus','max_concurrent'} & pool['limits'].keys()
    assert pool['allocation']['exclusive'] and 'cpus' not in pool['allocation']
    assert pool['allocations']==1 and config['pool']['pools']['gpu']['allocation']['gpus']==1


@pytest.mark.parametrize('cpu_count',[64,112,192])
def test_phase_leases_fill_granted_capacity_without_overlap(config,tmp_path,monkeypatch,cpu_count):
    from omiclass_runtime import metrics
    d=Dispatcher.__new__(Dispatcher);d.hostname='test-node'
    d.capacity=dict(cpus=list(range(cpu_count)))
    d.running={};rows={}
    class Queue:
        def live(self):return list(rows.values())
        def path(self,node):return tmp_path/'claims'/node['id']
    d.queue=Queue()
    for i in range(8):
        key=str(i);scratch=tmp_path/key;scratch.mkdir()
        node=dict(id=key,stage='classify',task='workflow',key=key,classifier='omiclass')
        maximum=reservation(config,node)['cpus'];assert maximum==16
        row=dict(node=key,hostname=d.hostname,cpus=[i],reservation=dict(maximum_cpus=maximum))
        rows[key]=row
        (scratch/'phase-request.json').write_text(json.dumps(dict(pid=1000+i,nonce=key,jobs=maximum,phase='final-fit')))
        d.running[key]=dict(node=node,row=row,scratch=scratch,process=SimpleNamespace(pid=1000+i),
                            metrics=dict(leased_core_seconds=0),lease_at=0)
    monkeypatch.setattr(metrics,'process_tree',lambda pid:[])
    d._leases()  # No real process affinity or estimator is changed.
    grants=[set(row['cpus']) for row in rows.values()]
    assert sum(map(len,grants))==min(cpu_count,128)
    assert len(set.union(*grants))==min(cpu_count,128)
    assert max(map(len,grants))<=16
    for item in d.running.values():
        reply=json.loads((item['scratch']/'phase-grant.json').read_text())
        assert reply['jobs']==len(item['row']['cpus'])


def test_memory_and_scratch_continue_to_bound_admission(config,tmp_path,monkeypatch):
    from omiclass_runtime import pool_capacity
    pool=config['pool']['pools']['cpu']
    monkeypatch.setattr(os,'sched_getaffinity',lambda pid:set(range(112)))
    monkeypatch.setenv('SLURM_CPUS_ON_NODE','112')
    monkeypatch.setattr(pool_capacity,'memory_bounds',lambda:(256*GIB,220*GIB))
    monkeypatch.setattr(pool_capacity.shutil,'disk_usage',lambda p:SimpleNamespace(free=80*GIB))
    capacity=detect(pool,tmp_path)
    request=reservation(config,dict(id='native',task='workflow',stage='classify',key='native',classifier='omiclass'))
    request.update(cpus=1)
    live=[]
    while True:
        slot=fits(capacity,live,request,hostname='node',allocation_id='allocation')
        if slot is None:break
        cpus,gpus=slot
        live.append(dict(hostname='node',allocation_id='allocation',cpus=cpus,gpus=gpus,
                         group=request['group'],reservation=copy.deepcopy(request)))
    assert len(live)==5  # floor(0.8 * 256 GiB / 40 GiB).
    monkeypatch.setattr(pool_capacity.shutil,'disk_usage',lambda p:SimpleNamespace(free=12*GIB))
    monkeypatch.setattr(pool_capacity,'memory_bounds',lambda:(512*GIB,490*GIB))
    limited=detect(pool,tmp_path)
    assert limited['scratch']==8*GIB  # 12 GiB free minus 4 GiB retained.
    assert fits(limited,live[:3],request,hostname='node',allocation_id='allocation') is not None
    assert fits(limited,live[:4],request,hostname='node',allocation_id='allocation') is None
    monkeypatch.setattr(pool_capacity.shutil,'disk_usage',lambda p:SimpleNamespace(free=3*GIB))
    assert detect(pool,tmp_path)['scratch']==0


def test_recovery_profile_keeps_705_stages_and_original_seeds(config):
    from omiclass_runtime.graph import build
    config['source_root']=str(REPO)
    graph=build(config,tasks=['cll/internal'])
    assert len(graph['nodes'])==705 and graph['seeds']==[11,61,73,80,89]
    assert config['pool']['storage']==dict(budget_gib=90,minimum_free_gib=32)
    assert config['roots']['models'].endswith('/omiclass_project/data/models')
    assert config['roots']['results'].endswith('/omiclass_cll_phase4/run-storage/results')
    previous=copy.deepcopy(config)
    previous['resources']['classifiers']['omiclass'].update(cpus=5,max_concurrent=8)
    previous['pool']['pools']['cpu']['limits']['max_concurrent']=12
    assert build(previous,tasks=['cll/internal'])['nodes']==graph['nodes']
