"""Offline BIU preparation, seven independent pools, shared scientific claims."""
from collections import Counter
import copy
import importlib.util
from pathlib import Path
import sys

import pytest

from omiclass_runtime.config import load,ROOTS
from omiclass_runtime.io import read
from omiclass_runtime.pool_dispatch import accepts
from omiclass_runtime.profiles import profile

REPO=Path(__file__).resolve().parents[1]
EXAMPLE=REPO/'docs/migration/biu-non-cll.example.json'
spec=importlib.util.spec_from_file_location('prepare_biu_non_cll',REPO/'tools/prepare_biu_benchmark.py')
tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    root=tmp_path_factory.mktemp('non-cll-benchmark')
    cfg=load(EXAMPLE,overrides=dict(source_root=str(REPO),commands={'python':sys.executable},
        roots={k:str(root/k) for k in ROOTS}),environ={})
    report=tool.prepare(cfg,root/'intermediates/plan')
    return cfg,report,read(report['manifest'])


def test_configuration_has_exactly_five_exclusive_cpu_and_two_single_gpu_allocations():
    cfg=load(EXAMPLE,environ={});pools=cfg['pool']['pools']
    assert len(pools)==7 and all(p.get('allocations',1)==1 for p in pools.values())
    assert Counter(p['allocation']['partition'] for p in pools.values())=={
        'cpu512G-48h':2,'cpu192G-48h':3,'L4-12h':2}
    for pool in pools.values():
        a=pool['allocation']
        if pool['kind']=='cpu':
            assert a['exclusive'] and a['memory']=='0' and 'cpus' not in a
            assert 'cpus' not in pool['limits']
        else:assert a['gpus']==1 and 'gpu_type' not in a
        assert pool['limits']['minimum_scratch_free_gib']==8
    assert cfg['pool']['storage']==dict(admission='filesystem',minimum_free_gib=100)
    for key in ('results','intermediates','artifacts','cache','checkpoints','logs'):
        assert Path(cfg['roots'][key]).is_relative_to(Path('/private/knisbacher-lab/omiclass-benchmark').resolve())
    assert cfg['roots']['scratch']=='/tmp/omiclass-katzm-benchmark'
    assert cfg['source_root'].endswith('/omiclass_project/omiclass')


def test_heavy_work_steals_between_both_cpu512_pools_and_light_work_can_backfill(prepared):
    cfg,_,_=prepared
    def pools_for(node):
        return {name for name,pool in cfg['pool']['pools'].items() if accepts(name,pool,node,profile(cfg,node))}
    heavy=dict(id='heavy',task='workflow',stage='classify',key='de__none__omiclass',classifier='omiclass')
    light=dict(heavy,id='light',key='expression__none__lr',classifier='lr')
    gpu=dict(id='extract',task='workflow',stage='extract',key='encoder',backend='cellfm',requires_gpu=True)
    assert pools_for(heavy)=={'cpu512_a','cpu512_b'}
    assert pools_for(light)=={'cpu512_a','cpu512_b','cpu192_a','cpu192_b','cpu192_c'}
    assert pools_for(gpu)=={'l4_a','l4_b'}
    # Existing single-pool configuration remains supported.
    single=copy.deepcopy(cfg);single['resources']['classifiers']['omiclass']['pool']='cpu512_a'
    assert accepts('cpu512_a',single['pool']['pools']['cpu512_a'],heavy,profile(single,heavy))
    assert not accepts('cpu512_b',single['pool']['pools']['cpu512_b'],heavy,profile(single,heavy))


@pytest.mark.parametrize('value',[['cpu512_a','cpu512_a'],['missing'],[1],'missing',1])
def test_invalid_pool_lists_fail_before_submission(value):
    with pytest.raises(ValueError):load(EXAMPLE,overrides={'resources':{'classifiers':{'omiclass':{'pool':value}}}},environ={})


def test_full_non_cll_plan_has_all_seeds_and_no_blocked_or_duplicate_dependencies(prepared):
    cfg,report,graph=prepared
    assert len(graph['tasks'])==18 and graph['seeds']==[11,61,73,80,89]
    assert not {'cll/internal','cll/dkfz'} & set(graph['tasks'])
    assert report['unsupported_workflows']==['ra/internal','ra/peac','ra/r4ra']
    assert report['stages']==dict(prepare=80,classify=11020,normalize=505,extract=505,compare=2280,
                                  predict=2650,**{'predict-normalize':2400,'predict-extract':2400})
    assert (report['total_stages'],report['cpu_stages'],report['gpu_stages'])==(21840,18935,2905)
    assert report['unsupported_stages']==11115 and report['maximum_concurrent_allocations']==7
    nodes={n['id']:n for n in graph['nodes']};assert len(nodes)==len(graph['nodes'])
    assert all(set(n['dependencies'])<=nodes.keys() and n['availability']=='eligible' for n in nodes.values())
    assert not any(n['key'] in {'expression__none__omiclass','expression__limma__omiclass'} for n in nodes.values())
    from omiclass_runtime.benchmark_selection import is_fsva
    assert not any(is_fsva(n) for n in nodes.values())
    assert not any(n.get('source_task') in tool.EXCLUDED for n in nodes.values())
    assert report['input_preflight_checked'] is False
    assert (Path(report['manifest']).parent/'unsupported.json').is_file()
    with pytest.raises(ValueError,match='resume the saved manifest'):
        tool.prepare(cfg,Path(report['manifest']).parent)


def test_supervisor_replaces_only_missing_single_allocation_slots(prepared,monkeypatch):
    from omiclass_runtime import pool_supervisor as supervisor
    cfg,_,graph=prepared;calls=[]
    statuses=iter([dict(unfinished=3,useful=3,ready_pools=['cpu512_a','cpu512_b','l4_a','l4_b'],terminal={}),
                   dict(unfinished=0,useful=0,ready_pools=[],terminal={})])
    monkeypatch.setattr(supervisor,'state',lambda g:next(statuses))
    monkeypatch.setattr(supervisor,'active',lambda *a:{'cpu512_a','l4_a'})
    monkeypatch.setattr(supervisor,'storage_admission',lambda g,n,t:{p:dict(admissible=True) for p in n})
    monkeypatch.setattr('omiclass_runtime.pool_slurm.submit',lambda *a,**kw:calls.append(kw))
    result=supervisor.watch(graph,execute=True,timeout=2,interval=.01,sleep=lambda n:None)
    assert result['status']=='complete'
    assert len(calls)==1 and calls[0]['only_pools']==['cpu512_b','l4_b'] and calls[0]['ready_only']


def test_submission_preview_never_contacts_slurm(prepared):
    from omiclass_runtime.pool_slurm import submit
    _,_,graph=prepared
    report=submit(graph,runner=lambda *a,**kw:pytest.fail('Offline preparation contacted Slurm'))
    assert not report['submitted'] and not report['uncovered'] and report['blocked']==0


def test_missing_inputs_prevent_plan_publication(prepared,monkeypatch):
    from omiclass_runtime import assets,preflight
    cfg,_,graph=prepared
    monkeypatch.setattr('omiclass_runtime.graph.build',lambda *a,**kw:graph)
    monkeypatch.setattr(assets,'validate',lambda *a,**kw:dict(valid=False,blockers={},items=[]))
    monkeypatch.setattr(preflight,'environment',lambda *a:dict(valid=True))
    destination=Path(cfg['roots']['intermediates'])/'missing-inputs'
    with pytest.raises(ValueError,match='preflight failed'):
        tool.prepare(cfg,destination,check_inputs=True)
    assert (destination/'preflight.json').is_file()
    assert not (destination/'benchmark.plan.json').exists()


def test_native_compatibility_blockers_propagate_to_comparisons(prepared,monkeypatch):
    from omiclass_runtime import assets,preflight
    cfg,_,graph=prepared
    chosen=[n for n in graph['nodes'] if n['task']=='aml/internal' and n['seed']==11 and
            n['stage']=='classify' and n['key'] in {'expression__none__lr','expression__none__svm'}]
    assert len(chosen)==2
    indexed={n['id']:n for n in graph['nodes']};needed={n['id'] for n in chosen};todo=list(needed)
    while todo:
        for dependency in indexed[todo.pop()]['dependencies']:
            if dependency not in needed:needed.add(dependency);todo.append(dependency)
    small=copy.deepcopy(graph);small['nodes']=[n for n in small['nodes'] if n['id'] in needed]
    comparison=copy.deepcopy(next(n for n in graph['nodes'] if n['task']=='aml/internal' and
                                  n['seed']==11 and n['stage']=='compare'))
    comparison['dependencies']=[chosen[0]['id']];small['nodes'].append(comparison)
    monkeypatch.setattr('omiclass_runtime.graph.build',lambda *a,**kw:small)
    monkeypatch.setattr(assets,'validate',lambda *a,**kw:dict(valid=True,items=[],
        blockers={'aml/internal':{chosen[0]['key']:'Measured native incompatibility'}}))
    monkeypatch.setattr(preflight,'environment',lambda *a:dict(valid=True))
    report=tool.prepare(cfg,Path(cfg['roots']['intermediates'])/'native-compatibility',check_inputs=True)
    actual=read(report['manifest']);retained={n['id'] for n in actual['nodes']}
    assert chosen[0]['id'] not in retained and comparison['id'] not in retained
    assert chosen[1]['id'] in retained and report['unsupported_stages']==2
    assert report['input_preflight_checked'] is True
