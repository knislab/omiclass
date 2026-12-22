"""Small local processes exercise the real dispatcher; no assets or Slurm jobs."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from omiclass_runtime.config import ROOTS, activate, load
from omiclass_runtime.io import atomic, identity, read, sha256
from omiclass_runtime.pool_dispatch import Dispatcher, fits
from omiclass_runtime.pool_queue import Queue, cancel_path, complete, measure_paths, try_lock
from omiclass_runtime.profiles import GIB, bytes_value, profile, reservation, seconds
from omiclass_runtime.stages import initialize, node_directory

SOURCE = Path(__file__).resolve().parents[1]

# Only the scientific stage body is replaced. Ownership, dependency checks,
# isolated stage runtime, checkpoints, affinity, metrics and receipts are real.
WORKER = '''
import os,time
from pathlib import Path
from omiclass_runtime import stages
from omiclass_runtime.io import atomic,read,sha256,lock
from omiclass_runtime.pool_worker import main
def execute(config,node,directory,cpus):
    events=Path(config['roots']['results'])/'events.jsonl'
    def event(value):
        with lock(events.with_suffix('.lock')):
            with events.open('a') as f:
                import json
                f.write(json.dumps(dict(node=node['id'],event=value,time=time.time(),cpus=sorted(os.sched_getaffinity(0)),gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))+'\\n')
    event('start')
    flag=directory/'retry-flag'
    if node.get('fail_once') and not flag.exists():
        flag.write_text('checkpoint preserved')
        raise RuntimeError('one recoverable failure')
    if node.get('interrupt_once') and not flag.exists():
        flag.write_text('checkpoint preserved')
        from omiclass_runtime.signals import InterruptedRun
        raise InterruptedRun('controlled checkpoint boundary')
    if node.get('lease_test'):
        from omiclass.utils.resource_phase import phase
        for _ in range(node.get('phase_rounds',1)):
            with phase('fixture-fit'):
                event('phase')
                time.sleep(node.get('delay',.1))
    else:
        time.sleep(node.get('delay',.1))
    result=directory/'values.json'
    # Same deterministic tiny computation regardless of process schedule.
    atomic(result,dict(values=[(node['seed']+i)**2 for i in range(10)]))
    context=directory/'context.json';atomic(context,dict(prepared_hashes={str(result):sha256(result)}))
    event('end')
    return dict(context=str(context),sha256=sha256(context))
stages.execute=execute
main()
'''


def launch(argv, **kwargs):
    return subprocess.Popen([argv[0], '-B', '-c', WORKER, *argv[4:]], **kwargs)


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG', str(tmp_path/'no-native-config'))
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    monkeypatch.delenv('SLURM_JOB_END_TIME', raising=False)
    monkeypatch.delenv('SLURM_CPUS_PER_TASK', raising=False)
    return load(overrides=dict(source_root=str(SOURCE),
        roots={k:str(tmp_path/k) for k in ROOTS}, run_tag='pool_fixture',
        commands={'python':sys.executable},
        resources={'default':dict(cpus=1,memory='512M',scratch_gib=.05,persistent_gib=.001)},
        pool=dict(poll_seconds=.03,sample_seconds=.05,storage_sample_seconds=0,
            drain_seconds=.1,terminate_seconds=1,retry_delay_seconds=0,max_attempts=2,
            storage=dict(budget_gib=1,minimum_free_gib=0),
            pools={'cpu':dict(kind='cpu',allocation=dict(time='00:10:00'),
                limits=dict(cpus=2,memory='2G',scratch_gib=.2,max_concurrent=2,ram_safety_fraction=.2))})),environ={})


def graph(config, nodes):
    g=dict(version=1,config=config,tasks=['arbitrary/workflow'],seeds=[7],nodes=nodes)
    g['identity']=identity(g)
    return g


def node(name, dependencies=(), **kwargs):
    result=dict(id=name, task='arbitrary/workflow', seed=7, stage='fixture',
                key=name, backend='cpu', availability='eligible', reasons=[],
                dependencies=list(dependencies))
    result.update(kwargs)
    return result


def execute(g, tmp_path, **kwargs):
    manifest=tmp_path/'manifest.json';atomic(manifest,g)
    return Dispatcher(g,manifest,'cpu',popen=launch,**kwargs).run()


def test_inheritance_order_and_operational_identity(config):
    n=node('task',stage_unused=True);n.update(stage='classify',classifier='svm')
    config['resources'].update(workflows={'arbitrary/workflow':{'cpus':2}},
        stages={'classify':{'cpus':3}},classifiers={'svm':{'cpus':4}},
        configurations={'task':{'cpus':5}})
    assert profile(config,n)['cpus']==5
    del config['resources']['configurations'];assert profile(config,n)['cpus']==4
    assert 'gpus' not in profile(config,n)
    n.update(stage='extract',backend='encoder',requires_gpu=True)
    config['resources']['backends']={'encoder':{'cpus':6,'gpus':2}}
    assert profile(config,n)['cpus']==6 and reservation(config,n)['gpus']==2
    assert bytes_value('1GiB')==GIB and seconds('1-02:03:04')==93784


@pytest.mark.parametrize('change',[
    {'resources':{'default':{'memory':'0'}}},
    {'resources':{'classifiers':{'lr':{'scientific_seed':12}}}},
    {'pool':{'pools':{'cpu':{'kind':'cpu','allocation':{'time':'00:10:00'},'limits':{'ram_safety_fraction':1}}}}},
])
def test_invalid_resource_configuration_rejected(config,change):
    from omiclass_runtime.config import merge
    with pytest.raises(ValueError):load(overrides=merge(config,change),environ={})


def test_reservations_and_cross_allocation_affinity():
    capacity=dict(cpus=[0,1,2,3],memory=100,scratch=100,gpus=['GPU-a','GPU-b'])
    request=dict(cpus=2,memory=60,scratch=50,gpus=1,max_concurrent=0,group='stack')
    assert fits(capacity,[],request,hostname='node',allocation_id='a')==([0,1],['GPU-a'])
    live=[dict(hostname='node',allocation_id='a',cpus=[0,1],gpus=['GPU-a'],reservation=request,group='stack')]
    assert fits(capacity,live,request,hostname='node',allocation_id='a') is None
    request=dict(request,memory=40)
    assert fits(capacity,live,request,hostname='node',allocation_id='a')==([2,3],['GPU-b'])
    request['max_concurrent']=1
    assert fits(capacity,live,request,hostname='node',allocation_id='a') is None


def test_dynamic_backfill_dependencies_retries_and_reuse(config,tmp_path):
    nodes=[node('expensive',delay=.3),node('small'),node('dependent',['expensive']),node('retry',fail_once=True)]
    config['resources']['configurations']={'expensive':{'priority':100}}
    g=graph(config,nodes);result=execute(g,tmp_path)
    assert result['status']=='complete'
    events=[json.loads(x) for x in (Path(config['roots']['results'])/'events.jsonl').read_text().splitlines()]
    first={e['node']:e['time'] for e in events if e['event']=='start'}
    end={e['node']:e['time'] for e in events if e['event']=='end'}
    assert first['dependent']>=end['expensive']
    assert any(e['node']=='small' for e in events)
    assert all(len(e['cpus'])==1 and e['gpu']=='' for e in events)
    active=peak=0
    for e in sorted(events,key=lambda e:e['time']):
        # Failed attempts have no end event; use successful nodes for overlap.
        if e['node']=='retry':continue
        active+=1 if e['event']=='start' else -1;peak=max(peak,active)
    assert peak<=2
    before=(Path(config['roots']['results'])/'events.jsonl').read_bytes()
    # Operational changes create a different graph, without invalidating receipts.
    g['config']['resources']['default']['cpus']=2
    g['config']['pool']['pools']['cpu']['limits']['max_concurrent']=1
    g['identity']=identity({k:v for k,v in g.items() if k!='identity'})
    assert execute(g,tmp_path)['status']=='complete'
    assert (Path(config['roots']['results'])/'events.jsonl').read_bytes()==before
    from omiclass_runtime.pool_report import report
    r=report(g);assert r['attempts']=={'complete':4,'failed':1}
    assert r['profile_changes_applied'] is False
    assert all(m['wall_seconds']>0 for m in r['groups'].values())


def test_interrupted_checkpoint_retries_without_changing_output(config,tmp_path):
    g=graph(config,[node('checkpoint',interrupt_once=True)])
    assert execute(g,tmp_path)['status']=='complete'
    path=node_directory(config,g['nodes'][0])
    assert (path/'retry-flag').read_text()=='checkpoint preserved'
    assert read(path/'values.json')['values']==[(7+i)**2 for i in range(10)]
    from omiclass_runtime.pool_report import report
    assert report(g)['attempts']=={'interrupted':1,'complete':1}


def test_storage_guard_and_deadline_admit_no_work(config,tmp_path):
    g=graph(config,[node('must-not-start')]);initialize(config)
    (Path(config['roots']['results'])/'existing').write_bytes(b'x'*(2*1024**2))
    config['pool']['storage']['budget_gib']=.001
    assert execute(g,tmp_path)['status']=='persistent_budget'
    assert not (node_directory(config,g['nodes'][0])/'state.json').exists()
    config['pool']['storage']['budget_gib']=1
    assert execute(g,tmp_path,deadline=time.time()+.05)['status']=='drained'


def test_persistent_usage_deduplicates_hardlinks(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b';a.mkdir();b.mkdir()
    p=a/'file';p.write_bytes(b'x'*8192);os.link(p,b/'same')
    assert measure_paths([a,b])['allocated_bytes']==p.stat().st_blocks*512


def test_worker_inherits_claim_after_parent_descriptor_closes(tmp_path):
    path=tmp_path/'claim.lock';fd=try_lock(path)
    child=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(.3)'],pass_fds=(fd.fileno(),))
    fd.close()
    assert try_lock(path) is None
    child.wait(timeout=5)
    released=try_lock(path);assert released is not None;released.close()


def test_independent_dispatchers_never_execute_same_stage_twice(config,tmp_path):
    g=graph(config,[node(str(i),delay=.15) for i in range(4)])
    manifest=tmp_path/'manifest.json';atomic(manifest,g)
    code='''
import json,os,subprocess,sys
from omiclass_runtime.pool_dispatch import Dispatcher
def launch(argv,**kwargs):
    return subprocess.Popen([argv[0],'-B','-c',os.environ['POOL_TEST_WORKER'],*argv[4:]],**kwargs)
Dispatcher(json.load(open(sys.argv[1])),sys.argv[1],'cpu',popen=launch).run()
'''
    env=dict(os.environ,POOL_TEST_WORKER=WORKER,PYTHONDONTWRITEBYTECODE='1')
    processes=[subprocess.Popen([sys.executable,'-B','-c',code,str(manifest)],env=env,
                stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for _ in range(2)]
    for p in processes:
        out,err=p.communicate(timeout=90);assert p.returncode==0,out+err
    events=[json.loads(x) for x in (Path(config['roots']['results'])/'events.jsonl').read_text().splitlines()]
    assert sorted(e['node'] for e in events if e['event']=='start')==['0','1','2','3']


def test_submission_preview_is_read_only_and_pools_are_independent(config,tmp_path):
    from omiclass_runtime.pool_slurm import submit,cancel
    config['pool']['pools']['gpu']=dict(kind='gpu',allocation=dict(time='00:10:00',gpus=1))
    g=graph(config,[node('cpu'),node('gpu',requires_gpu=True)])
    assert submit(g)['pools']['gpu']['stages']==1
    assert not any(Path(p).exists() for p in config['roots'].values())
    calls=[]
    def runner(argv,**kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv,0,str(100+len(calls))+'\n','')
    result=submit(g,execute=True,runner=runner)
    assert len(result['jobs'])==2 and all(not any('--dependency' in x for x in c) for c in calls)
    assert '--gpus=1' in calls[1]
    assert cancel(g)['job_ids']==['101','102']
    cancel(g,execute=True,runner=runner);assert cancel_path(g).exists()


def test_normalization_seed_sharing_keeps_embedding_seed_identity(config,monkeypatch,tmp_path):
    from omiclass_runtime import products
    def request(*args,**kwargs):
        seed=args[1]
        return dict(input='ordered measured values',foundation=dict(extraction_seed=seed,seed_policy='runtime_v1'),
                    encoder=dict(random_state=seed,num_views=20),correction={'method':'none'})
    monkeypatch.setattr(products,'request',request)
    assert products.request(None,11)!=products.request(None,61)
    assert products.normalization_request(None,11)==products.normalization_request(None,61)
    # Changing measured values/order remains a different normalization request.
    original=products.normalization_request(None,11)
    monkeypatch.setattr(products,'request',lambda *args,**kwargs:dict(request(*args,**kwargs),input='different order'))
    assert products.normalization_request(None,11)!=original


def test_prepared_matrix_projection_shared_but_splits_remain_separate(config,tmp_path):
    import pandas as pd
    from omiclass_runtime.preparation import matrix
    source=tmp_path/'counts.csv'
    pd.DataFrame([[1,2,3],[4,5,6]],index=['g0','g1'],columns=['a','b','c']).to_csv(source)
    calls=[]
    def writer(src,dst,columns):
        calls.append(1);pd.read_csv(src,index_col=0).loc[:,columns].to_csv(dst)
    with activate(config):
        a=Path(config['roots']['results'])/'a.csv';a.parent.mkdir()
        b=a.with_name('b.csv');c=a.with_name('c.csv')
        matrix(source,a,['b','a'],writer);matrix(source,b,['b','a'],writer)
        matrix(source,c,['a','b'],writer)
        assert len(calls)==2 and a.resolve()==b.resolve()!=c.resolve()
        assert pd.read_csv(a,index_col=0).columns.tolist()==['b','a']
        a.resolve().chmod(0o644);a.resolve().write_text('corrupt')
        with pytest.raises(ValueError,match='artifact changed'):matrix(source,a.with_name('d.csv'),['b','a'],writer)


def test_backfills_a_task_which_fits_without_starting_oversized_work(config,tmp_path):
    config['resources']['configurations']={'too-large':{'cpus':9999,'priority':100}}
    g=graph(config,[node('too-large'),node('fits')])
    assert execute(g,tmp_path)['status']=='unschedulable'
    assert complete(g,g['nodes'][1]) and not complete(g,g['nodes'][0])


def test_exhausted_failures_stop_and_explicit_resume_resets_them(config,tmp_path):
    g=graph(config,[node('failure')]);initialize(config)
    q=Queue(g)
    atomic(q.path(g['nodes'][0]).with_suffix('.json'),dict(node='failure',failures=2,status='failed'))
    assert execute(g,tmp_path)['status']=='retry_limit'
    q.reset_failures()
    assert execute(g,tmp_path)['status']=='complete'


def test_missing_prediction_only_source_never_gets_trained(config,tmp_path):
    g=graph(config,[node('source',consume_only=True),node('target',['source'])])
    with pytest.raises(ValueError,match='source prerequisites'):
        execute(g,tmp_path)
    assert not Path(config['roots']['results']).exists()


def test_gpu_masks_multiple_devices_and_release_before_cpu_consumers(config,tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-fixture-a,GPU-fixture-b')
    config['pool']['pools']['gpu']=dict(kind='gpu',allocation=dict(time='00:10:00',gpus=2),
        limits=dict(cpus=2,memory='2G',scratch_gib=.2,max_concurrent=2))
    g=graph(config,[node('gpu-a',stage='extract',requires_gpu=True),node('gpu-b',stage='extract',requires_gpu=True),
                    node('cpu-consumer',['gpu-a','gpu-b'])])
    manifest=tmp_path/'gpu-fixture.json';atomic(manifest,g)
    assert Dispatcher(g,manifest,'gpu',popen=launch).run()['status']=='complete'
    assert not complete(g,g['nodes'][2])
    events=[json.loads(x) for x in (Path(config['roots']['results'])/'events.jsonl').read_text().splitlines()]
    assert all(e['gpu'] in {'GPU-fixture-a','GPU-fixture-b'} for e in events)
    assert {e['node'] for e in events}=={'gpu-a','gpu-b'}


def test_cancel_drains_and_resumes_without_duplicate_completion(config,tmp_path):
    import threading
    config['pool']['pools']['cpu']['limits']['max_concurrent']=1
    g=graph(config,[node('first',delay=2),node('second')])
    ready=threading.Event()
    def cancel_after_start():
        events=Path(config['roots']['results'])/'events.jsonl'
        until=time.time()+10
        while time.time()<until:
            if events.is_file() and events.stat().st_size:
                atomic(cancel_path(g),{'cancelled':True});ready.set();return
            time.sleep(.02)
    thread=threading.Thread(target=cancel_after_start);thread.start()
    try:
        result=execute(g,tmp_path)
    finally:
        thread.join(timeout=12)
    assert ready.is_set() and result['status']=='cancelled'
    assert not complete(g,g['nodes'][1])
    cancel_path(g).unlink()
    assert execute(g,tmp_path)['status']=='complete'
    assert all(complete(g,n) for n in g['nodes'])


def test_memory_estimate_overrun_borrows_safe_allocation_headroom(config,tmp_path):
    config['resources']['default']['memory']='1M'
    g=graph(config,[node('overrun',delay=2)])
    assert execute(g,tmp_path)['status']=='complete'
    from omiclass_runtime.pool_report import report
    records=report(g)['attempt_records']
    assert len(records)==1 and records[0]['status']=='complete'
    assert records[0]['metrics']['peak_worker_tree_rss_bytes']>1024**2
    assert records[0]['metrics']['stop_reason'] is None


def test_real_worker_cpu_lease_grows_and_returns_at_safe_boundaries(config,tmp_path):
    config['resources']['default']['cpus']=2
    g=graph(config,[node('leased',lease_test=True)])
    assert execute(g,tmp_path)['status']=='complete'
    events=[json.loads(s) for s in (Path(config['roots']['results'])/'events.jsonl').read_text().splitlines()]
    assert [len(e['cpus']) for e in events]==[1,2,1]
    assert {p.name for p in Path(config['roots']['scratch']).iterdir()}=={'.omiclass-runtime-owner.json'}


def test_gpu_exhaustion_releases_while_unrelated_cpu_work_remains(config,tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-fixture')
    config['pool']['pools']['gpu']=dict(kind='gpu',allocation=dict(time='00:10:00',gpus=1))
    g=graph(config,[node('gpu-failed',stage='extract',requires_gpu=True),node('cpu-active')])
    initialize(config);q=Queue(g)
    atomic(q.path(g['nodes'][0]).with_suffix('.json'),dict(node='gpu-failed',status='failed',failures=2))
    fd=try_lock(q.path(g['nodes'][1]).with_suffix('.lock'))
    atomic(q.path(g['nodes'][1]).with_suffix('.json'),dict(node='cpu-active',status='running'))
    from omiclass_runtime.io import lock
    with lock(q.root/'admission.lock'):q.register(g['nodes'][1])
    manifest=tmp_path/'gpu.json';atomic(manifest,g)
    try:
        assert Dispatcher(g,manifest,'gpu',popen=launch).run()['status']=='retry_limit'
    finally:fd.close()


def test_whole_allocation_pressure_interrupts_then_refuses_unsafe_readmission(config,tmp_path,monkeypatch):
    monkeypatch.setattr('omiclass_runtime.pool_dispatch.usage',lambda *a:dict(rss_bytes=3*GIB,pss_bytes=3*GIB,
        cpu_seconds=0,measurement_errors=0,gpu_utilization_percent=None,gpu_vram_bytes=None))
    config['pool']['memory_pressure_seconds']=0
    g=graph(config,[node('pressure',delay=2)])
    assert execute(g,tmp_path)['status']=='unschedulable'
    from omiclass_runtime.pool_report import report
    attempts=report(g)['attempt_records']
    assert len(attempts)==1 and attempts[0]['status']=='interrupted'
    assert attempts[0]['metrics']['stop_reason']=='allocation_memory_pressure'


def test_scratch_pressure_uses_allocation_limit_and_preserves_retryability(config,tmp_path,monkeypatch):
    monkeypatch.setattr('omiclass_runtime.pool_dispatch.measure_paths',lambda *a:dict(allocated_bytes=GIB,files=1))
    g=graph(config,[node('scratch-pressure',delay=2)])
    assert execute(g,tmp_path)['status']=='unschedulable'
    from omiclass_runtime.pool_report import report
    attempts=report(g)['attempt_records']
    assert len(attempts)==1 and attempts[0]['status']=='interrupted'
    assert attempts[0]['metrics']['stop_reason']=='allocation_scratch_pressure'


def test_fast_samples_retain_last_scratch_observation_instead_of_historic_peak(config,tmp_path,monkeypatch):
    n=node('sample');g=graph(config,[n]);initialize(config)
    d=Dispatcher(g,tmp_path/'unused','cpu');d.queue=Queue(g)
    monkeypatch.setattr('omiclass_runtime.pool_dispatch.usage',lambda *a:dict(rss_bytes=1,pss_bytes=1,
        cpu_seconds=0,measurement_errors=0,gpu_utilization_percent=None,gpu_vram_bytes=None))
    item=dict(process=type('P',(),{'pid':os.getpid()})(),row=dict(gpus=[],observed_scratch=17,reservation=reservation(config,n)),
        node=n,scratch=tmp_path/'scratch',disk_sample_at=time.time(),metrics=dict(samples=0,measurement_errors=0,
        peak_worker_tree_rss_bytes=0,peak_worker_tree_pss_bytes=0,cpu_seconds=0,peak_scratch_bytes=100,
        peak_gpu_vram_bytes=None,gpu_utilization_sum=0,gpu_samples=0))
    d.sample(item)
    assert item['row']['observed_scratch']==17 and item['metrics']['peak_scratch_bytes']==100


def test_explicit_supervisor_defers_then_submits_only_ready_pools(config,tmp_path,monkeypatch):
    from omiclass_runtime import pool_supervisor as supervisor
    g=graph(config,[node('cpu')]);calls=[]
    statuses=iter([dict(unfinished=1,useful=1,ready_pools=['cpu'],terminal={}),
                   dict(unfinished=0,useful=0,ready_pools=[],terminal={})])
    monkeypatch.setattr(supervisor,'state',lambda g:next(statuses))
    monkeypatch.setattr(supervisor,'active',lambda *a:set())
    monkeypatch.setattr('omiclass_runtime.pool_slurm.submit',lambda *a,**kw:calls.append(kw))
    result=supervisor.watch(g,execute=True,timeout=2,interval=.01,sleep=lambda n:None)
    assert result['status']=='complete'
    assert len(calls)==1 and calls[0]['ready_only'] and calls[0]['only_pools']==['cpu']
    assert not supervisor.watch(g,execute=False)['executed']


def test_priority_aging_eventually_admits_other_configurations(config,tmp_path):
    config['resources']['configurations']={'high':{'priority':100},'low':{'priority':0}}
    g=graph(config,[node('high'),node('low')]);d=Dispatcher(g,tmp_path/'unused','cpu')
    d.history={};d.ready_since={'high':time.time(),'low':time.time()-3600}
    assert d.ready(g['nodes'])[0]['id']=='low'


def test_supervisor_handles_purged_ids_unrelated_jobs_and_unrecorded_tagged_submissions(config,tmp_path):
    from omiclass_runtime.pool_supervisor import active
    from omiclass_runtime.pool_queue import directory,allocation_name
    from types import SimpleNamespace
    g=graph(config,[node('cpu')]);initialize(config)
    root=directory(g);manifest=tmp_path/'saved-graph.json';atomic(manifest,g)
    atomic(root/'submissions/submission-test/submission.json',dict(manifest=str(manifest),
        jobs=[dict(pool='cpu',job_id='111')]))
    def scheduler(command,**kwargs):
        assert not any(arg.startswith('--jobs=') for arg in command)
        assert any(arg.startswith('--user=') for arg in command)
        return SimpleNamespace(stdout='222|unrelated-experiment\n333|'+allocation_name(g,'cpu')+'\n')
    assert active(g,scheduler)=={'cpu'}
    assert active(g,lambda *a,**kw:SimpleNamespace(stdout='222|unrelated-experiment\n'))==set()
    def failed(*a,**kw):raise subprocess.CalledProcessError(1,a[0])
    with pytest.raises(subprocess.CalledProcessError):active(g,failed)


def test_offline_workflows_keep_all_scientific_nodes_and_cll_705_stages(config):
    from omiclass_runtime.graph import build
    from omiclass_runtime.pool_slurm import preview
    config['pool']['pools']['gpu']=dict(kind='gpu',allocation=dict(time='00:10:00',gpus=1))
    cll=build(config,tasks=['cll/internal'])
    assert len(cll['nodes'])==705 and cll['seeds']==[11,61,73,80,89]
    assert preview(cll)['pools']['gpu']['stages']==25
    tasks=['als/internal','als/hiseq','aml/internal','aml/tcga','ball/internal',
           'ball/gse181157','brca/internal','brca/apollo','brca/scanb']
    pooled=build(config,tasks=tasks,seeds=[11])
    other=copy.deepcopy(config);other['pool']={};other['resources']={'default':dict(cpus=1,memory='1G')}
    ordinary=build(other,tasks=tasks,seeds=[11])
    assert pooled['nodes']==ordinary['nodes']
    assert any(n['stage']=='predict' and n['task']=='brca/scanb' for n in pooled['nodes'])
    assert preview(pooled)['uncovered']==[]


def test_real_api_pool_matches_sequential_saved_replay_and_external_prediction(config,tmp_path):
    import numpy as np
    import pandas as pd
    import api
    from omiclass_runtime.standalone import plan
    from omiclass_runtime.stages import run_node
    rng=np.random.RandomState(8)
    expression=tmp_path/'expression.csv';metadata=tmp_path/'metadata.csv'
    ids=['s'+str(i) for i in range(48)]
    pd.DataFrame(rng.normal(size=(6,48))+4,index=['g'+str(i) for i in range(6)],columns=ids).to_csv(expression)
    pd.DataFrame({'label':['a','b']*24},index=ids).to_csv(metadata)
    config['resources']['default']['memory']='2G'
    config['pool']['pools']['cpu']['limits']['memory']='4G'
    options=dict(meta_path=str(metadata),classification_column='label',classes_names=['a','b'],
        raw_count=False,log_transform=False,run_de=False,run_batch=False,
        feature_selection_enabled=False,cv_folds=2,tuning_inner_cv=2,
        bayesian_iterations=0,random_state=11,n_jobs=1,
        classification={'classifiers':['lr'],'lr_c_values':[1.0]})
    first=plan(config,expression,dict(options,output_dir=str(Path(config['roots']['results'])/'sequential')))
    control=run_node(first,first['nodes'][0]['id'])
    pooled=plan(config,expression,dict(options,output_dir=str(Path(config['roots']['results'])/'pooled')))
    manifest=tmp_path/'real-api.json';atomic(manifest,pooled)
    assert Dispatcher(pooled,manifest,'cpu').run()['status']=='complete'
    result=read(node_directory(config,pooled['nodes'][0])/'state.json')
    # Native third-cohort prediction uses these saved-estimator functions;
    # api.predict is specifically the foundation-bundle interface.
    import joblib
    from omiclass.eval.prediction import match_features,predict_estimator
    from sklearn.linear_model import LogisticRegression
    a=Path(control['result']['out_dir']);b=Path(result['result']['out_dir'])
    certificates=[read(root/'export_verification.json') for root in (a,b)]
    assert certificates[0] and set(certificates[0])==set(certificates[1])
    external=pd.read_csv(expression,index_col=0).T
    external.index=[str(i)+'_external' for i in external.index]
    original=LogisticRegression.fit
    def no_fit(*args,**kwargs):raise AssertionError('External prediction must not fit')
    LogisticRegression.fit=no_fit
    try:
        for name in certificates[0]:
            predictions=[]
            for root,certificate in zip((a,b),certificates):
                row=certificate[name]
                assert row['loaded'] and row['predicted'] and row['refitted'] is False
                assert row['max_probability_difference']<=1e-12
                model=joblib.load(root/row['path'])
                predictions.append(predict_estimator(model,match_features(external,model)))
            np.testing.assert_array_equal(predictions[0][0],predictions[1][0])
            np.testing.assert_array_equal(predictions[0][1],predictions[1][1])
    finally:
        LogisticRegression.fit=original


def test_actual_allocation_detection_caps_affinity_memory_and_scratch(config,tmp_path,monkeypatch):
    from omiclass_runtime import pool_capacity
    monkeypatch.setattr(os,'sched_getaffinity',lambda pid:{2,4,6,8})
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','3')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-a,GPU-b')
    monkeypatch.setattr(pool_capacity,'memory_bounds',lambda:(10*GIB,7*GIB))
    pool=dict(kind='gpu',limits=dict(cpus=2,memory='8G',scratch_gib=1,ram_safety_fraction=.2))
    result=pool_capacity.detect(pool,tmp_path)
    assert result['cpus']==[2,4] and result['memory']==int(8*GIB*.8)
    assert result['scratch']<=GIB and result['gpus']==['GPU-a','GPU-b']


def test_ancestor_cgroup_memory_limit_is_observed(monkeypatch):
    from omiclass_runtime.pool_capacity import memory_bounds
    for key in ('SLURM_MEM_PER_NODE','SLURM_MEM_PER_CPU'):monkeypatch.delenv(key,raising=False)
    files={
        '/proc/meminfo':'MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n',
        '/proc/self/cgroup':'0::/jobs/123/batch\n',
        '/proc/self/mountinfo':'1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n',
        '/sys/fs/cgroup/jobs/123/memory.max':str(4*GIB),
        '/sys/fs/cgroup/jobs/123/memory.current':str(GIB),
    }
    def read_text(path,*args,**kwargs):
        if str(path) in files:return files[str(path)]
        raise FileNotFoundError(str(path))
    monkeypatch.setattr(Path,'read_text',read_text)
    assert memory_bounds()==(4*GIB,3*GIB)


def test_history_priority_and_cpu_readiness_while_gpu_is_pending(config,tmp_path):
    from omiclass_runtime.pool_dispatch import history_key
    nodes=[node('fast'),node('slow'),node('gpu',stage='extract',requires_gpu=True),
           node('needs-gpu',['gpu'])]
    d=Dispatcher(graph(config,nodes),tmp_path/'unused','cpu')
    d.history={history_key(nodes[0]):10}
    # Same generic stage/backend would share history; configuration-specific jobs
    # supply distinct keys across seeds in real article manifests.
    nodes[0]['job']={'id':'fast'};nodes[1]['job']={'id':'slow'}
    d.history={history_key(nodes[0]):10,history_key(nodes[1]):100}
    ready=d.ready([nodes[0],nodes[1],nodes[3]])
    assert [n['id'] for n in ready]==['slow','fast']
    assert nodes[3] not in ready
    config['resources']['configurations']={'fast':{'priority':100}}
    assert d.ready([nodes[0],nodes[1]])[0]['id']=='fast'


def test_profile_concurrency_scope_tracks_workflow_and_specific_configuration(config):
    n=node('a',stage='classify',classifier='lr');config['resources']['workflows']={'arbitrary/workflow':{'max_concurrent':2}}
    assert reservation(config,n)['limit_key']=='workflow/arbitrary/workflow'
    config['resources']['configurations']={'a':{'max_concurrent':1}}
    r=reservation(config,n)
    assert r['limit_key']=='configuration/a' and 'workflow/arbitrary/workflow' in r['concurrency_tags']


def test_invalid_dag_fails_offline(config,tmp_path):
    g=graph(config,[node('a',['b']),node('b',['a'])])
    with pytest.raises(ValueError,match='cycle'):Dispatcher(g,tmp_path/'unused','cpu')


def test_legacy_array_all_memory_and_local_all_cpus_are_preserved(config):
    config['pool']={};config['resources']={'default':{'memory':'0','cpus':-1}}
    assert load(overrides=config,environ={})['resources']['default']=={'memory':'0','cpus':-1}


def test_runtime_change_refuses_completed_stage_reuse(config,tmp_path,monkeypatch):
    g=graph(config,[node('complete')]);assert execute(g,tmp_path)['status']=='complete'
    assert complete(g,g['nodes'][0])
    import importlib.metadata
    original=importlib.metadata.version
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'different' if name=='joblib' else original(name))
    assert not complete(g,g['nodes'][0])


def test_resume_submission_skips_already_verified_pool(config,tmp_path):
    from omiclass_runtime.pool_slurm import submit
    g=graph(config,[node('finished')]);assert execute(g,tmp_path)['status']=='complete'
    def no_submit(*args,**kwargs):raise AssertionError('Completed pool must not request an allocation')
    assert submit(g,execute=True,resume=True,runner=no_submit)['jobs']==[]


def test_partial_submission_preserves_accepted_ids(config,tmp_path):
    from omiclass_runtime.pool_slurm import submit
    config['pool']['pools']['cpu']['allocations']=2
    g=graph(config,[node('pending')]);calls=[]
    def runner(argv,**kwargs):
        calls.append(argv)
        if len(calls)>1:raise subprocess.CalledProcessError(1,argv)
        return subprocess.CompletedProcess(argv,0,'123\n','')
    with pytest.raises(RuntimeError,match='accepted IDs remain'):submit(g,execute=True,runner=runner)
    from omiclass_runtime.pool_queue import directory
    records=list((directory(g)/'submissions').glob('*/submission.json'))
    assert len(records)==1 and read(records[0])['jobs'][0]['job_id']=='123'


def test_deadline_is_rechecked_at_admission_even_for_unknown_duration(config,tmp_path):
    from omiclass_runtime.pool_capacity import detect
    g=graph(config,[node('expired')]);initialize(config)
    d=Dispatcher(g,tmp_path/'unused','cpu',deadline=time.time()-1)
    d.queue=Queue(g);d.local=Path(config['roots']['scratch'])
    d.capacity=detect(d.pool,d.local);d.history={}
    assert d.claim(g['nodes'][0]) is None
    assert d.wait_reason=='deadline' and not d.queue.path(g['nodes'][0]).with_suffix('.json').exists()
