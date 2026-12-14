"""Infrastructure regressions use isolated roots and no production assets/jobs."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from omiclass_runtime.config import ROOTS,activate,load,owned
from omiclass_runtime.io import atomic,identity,lock,read

SOURCE=Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path):
    return load(overrides=dict(source_root=str(SOURCE),
        roots={k:str(tmp_path/k) for k in ROOTS},run_tag='synthetic_v1'),environ={})


def test_precedence_and_containment(tmp_path,monkeypatch):
    path=tmp_path/'settings.json';atomic(path,dict(roots=dict(results='file-results')))
    config=load(path,dict(roots=dict(results=str(tmp_path/'cli'))),environ={'OMICLASS_RESULTS_ROOT':str(tmp_path/'env')})
    assert config['roots']['results']==str(tmp_path/'cli')
    assert load(path,environ={'OMICLASS_RESULTS_ROOT':str(tmp_path/'env')})['roots']['results']==str(tmp_path/'env')
    assert load(path,environ={})['roots']['results']==str(tmp_path/'file-results')
    with activate(config):
        assert owned(tmp_path/'cli/job/file.json').is_relative_to(tmp_path/'cli')
        with pytest.raises(ValueError):owned(SOURCE/'README.md')
        (tmp_path/'cli').mkdir();(tmp_path/'cli/escape').symlink_to(SOURCE,target_is_directory=True)
        with pytest.raises(ValueError):owned(tmp_path/'cli/escape/README.md')
    with pytest.raises(ValueError):load(overrides={'roots':{'results':str(SOURCE/'results')}},environ={})


def test_full_graph_all_workflows_seeds_and_cpu_consumers(config):
    from omiclass_runtime.graph import build
    graph=build(config)
    assert len(graph['tasks'])==23 and graph['seeds']==[11,61,73,80,89]
    assert sum(n['stage']=='classify' for n in graph['nodes'])==16600
    assert sum(n['stage']=='predict' for n in graph['nodes'])==4980
    ids={n['id'] for n in graph['nodes']}
    assert all(set(n['dependencies'])<=ids for n in graph['nodes'])
    assert all(n['backend']=='cpu' for n in graph['nodes'] if n['stage'] in ('classify','predict'))
    assert all(n['availability']=='blocked' for n in graph['nodes'] if n['task'].startswith('ra/'))
    assert graph['scientific_method']=='native-family-selecting-stacking'
    assert graph['complete_requested_graph']
    selected=build(config,tasks=['als/internal'],seeds=[61],classifiers=['lr'],lanes=['cpu'])
    assert not selected['complete_requested_graph']
    assert [n['stage'] for n in selected['nodes']]==['prepare','classify','classify']
    assert selected['omitted_comparisons']
    assert not any(Path(v).exists() for v in config['roots'].values())


def test_portable_catalogue_contains_no_patient_ids_or_host_paths():
    for name in ('registry.json','profiles.json'):
        text=(SOURCE/'full_runs/config'/name).read_text()
        assert '/home/ls/' not in text and '/data01/' not in text
        assert 'DFCI-' not in text and 'CLL_' not in text
    registry=read(SOURCE/'full_runs/config/registry.json')
    assert registry['tasks']['cll/internal']['private_protocol']['sha256']


def test_real_filesystem_lock_and_atomicity(tmp_path):
    from omiclass_runtime.filesystem import probe,publish,observe
    result=probe(tmp_path)
    assert result['locking'] and result['atomic_replace'] and result['hardlinks']
    path=tmp_path/'visible.json';record=publish(path)
    assert observe(path,record['sha256'])['checksum_matches']
    assert not observe(path,'changed')['checksum_matches']


def test_duplicate_lock_is_cross_process(tmp_path):
    path=tmp_path/'job.lock'
    with lock(path):
        code='from omiclass_runtime.io import lock\nwith lock(__import__("sys").argv[1],blocking=False):pass'
        child=subprocess.run([sys.executable,'-B','-c',code,str(path)],capture_output=True,text=True)
        assert child.returncode and 'already owned' in child.stderr


def test_resource_limits_never_exceed_slurm_or_affinity():
    from omiclass_runtime.resources import cpu_limit
    assert cpu_limit(50,{'SLURM_CPUS_PER_TASK':'4'},affinity=32)==4
    assert cpu_limit(-1,{},affinity=3)==3
    assert cpu_limit(16,{'SLURM_CPUS_PER_TASK':'50'},affinity=2)==2


def test_slurm_arrays_dependencies_failures_and_global_cap(config,tmp_path):
    from omiclass_runtime.graph import build
    from omiclass_runtime.slurm import submit,batches,command,shell_command
    config['resources']={'scheduler':dict(array_size=10,array_concurrency=3,max_concurrent_jobs=4)}
    graph=build(config,tasks=['als/internal'],seeds=[11],lanes=['cpu'])
    calls=[]
    def scheduler(argv,**kwargs):
        calls.append(argv)
        return type('Response',(),{'stdout':str(100+len(calls))+';simulated\n'})()
    result=submit(graph,tmp_path/'unused.json',tmp_path/'submissions',execute=True,runner=scheduler)
    assert calls and all(c[0]=='sbatch' for c in calls)
    assert any('--dependency=afterany:' in x for c in calls for x in c)
    assert all('--gpus' not in ' '.join(c) for c in calls)
    assert result['global_concurrency_limit']==4
    # Simulate independently finishing arrays. Reused global capacity tokens
    # must serialize otherwise independent arrays, beyond each local % throttle.
    waiting={str(101+i):c for i,c in enumerate(calls)};active={};done=set()
    while waiting or active:
        for job,argv in list(waiting.items()):
            dependency=next((a.split('afterany:',1)[1] for a in argv if a.startswith('--dependency=')),'')
            parents={p.split('_')[0] for p in dependency.split(':') if p}
            if parents<=done:
                cap=int(next(a for a in argv if a.startswith('--array=')).split('%')[1])
                active[job]=cap;waiting.pop(job)
        assert sum(active.values())<=4
        assert active or not waiting
        if active:done.add(next(iter(active)));active.pop(next(iter(active)))
    for p in Path(result['submission_record']).parent.glob('*.sh'):
        assert subprocess.run(['bash','-n',str(p)]).returncode==0
    # A retry gets a new immutable manifest/bucket directory.
    again=submit(graph,tmp_path/'unused.json',tmp_path/'submissions',execute=False)
    assert Path(result['submission_record']).parent!=Path(again['submission_record']).parent
    gpu=copy.deepcopy(config);gpu.update(runtime='apptainer',images={'omiclass-cellfm':'/images/cell.sif'})
    args=command(gpu,'omiclass-cellfm','/manifest','/bucket',requires_gpu=False)
    assert '--nv' not in args and 'CUDA_VISIBLE_DEVICES=0' not in args
    assert '--nv' in command(gpu,'omiclass-cellfm','/manifest','/bucket',requires_gpu=True)
    from omiclass_runtime.slurm import local_command
    local=local_command(gpu,dict(id='extract:fixture',backend='cellfm',requires_gpu=True),'/manifest')
    assert '--node' in local and not any('${' in arg for arg in local)


def test_status_is_read_only_and_does_not_infer_liveness(config):
    from omiclass_runtime.graph import build
    from omiclass_runtime.stages import node_directory
    from omiclass_runtime.status import summarize
    graph=build(config,tasks=['als/internal'],seeds=[11],lanes=['cpu'],classifiers=['lr'])
    node=graph['nodes'][0];path=node_directory(config,node)/'state.json'
    atomic(path,dict(status='running',slurm_job_id='123',slurm_array_task_id='0'))
    content=path.read_bytes();mtime=path.stat().st_mtime_ns
    assert summarize(graph)['counts']['stale_or_unverified']==1
    assert summarize(graph,scheduler={'123_0':{'state':'TIMEOUT'}})['counts']['interrupted']==1
    assert summarize(graph,scheduler={'123_0':{'state':'RUNNING'}})['counts']['running']==1
    assert path.read_bytes()==content and path.stat().st_mtime_ns==mtime


def test_managed_cleanup_refuses_history_and_preserves_pins(config):
    from omiclass_runtime.storage import cleanup
    from omiclass_runtime.stages import initialize,node_directory
    from omiclass_runtime.io import sha256
    graph=dict(config=config,nodes=[])
    with pytest.raises(ValueError):cleanup(config,graph,execute=True,policy='prediction')
    initialize(config)
    node=dict(id='fixture',task='fixture',seed=11,stage='fixture',key='fixture')
    graph['nodes']=[node];directory=node_directory(config,node)
    cp=Path(config['roots']['checkpoints'])/'test';cache=Path(config['roots']['cache'])/'test'
    for p in (cp,cache):
        p.mkdir();(p/'value.joblib').write_bytes(b'recovery');(p/'lock').touch();atomic(p/'complete.json',dict(sha256=sha256(p/'value.joblib')))
    atomic(directory/'state.json',dict(status='complete'))
    atomic(directory/'lifecycle.json',dict(checkpoint=str(cp),cache=str(cache),logs=config['roots']['logs']))
    atomic(directory/'final_artifact_dependencies.json',dict(dependencies={'pin':{'path':str(cache/'value.joblib')}}))
    report=cleanup(config,graph,policy='prediction')
    assert len(report['release'])==1 and (cp/'value.joblib').exists()
    cleanup(config,graph,execute=True,policy='prediction')
    assert not (cp/'complete.json').exists() and (cp/'lock').exists()
    assert (cache/'value.joblib').exists()
    assert cleanup(config,graph,policy='full')['release']==[]


def test_products_consumer_runtime_independent_and_input_safe(config,monkeypatch,tmp_path):
    from omiclass_runtime import products
    from omiclass.foundation.extraction import Extraction
    counts=pd.DataFrame([[1.,2.,3.],[3.,4.,5.]],index=['g0','g1'],columns=['s0','s1','s2'])
    request=lambda counts,cfg,metadata=None,options=None:dict(backend='fixture',input=counts.to_json(),options=options or {})
    monkeypatch.setattr(products,'request',request)
    calls=[]
    def encoder(counts,cfg,out,metadata=None,**options):
        calls.append(1);Path(out).mkdir();atomic(Path(out)/'audit.json',{'same_science':True})
        return Extraction(counts.T.copy(),{'encoder':'fixture'})
    with activate(config):
        producer=products.adapter(encoder,producer_id='producer-v1')
        a=producer(counts,None,tmp_path/'a')
        monkeypatch.setattr(products,'runtime',lambda backend:pytest.fail('Consumer runtime must not affect extraction'))
        # Consumer must not call the encoder or inspect installed GPU dependencies.
        consumer=products.adapter(lambda *args:pytest.fail('CPU extraction'),consumer=True,producer_id='producer-v1')
        b=consumer(counts,None,tmp_path/'b')
        pd.testing.assert_frame_equal(a.features,b.features);assert len(calls)==1
        from omiclass.foundation.io import save_shared_frame,load_frame
        save_shared_frame(tmp_path/'pointer.npz',b.shared_payload)
        pd.testing.assert_frame_equal(load_frame(tmp_path/'pointer.npz'),b.features)
        with pytest.raises(ValueError,match='not completed'):
            consumer(counts*2,None,tmp_path/'different')
        with pytest.raises(ValueError,match='producer identity'):
            products.adapter(encoder,consumer=True,producer_id='other')(counts,None,tmp_path/'wrong')


def test_walltime_warning_stops_at_checkpoint_boundary(tmp_path,monkeypatch):
    from omiclass_runtime.signals import handling,InterruptedRun
    from omiclass.train.execution import Store
    import signal
    monkeypatch.setenv('OMICLASS_CHECKPOINT_ROOT',str(tmp_path/'checkpoint'))
    def calculate():
        os.kill(os.getpid(),signal.SIGUSR1)
        return {'finished':True}
    with pytest.raises(InterruptedRun),handling():
        Store('warning',checkpoint=True).compute(('same',),calculate)
    # The warning occurred inside calculate; the just-completed unit was committed.
    assert Store('warning',checkpoint=True).compute(('same',),lambda:pytest.fail('Recomputed committed work'))=={'finished':True}


def test_container_entrypoint_uses_unique_provenance(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location('portable_entrypoint',SOURCE/'docker/portable_entrypoint.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setenv('OMICLASS_LOGS_ROOT',str(tmp_path))
    monkeypatch.setenv('TMPDIR',str(tmp_path))
    calls=[];monkeypatch.setattr(module.os,'execvp',lambda executable,argv:calls.append(argv))
    module.main(['python','-V']);module.main(['python','-V'])
    assert len(list((tmp_path/'container-provenance').glob('*.json')))==2 and calls==[['python','-V']]*2


def test_concurrent_product_miss_publishes_once(config,tmp_path):
    code='''
import sys,time
from pathlib import Path
import pandas as pd
from omiclass_runtime.config import load,activate
from omiclass_runtime import products
from omiclass.foundation.extraction import Extraction
from omiclass_runtime.io import atomic
config=load(sys.argv[1],environ={})
products.request=lambda *args,**kw:dict(backend='fixture',input='same ordered numeric values')
def encoder(counts,cfg,out,metadata=None,**options):
    with open(sys.argv[2],'a') as f:f.write('encoder called\\n')
    time.sleep(.2)
    Path(out).mkdir()
    return Extraction(counts.T,{'fixture':True})
with activate(config):
    products.adapter(encoder,producer_id='pinned-fixture')(pd.DataFrame([[1.,2.]],index=['g'],columns=['a','b']),None,Path(sys.argv[3]))
'''
    path=tmp_path/'config.json';atomic(path,config)
    counter=tmp_path/'calls.txt'
    processes=[subprocess.Popen([sys.executable,'-B','-c',code,str(path),str(counter),str(tmp_path/('consumer'+str(i)))],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for i in range(2)]
    for p in processes:
        out,err=p.communicate(timeout=60);assert p.returncode==0,err
    assert counter.read_text().splitlines()==['encoder called']
    assert len(list((Path(config['roots']['artifacts'])/'frozen-products-v1').glob('*/product.json')))==1


def test_full_status_checks_payloads_without_writing(config,tmp_path):
    from omiclass_runtime.status import summarize
    from omiclass_runtime.stages import node_directory
    from omiclass_runtime.io import sha256
    payload=tmp_path/'payload';payload.write_text('measurement')
    context=tmp_path/'context.json';atomic(context,dict(prepared_hashes={str(payload):sha256(payload)}))
    node=dict(id='prepare:fixture',task='fixture',stage='prepare',seed=11,key='',backend='cpu',availability='eligible',reasons=[])
    graph=dict(config=config,nodes=[node])
    state=node_directory(config,node)/'state.json'
    atomic(state,dict(status='complete',result=dict(context=str(context),sha256=sha256(context))))
    before=state.read_bytes();assert summarize(graph,verify=True)['counts']['complete']==1
    payload.write_text('changed')
    assert summarize(graph,verify=True)['counts']['invalid']==1
    assert state.read_bytes()==before


def test_inventory_preflight_selects_cpu_and_is_read_only(config):
    from omiclass_runtime.assets import validate,inventory
    document=inventory(config)
    assert document['upstreams']['BulkRNABert']['revision']
    assert any(i['destination'].endswith('layers/torch_model.py') for i in document['items'])
    result=validate(config,tasks=['als/internal'],backends=['cpu'])
    assert not result['valid']
    assert not any(row['kind'].startswith('encoder_') for row in result['items'])
    assert not any(Path(p).exists() for p in config['roots'].values())


def test_prediction_only_never_submits_or_fits_source_nodes(config):
    from omiclass_runtime.graph import build
    from omiclass_runtime.slurm import batches
    from omiclass_runtime.stages import run_node
    graph=build(config,tasks=['brca/scanb'],seeds=[11],backends=['cpu'],classifiers=['lr'],prediction_only=True)
    assert sum(n['stage']=='predict' for n in graph['nodes'])==8
    source=next(n for n in graph['nodes'] if n.get('consume_only'))
    scheduled={id for batch in batches(graph) for id in batch['nodes']}
    assert all(n['stage'].startswith('predict') for n in graph['nodes'] if n['id'] in scheduled)
    with pytest.raises(ValueError,match='source stage is not complete'):run_node(graph,source['id'])
    assert not any(Path(p).exists() for p in config['roots'].values())


def test_runtime_resolves_rscript_and_passes_configured_library(config,monkeypatch):
    import omiclass_runtime.config as settings
    config.update(rscript='Rscript',r_library='/runtime/R/library')
    monkeypatch.setattr(settings.shutil,'which',lambda name:'/runtime/bin/Rscript')
    before=os.environ.get('R_LIBS_USER')
    monkeypatch.setenv('OMICLASS_VERIFIED_CACHE_ALIASES','historical-alias.json')
    with activate(config):
        assert os.environ['OMICLASS_RSCRIPT']=='/runtime/bin/Rscript'
        assert os.environ['R_LIBS_USER']=='/runtime/R/library'
        assert 'OMICLASS_VERIFIED_CACHE_ALIASES' not in os.environ
    assert os.environ.get('R_LIBS_USER')==before
    assert os.environ['OMICLASS_VERIFIED_CACHE_ALIASES']=='historical-alias.json'


def test_job_signature_survives_container_interpreter_paths(config):
    from omiclass_runtime.catalogue import training_plan
    from omiclass_runtime.graph import job_identity
    with activate(config):plan=training_plan('als/hiseq',11,config)
    job=next(j for j in plan['jobs'] if j['condition']=='fsva_exact')
    relocated=copy.deepcopy(job)
    relocated['kwargs']['batch_correction'].update(rscript_path='/opt/runtime/bin/Rscript',r_library_path='/opt/runtime/lib/R/library')
    relocated['kwargs']['bulkrnabert']['python_executable']='/opt/runtime/bin/python'
    assert job_identity(job)==job_identity(relocated)
    relocated['kwargs']['batch_correction']['n_factors']+=1
    assert job_identity(job)!=job_identity(relocated)


def test_scheduler_resolves_raw_and_array_job_aliases(monkeypatch):
    from omiclass_runtime import status
    response=type('Accounting',(),dict(returncode=0,
        stdout='567|123_0|RUNNING|00:01:02|2G|00:00:40|\n567.batch|123_0.batch|RUNNING|00:01:02|||\n'))()
    monkeypatch.setattr(status.subprocess,'run',lambda *a,**kw:response)
    states=status.scheduler_states(['567'])
    assert states['567']==states['123_0']
    assert states['123_0']['state']=='RUNNING'
    assert '567.batch' not in states
