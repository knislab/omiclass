"""Unfinished consumers read verified historical products across run roots."""
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from test_stage_adoption import case
from omiclass_runtime.config import activate
from omiclass_runtime.io import atomic,identity,read,sha256
from omiclass_runtime import stage_adoption as adoption

REPO=Path(__file__).resolve().parents[1]


@pytest.fixture
def recovered(case,monkeypatch):
    from omiclass.config.schema import Config
    from omiclass.foundation.io import save_frame
    from omiclass_runtime.graph import job_identity
    from omiclass_runtime.stages import node_directory
    from omiclass.train import execution
    monkeypatch.setattr(execution,'_identity',None)
    old=read(case['original']);target=case['target']
    split={'train_index':['a','b'],'test_index':['c']}
    matrix=pd.DataFrame([[1.,2.,3.],[4.,5.,6.]],index=['g1','g2'],columns=['a','b','c'])
    raw=case['expression'];matrix.to_csv(raw)
    metadata=raw.with_name('metadata.csv')
    pd.DataFrame({'label':['A','B','A']},index=matrix.columns).to_csv(metadata)
    shared=Path(old['config']['roots']['results'])/'seed_11/shared';shared.mkdir(parents=True)
    # Distinct logical inputs deliberately resolve to the same basename.
    for name,scale in [('expression.csv',1),('bert_tpm.csv',10)]:
        canonical=Path(old['config']['roots']['artifacts'])/name/'matrix.csv'
        canonical.parent.mkdir(parents=True);(matrix*scale).to_csv(canonical)
        (shared/name).symlink_to(canonical)
    shutil.copyfile(metadata,shared/'foundation_metadata.csv');atomic(shared/'split.json',split)
    context=dict(sample_ids=list(matrix.columns),split=split,
        source_identities={str(p):dict(sha256=sha256(p),bytes=p.stat().st_size) for p in (raw,metadata)},
        prepared_hashes={str(p):sha256(p) for p in shared.iterdir()})
    atomic(shared/'context.json',context)
    def make_plan(config):
        seed_root=Path(config['roots']['results'])/'seed_11';shared=seed_root/'shared'
        jobs=[]
        for name in ('historical','unfinished'):
            output=seed_root/'gpu'/name/'ATTEMPT/output'
            cfg=Config(project=dict(meta_path=str(shared/'foundation_metadata.csv'),cluster_column='label',
                classes_names=['A','B'],out_dir=str(output),split_data_dir=str(output)),
                foundation=dict(enabled=True,model='bulkformer',split_path=str(shared/'split.json'),correction='none'),
                runtime=dict(random_state=11))
            jobs.append(dict(id=name,lane='gpu',kind='foundation',model='bulkformer',condition='none',
                classifier='lr',comparison_group='group',expression=str(shared/'expression.csv'),
                external=None,kwargs=cfg.model_dump(mode='json')))
        return dict(task='fixture/internal',seed=11,seed_root=str(seed_root),shared=str(shared),jobs=jobs,
            identity=identity(config),definition=dict(expression=str(raw),metadata=str(metadata),label='label',split={},protocol='internal'))
    def plan(config):
        with activate(config):return make_plan(config)
    def training_plan(task,seed,config):return plan(config)
    monkeypatch.setattr('omiclass_runtime.catalogue.training_plan',training_plan)
    monkeypatch.setattr('omiclass_runtime.stages.training_plan',training_plan)
    for graph in (old,target):
        p=plan(graph['config']);job=p['jobs'][0]
        nodes=[]
        for stage,dependencies in [('prepare',[]),('normalize',['prepare']),('extract',['normalize']),
                                   ('classify',['extract'])]:
            node=dict(id=stage,stage=stage,task=p['task'],seed=11,key='historical' if stage=='classify' else stage,
                backend='cpu',dependencies=dependencies,availability='eligible',reasons=[],seed_root=p['seed_root'])
            if stage!='prepare':node['job']=dict(id=job['id'],signature=job_identity(job))
            if stage=='classify':node.update(lane='gpu',classifier='lr')
            nodes.append(node)
        graph.update(nodes=nodes,identity=None);graph['identity']=identity({k:v for k,v in graph.items() if k!='identity'})
    specs=dict(normalize=dict(backend='fixture',input='same measurements'),
               extract=dict(backend='fixture',input='same measurements',implementation='reviewed-old-code'))
    products={}
    for stage in ('normalize','extract'):
        directory=Path(old['config']['roots']['artifacts'])/('frozen-products-v1' if stage=='extract' else 'normalized-products-v2')/stage
        directory.mkdir(parents=True)
        files={}
        if stage=='normalize':
            save_frame(directory/'normalized.npz',matrix);files['normalized.npz']=sha256(directory/'normalized.npz')
        else:
            save_frame(directory/'features.npz',matrix.T)
            atomic(directory/'metadata.json',{'retained':True})
            files={name:sha256(directory/name) for name in ('features.npz','metadata.json')}
        document=dict(status='complete',request_id=identity(specs[stage]),producer={},files=files,dependencies=[])
        if stage=='extract':document.update(request=specs[stage],samples=list(matrix.columns),features=list(matrix.index),token_cache=None)
        atomic(directory/'product.json',document)
        products[stage]=dict(manifest=str(directory/'product.json'),sha256=sha256(directory/'product.json'))
    def classifier_receipt(p,name,score):
        from full_runs._shared.catalogue import remap
        job=next(j for j in p['jobs'] if j['id']==name)
        root=Path(p['seed_root'])/'gpu'/name;attempt=root/'attempt_0001';output=attempt/'output'
        output.mkdir(parents=True)
        atomic(output/'split.json',split);(output/'model.joblib').write_bytes(b'frozen model fixture')
        atomic(output/'export_verification.json',dict(model=dict(loaded=True,predicted=True,refitted=False,
            sample_ids=['c'],max_probability_difference=0,path=str(output/'model.joblib'),sha256=sha256(output/'model.joblib'))))
        (output/'leaderboard.csv').write_text('model,selection_score_mean,selection_scoring\n'+name+','+str(score)+',f1_macro\n')
        atomic(attempt/'request.json',dict(fingerprint=name,job=remap(job,{str(root/'ATTEMPT'):str(attempt)})))
        verification=dict(models=['model'])
        atomic(attempt/'worker_result.json',dict(status='complete',verification=verification,out_dir=str(output),versions={}))
        files={str(f.relative_to(attempt)):sha256(f) for f in attempt.rglob('*') if f.is_file()}
        atomic(root/'state.json',dict(status='complete',fingerprint=name,attempt=str(attempt),artifacts=files,
            worker_result_sha256=sha256(attempt/'worker_result.json'),verification=verification))
        return root/'state.json'
    receipt=classifier_receipt(plan(old['config']),'historical',.8)
    results=dict(prepare=dict(context=str(shared/'context.json'),sha256=sha256(shared/'context.json')),
        normalize=dict(products=[products['normalize']]),extract=dict(products=[products['extract']]),
        classify=dict(receipt=str(receipt),sha256=sha256(receipt)))
    for node in old['nodes']:
        atomic(node_directory(old['config'],node)/'state.json',dict(status='complete',node_identity=identity(node),
            source_identity=identity({}),result=results[node['stage']]))
    atomic(case['original'],old)
    before={str(p):sha256(p) for p in case['project'].rglob('*') if p.is_file()}
    report=adoption.prepare(target,case['original'],case['project'],case['destination'],execute=True,
        approved_changes=case['approved'],expected_completed=4)
    assert report['valid'],report['errors']
    graph=read(report['manifest'])
    return dict(case=case,graph=graph,plan=plan(graph['config']),matrix=matrix,products=products,specs=specs,
                before=before,classifier_receipt=classifier_receipt)


@pytest.mark.parametrize('partial',[False,True])
def test_cpu_and_gpu_consumers_retain_logical_input_names(recovered,partial):
    from omiclass_runtime.stages import encoder_input,prepared
    from omiclass.utils.io import load_matrix
    graph=recovered['graph'];plan=recovered['plan'];shared=Path(plan['shared'])
    if partial:
        shared.mkdir(parents=True)
        (shared/'matrix.csv').symlink_to(Path(recovered['products']['normalize']['manifest']).parent/'normalized.npz')
    with activate(graph['config']):
        adoption.session(graph)
        _,context=prepared(plan)
        for name,scale in [('expression.csv',1),('bert_tpm.csv',10)]:
            assert (shared/name).is_symlink()
            pd.testing.assert_frame_equal(load_matrix(shared/name),recovered['matrix']*scale)
        counts,cfg,metadata=encoder_input(plan,plan['jobs'][1])
        pd.testing.assert_frame_equal(counts,recovered['matrix'])
        assert metadata.index.tolist()==['a','b','c']
        assert read(cfg.foundation.split_path)==context['split']
        rebound=adoption.rebind_job(plan,dict(plan['jobs'][1],normalization_source=str(shared/'expression.csv')))
        assert Path(rebound['expression']).name=='matrix.csv' and Path(rebound['expression']).is_file()
        assert Path(rebound['normalization_source'])==Path(rebound['expression'])
    assert recovered['before']=={str(p):sha256(p) for p in recovered['case']['project'].rglob('*') if p.is_file()}


def test_unfinished_gpu_and_cpu_workers_read_adopted_products(recovered,monkeypatch,tmp_path):
    from omiclass_runtime import products
    from omiclass.foundation import extraction
    graph=recovered['graph'];counts=recovered['matrix']
    monkeypatch.setattr(products,'normalization_request',lambda *a,**kw:recovered['specs']['normalize'])
    monkeypatch.setattr(products,'request',lambda *a,**kw:dict(recovered['specs']['extract'],implementation='reviewed-new-code'))
    with activate(graph['config']):
        adoption.session(graph)
        with adoption.executing(dict(dependencies=['normalize'])):
            historical=adoption.normalization()
            with products.normalized_input(counts,None,None,{},adopted_manifest=historical):
                pd.testing.assert_frame_equal(extraction.continuous_input(counts,None),counts)
        monkeypatch.setattr(products,'runtime',lambda *a:pytest.fail('Consumer must not load GPU runtime'))
        consumer=products.adapter(lambda *a,**kw:pytest.fail('Historical encoder must not execute'),consumer=True)
        result=consumer(counts,None,tmp_path/'new-head-input')
        pd.testing.assert_frame_equal(result.features,counts.T)
        assert Path(result.shared_payload['path']).is_relative_to(recovered['case']['project'])
        assert not list(Path(graph['config']['roots']['artifacts']).glob('frozen-products-v1/*/features.npz'))
    assert recovered['before']=={str(p):sha256(p) for p in recovered['case']['project'].rglob('*') if p.is_file()}


def test_unfinished_comparison_reads_mixed_historical_and_current_receipts(recovered,tmp_path):
    from omiclass_runtime import stages
    plan=recovered['plan'];graph=recovered['graph']
    recovered['classifier_receipt'](plan,'unfinished',.7)
    node=dict(stage='compare',task=plan['task'],seed=11,lane='gpu',key='group',configuration_ids=['historical','unfinished'])
    with activate(graph['config']):
        adoption.session(graph)
        result=stages.execute(graph['config'],node,tmp_path,1)
        assert result['status']=='complete' and result['selected_task']=='historical'
        assert result['holdout_used'] is False and len(result['candidates'])==2
    assert recovered['before']=={str(p):sha256(p) for p in recovered['case']['project'].rglob('*') if p.is_file()}


def test_fresh_installed_worker_resolves_prepared_inputs_and_products(recovered,tmp_path):
    from omiclass_runtime.products import implementation
    installed=tmp_path/'site-packages'
    shutil.copytree(REPO/'omiclass_runtime',installed/'omiclass_runtime',ignore=shutil.ignore_patterns('__pycache__'))
    request=tmp_path/'consumer.json'
    with activate(recovered['graph']['config']):expected_implementation=implementation()
    atomic(request,dict(graph=recovered['graph'],plan=recovered['plan'],specs=recovered['specs'],
                        implementation=expected_implementation))
    script=r'''
import sys
from pathlib import Path
sys.path[:0]=sys.argv[1:3]
from omiclass_runtime.config import activate
from omiclass_runtime.catalogue import bootstrap
from omiclass_runtime.io import read
from omiclass_runtime import stage_adoption as adoption,products,stages
from omiclass.foundation import extraction
request=read(sys.argv[3]);graph=request['graph'];plan=request['plan']
assert Path(adoption.__file__).parent==Path(sys.argv[1])/'omiclass_runtime'
with activate(graph['config']):
    bootstrap(graph['config'])
    adoption.session(graph)
    stages.prepared(plan)
    counts,cfg,metadata=stages.encoder_input(plan,plan['jobs'][1])
    assert counts.columns.tolist()==metadata.index.tolist()==['a','b','c']
    assert Path(adoption.rebind_job(plan,plan['jobs'][1])['expression']).is_file()
    assert products.implementation()==request['implementation']
    products.normalization_request=lambda *a,**kw:request['specs']['normalize']
    with adoption.executing(dict(dependencies=['normalize'])):
        with products.normalized_input(counts,cfg,metadata,{},adopted_manifest=adoption.normalization()):
            assert extraction.continuous_input(counts,cfg).equals(counts)
    products.request=lambda *a,**kw:dict(request['specs']['extract'],implementation=request['implementation'])
    def forbidden(*a,**kw):raise AssertionError('Historical encoder recomputed')
    result=products.adapter(forbidden,consumer=True)(counts,cfg,Path(sys.argv[4]))
    assert result.features.equals(counts.T)
'''
    result=subprocess.run([sys.executable,'-I','-B','-c',script,str(installed),str(REPO),str(request),str(tmp_path/'consumer')],
                          text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert recovered['before']=={str(p):sha256(p) for p in recovered['case']['project'].rglob('*') if p.is_file()}


def test_existing_wrong_alias_is_rejected_without_replacing_it(recovered):
    plan=recovered['plan'];shared=Path(plan['shared']);shared.mkdir(parents=True)
    wrong=Path(recovered['products']['extract']['manifest'])
    (shared/'expression.csv').symlink_to(wrong)
    with activate(recovered['graph']['config']):
        with pytest.raises(ValueError,match='alias changed'):adoption.prepared(plan,materialize=True)
    assert (shared/'expression.csv').resolve()==wrong
