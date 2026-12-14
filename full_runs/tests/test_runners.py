"""Bounded configuration/orchestration tests; no real training or extraction."""
import copy
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME))
sys.path.insert(0,str(HOME.parent))
sys.dont_write_bytecode=True

from _shared import runner
from _shared.catalogue import build_plan,registry,validate_schema,api_kwargs,remap
from _shared.common import atomic,identity,read,sha256,lock
from _shared.verification import verify_training,verify_receipt,inventory

TASKS=[name for name,task in registry()[0]['tasks'].items() if task['protocol']!='prediction_only']


@pytest.mark.parametrize('task',TASKS)
def test_catalogue_seed_resources_and_schema(task):
    plan=build_plan(task,61,7)
    na=task.endswith('/internal')
    assert len(plan['expected']['cpu'])==(2 if na else 6)
    assert len(plan['expected']['gpu'])==(20 if na else 40)
    assert set(plan['expected']['cpu']).isdisjoint(plan['expected']['gpu'])
    assert len({j['id'] for j in plan['jobs']})==len(plan['jobs'])
    for job in plan['jobs']:
        cfg=validate_schema(job)
        assert cfg.runtime.random_state==61 and cfg.runtime.n_jobs==7
        if job['lane']=='cpu':
            assert not cfg.foundation.enabled
            assert job['kwargs']['split_json']==str(Path(plan['shared'])/'split.json')
            assert job['kwargs']['reuse_split']
        else:
            assert cfg.foundation.enabled and cfg.foundation.split_path==Path(plan['shared'])/'split.json'
            assert cfg.foundation.extraction_seed==61
            backend='cellfm' if job['model'].startswith('cellfm') else job['model']
            assert getattr(cfg,backend).reduction.random_state==61
            assert not cfg.runtime.feature_selection.enabled
            if backend=='cellfm':
                assert cfg.cellfm.random_state==61
                assert cfg.cellfm.num_views==(1 if job['model']=='cellfm_1view' else 20)
            assert cfg.foundation.representation in {'full','supervised','pca','supervised_pca'}
            assert cfg.foundation.correction==job['condition']
    if na:
        assert all(j['condition']=='none' for j in plan['jobs'])
        assert any(x.get('status')=='N/A' for x in plan['exclusions'])


@pytest.mark.parametrize('task',TASKS)
@pytest.mark.parametrize('lane',['cpu','gpu'])
def test_all_entrypoints_dry_run(task,lane,tmp_path):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    tag='pytest_dryrun_'+tmp_path.name
    expected_plan=build_plan(task,11,16,run_tag=tag)
    namespace=Path(expected_plan['seed_root'])
    before={p:sha256(p) for p in namespace.rglob('*') if p.is_file()}
    result=subprocess.run([sys.executable,'-B',str(HOME/task/f'run_{lane}.py'),
        '--seed','11','--n-jobs','16','--dry-run','--validate-schema','--run-tag',tag],
        capture_output=True,text=True,env=env,check=True)
    output=json.loads(result.stdout)
    assert output['schema_validation']=='passed'
    assert output['required_experiments']==len(output['expected'][lane])
    assert output['classification_configurations']==output['training_api_calls']
    if task=='cll/dkfz':
        assert len(output['blocked_configurations'])==(200 if lane=='gpu' else 8)
        assert output['runnable_training_api_calls']==(0 if lane=='gpu' else 16)
    assert output['seed_root']==expected_plan['seed_root']
    assert len(list((HOME/task).glob('run_*.py')))==2
    assert before=={p:sha256(p) for p in namespace.rglob('*') if p.is_file()}


def test_frozen_api_loading_roundtrip(tmp_path):
    from omiclass.config.loaders import freeze_config,load_config
    for task in TASKS:
        plan=build_plan(task,73,3)
        selected=[plan['jobs'][0]] + [j for j in plan['jobs'] if j.get('normalization_source')]
        selected += [next(j for j in plan['jobs'] if j.get('model')==m and j['representation']=='supervised_pca' and 'omiclass' in j.get('classifiers',[]))
                     for m in ['bulkformer','bulkrnabert','cellfm_1view','cellfm_20view']]
        for number,job in enumerate(selected):
            job=copy.deepcopy(job)
            root=tmp_path/task/str(number)
            job['kwargs']['project'].update(out_dir=str(root),split_data_dir=str(root))
            cfg=validate_schema(job)
            freeze_config(cfg,root)
            loaded=load_config(api_kwargs(job))
            assert loaded.model_dump(mode='json')==cfg.model_dump(mode='json')
            assert loaded.runtime.random_state==73


def test_fixed_assignments_and_njobs_do_not_change_science():
    for task in TASKS:
        p=build_plan(task,11,1)
        assert p['identity']==build_plan(task,11,16)['identity']
        assert p['identity']!=build_plan(task,61,1)['identity']
        if task in {'ball/internal','brca/internal','brca/apollo'}:
            assert p['definition']['split']==build_plan(task,61,1)['definition']['split']
        if task in {'als/hiseq','ibd/ibdmdb','ibd/gse235236'}:
            assert p['definition']['split']['holdout']==build_plan(task,61,1)['definition']['split']['holdout']


def test_cll_uses_native_seeded_80_20_without_additional_test_list():
    for task in ['cll/internal','cll/dkfz']:
        plan=build_plan(task,11,16)
        if plan['definition'].get('_missing_private_protocol'):pytest.skip('Private cohort protocol not installed')
        assert plan['definition']['split']==dict(kind='native',holdout=None)
        assert len(plan['definition']['sample_order'])==625
        assert len(set(plan['definition']['sample_order']))==625
        assert plan['definition']['donor_overlap_policy']=='preserve_original_sample_protocol'
        for job in plan['jobs']:
            assert job['kwargs']['project']['hold_out_path'] is None
            assert job['kwargs']['runtime']['split']==dict(method='stratified',train_ratio=0.8)


def test_unsafe_paths_and_scientific_settings_rejected(tmp_path):
    for seed,jobs in [(-1,1),(2**32,1),(11,0),(11,-2)]:
        with pytest.raises(ValueError):build_plan('ball/internal',seed,jobs)
    with pytest.raises(ValueError):build_plan('ball/internal',11,1,run_tag='../escape')
    path=tmp_path/'settings.json';path.write_text('{"runtime":{"cv_folds":2}}')
    with pytest.raises(ValueError,match='path_replacements'):build_plan('ball/internal',11,1,settings=path)
    with lock(tmp_path/'test.lock'):
        with pytest.raises(RuntimeError,match='Another runner'):
            with lock(tmp_path/'test.lock',blocking=False):pass


def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def fixture_candidates(job):
    native=['plain_random_forest','light_gbm','xgboost','stacked_ensemble']
    if job['kind']=='core':return sorted(native+['mlp','svm','logistic_regression']) if job.get('classifiers') else native
    return sorted(['omiclass__'+key for key in native]+[
        'mlp__article_mlp','mlp_smote__article_mlp','svm__svm','lr__logistic_regression'])


def fake_output(request, *, omit_model=False, failed=False):
    job=request['job'];attempt=Path(request['attempt']);plan=request['plan']
    run=Path(job['kwargs']['project']['out_dir'])/'Omiclass-fixture'
    run.mkdir(parents=True)
    split=read(Path(plan['shared'])/'split.json')
    (run/'config.freeze.yaml').write_text('fixture: true\n')
    atomic(run/'split.json',split)
    models=fixture_candidates(job)
    csv_write(run/'leaderboard.csv',[dict(model=name,status='failed' if failed else 'ok',f1_macro_mean=0.5,accuracy_mean=0.5,precision_macro_mean=0.5,recall_macro_mean=0.5,selection_score_mean=0.5,selection_scoring='f1_macro') for name in models])
    csv_write(run/'test_metrics.csv',[dict(model=name,n_test=len(split['test_index']),accuracy=0.5,f1_macro=0.5,precision_macro=0.5,recall_macro=0.5) for name in models])
    for name in models:
        path=run/'train_artifacts'/f'{name}.joblib';path.parent.mkdir(exist_ok=True);path.write_bytes(b'fixture model only; never unpickled')
    if job['kind']=='foundation':
        asset=run/'encoder-fixture.bin';asset.write_bytes(b'synthetic encoder identity; never loaded')
        atomic(run/'selection.json',dict(selected_model=models[0],scoring='f1_macro',source='training_outer_cv',holdout_used=False))
        for path in ['cv_metrics.csv','oof_predictions.csv','cv_results.joblib','final_report.html']:
            (run/path).write_text('synthetic fixture only')
        (run/'reports').mkdir()
        for name in models:(run/f'reports/{name}.html').write_text('synthetic report fixture')
        signed={f'train_artifacts/{name}.joblib':sha256(run/'train_artifacts'/f'{name}.joblib') for name in models}
        signed['config.freeze.yaml']=sha256(run/'config.freeze.yaml')
        atomic(run/'foundation.json',dict(status='complete',format_version=2,model=job['model'],
            classifier='omiclass',classifiers=job['classifiers'],model_classifiers={name:name.split('__')[0] for name in models},representation=job['representation'],pooling=job['pooling'],
            models={name:f'train_artifacts/{name}.joblib' for name in models},
            artifact_sha256=signed,selected_model=models[0]))
        manifest=read(run/'foundation.json')
        manifest['encoder_assets']={'checkpoint_path':dict(path=str(asset),sha256=sha256(asset))}
        atomic(run/'foundation.json',manifest)
        csv_write(run/'holdout_predictions.csv',[dict(model=name,sample_id=sid) for name in models for sid in split['test_index']])
    else:
        atomic(run/'preprocessing/scoped.json',dict(train_ids=split['train_index'],test_ids=split['test_index'],
            selected_model=models[0],model_path=f'train_artifacts/{models[0]}.joblib'))
    if job['kind']=='core' and job.get('classifiers'):
        families={name:('lr' if name=='logistic_regression' else name if name in {'mlp','svm'} else 'omiclass') for name in models}
        atomic(run/'classification.json',dict(status='complete',classifiers=job['classifiers'],models={name:f'train_artifacts/{name}.joblib' for name in models},model_classifiers=families,selected_model=models[0]))
        atomic(run/'selection.json',dict(selected_model=models[0],scoring='f1_macro',source='training_outer_cv',holdout_used=False))
        for path in ['cv_metrics.csv','oof_predictions.csv','cv_results.joblib','final_report.html']:
            (run/path).write_text('synthetic comparison fixture')
        (run/'reports').mkdir(exist_ok=True)
        for name in models:(run/f'reports/{name}.html').write_text('synthetic native report')
    if omit_model:
        (run/'train_artifacts'/f'{models[0]}.joblib').unlink()
    verification=verify_training(run,job,split,models)
    atomic(attempt/'worker_result.json',dict(status='complete',out_dir=str(run),verification=verification,external=None,
                                           certified_artifacts=inventory(attempt)))
    return run


@pytest.fixture
def tiny_launcher(tmp_path,monkeypatch):
    base=build_plan('ball/internal',11,2)
    root=tmp_path/'integration/seed_11'
    plan=remap(base,{base['seed_root']:str(root)})
    plan['jobs']=[j for j in plan['jobs'] if j['lane']=='cpu']+[j for j in plan['jobs'] if j['lane']=='gpu'][:2]
    plan['expected']={lane:[j['id'] for j in plan['jobs'] if j['lane']==lane] for lane in ['cpu','gpu']}
    plan['identity']=identity(plan)
    monkeypatch.setattr(runner,'build_plan',lambda *a,**k:copy.deepcopy(plan))
    import _shared.inputs as inputs
    monkeypatch.setattr(inputs,'source_identities',lambda p:{'fixture':{'sha256':'abc'}})
    def prepare(p,sources):
        shared=Path(p['shared']);shared.mkdir(parents=True,exist_ok=True)
        split=dict(train_index=['a','b','c','d'],test_index=['e','f'])
        atomic(shared/'split.json',split)
        atomic(shared/'context.json',dict(prepared_hashes={str(shared/'split.json'):sha256(shared/'split.json')}))
        return dict(split=split)
    monkeypatch.setattr(inputs,'prepare_shared',prepare)
    calls=[]
    def invoke(command,**kwargs):
        request=read(command[-1]);calls.append(request['job']['id']);fake_output(request)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runner.subprocess,'run',invoke)
    return plan,calls


def test_completion_restart_tamper_and_lane_independence(tiny_launcher):
    plan,calls=tiny_launcher;root=Path(plan['seed_root'])
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2'])==0
    report=read(root/'status.json')
    assert report['cpu_complete'] and not report['gpu_complete'] and not report['entire_seed_complete']
    assert runner.main('ball/internal','gpu',['--seed','11','--n-jobs','2'])==0
    assert read(root/'status.json')['entire_seed_complete']

    count=len(calls)
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2'])==0
    assert len(calls)==count
    job=next(j for j in plan['jobs'] if j['lane']=='cpu')
    receipt=read(runner.state_path(plan,job))
    artifact=next(Path(receipt['attempt']).rglob('plain_random_forest.joblib'))
    artifact.write_bytes(b'changed model')
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2','--status'])==1
    assert not read(root/'status.json')['entire_seed_complete']
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2'])==0
    assert len(calls)==count+1
    assert artifact.read_bytes()==b'changed model'  # earlier attempt retained
    assert read(root/'status.json')['entire_seed_complete']


def test_blocked_requirements_do_not_prevent_runnable_jobs_or_bless_seed(tiny_launcher,monkeypatch):
    import _shared.compatibility as compatibility
    plan,calls=tiny_launcher
    blocked_id=plan['expected']['gpu'][-1]
    monkeypatch.setattr(compatibility,'availability',lambda plan:({blocked_id:'incompatible measured input'},{}))
    args=['--seed','11','--n-jobs','2']
    assert runner.main(plan['task'],'cpu',args)==0
    assert runner.main(plan['task'],'gpu',args)==1
    assert blocked_id not in calls
    report=read(Path(plan['seed_root'])/'status.json')
    assert report['runnable_subset_complete'] and not report['entire_seed_complete']
    assert len(report['blocked_configurations'])==1 and blocked_id in report['expected_configurations']['gpu']
    assert read(runner.state_path(plan,next(j for j in plan['jobs'] if j['id']==blocked_id)))['status']=='blocked'
    assert runner.main(plan['task'],'gpu',args+['--runnable-only'])==0
    count=len(calls)
    assert runner.main(plan['task'],'gpu',args+['--status','--runnable-only'])==0
    assert len(calls)==count
    monkeypatch.setattr(compatibility,'availability',lambda plan:({},{}))
    assert runner.main(plan['task'],'gpu',args)==0
    assert calls[-1]==blocked_id and read(Path(plan['seed_root'])/'status.json')['entire_seed_complete']


def test_annotation_copies_are_identical_ignored_and_resolve_both_loaders():
    import pandas as pd
    from omiclass.utils.gene_symbols import get_gene_symbols
    from omiclass.features.cellfm import _load_ensembl_symbol_map
    path=HOME/'resources/annotations/manifest.json'
    if not path.is_file():pytest.skip('Authorized external annotation copies not installed')
    manifest=read(path)
    for rec in manifest.values():
        assert sha256(rec['copy'])==sha256(rec['source'])==rec['sha256']
        assert subprocess.run(['git','check-ignore','-q',rec['copy']],cwd=HOME.parent).returncode==0
    cfg=validate_schema(build_plan('cll/internal',11,1)['jobs'][0])
    annotation=pd.read_csv(cfg.normalization.annotation_path,index_col=0)
    gene=annotation.index[0]
    assert get_gene_symbols([gene],cfg)==[annotation.loc[gene,'gene_name']]
    assert _load_ensembl_symbol_map(HOME/'resources/annotations/gencode_v34_GRCh38_hg38.csv')


def test_zero_exit_incomplete_worker_is_failure(tiny_launcher,monkeypatch):
    plan,calls=tiny_launcher
    monkeypatch.setattr(runner.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0))
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2'])==1
    report=read(Path(plan['seed_root'])/'status.json')
    assert not report['cpu_complete'] and not report['entire_seed_complete']
    assert len(report['failed_configurations'])==2


def test_changed_fingerprint_and_missing_metrics_never_complete(tiny_launcher):
    plan,calls=tiny_launcher
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2'])==0
    job=plan['jobs'][0];receipt=read(runner.state_path(plan,job))
    assert not verify_receipt(receipt,'different')[0]
    next(Path(receipt['attempt']).rglob('test_metrics.csv')).unlink()
    assert not verify_receipt(receipt,receipt['fingerprint'])[0]


def test_interrupted_parent_recovers_only_certified_outputs(tiny_launcher):
    plan,calls=tiny_launcher
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2'])==0
    job=plan['jobs'][0];path=runner.state_path(plan,job);receipt=read(path)
    count=len(calls)
    atomic(path,dict(status='running',fingerprint=receipt['fingerprint'],attempt=receipt['attempt']))
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2'])==0
    assert len(calls)==count
    # A partially recorded result cannot bless artifacts altered after the
    # worker certified them, even if the parent never wrote its own receipt.
    atomic(path,dict(status='running',fingerprint=receipt['fingerprint'],attempt=receipt['attempt']))
    next(Path(receipt['attempt']).rglob('plain_random_forest.joblib')).write_bytes(b'altered')
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2'])==0
    assert len(calls)==count+1


def test_encoder_loss_and_shared_split_tamper_invalidate_completion(tiny_launcher):
    plan,calls=tiny_launcher
    for lane in ['cpu','gpu']:
        assert runner.main('ball/internal',lane,['--seed','11','--n-jobs','2'])==0
    job=next(j for j in plan['jobs'] if j['lane']=='gpu')
    receipt=read(runner.state_path(plan,job))
    next(Path(receipt['attempt']).rglob('encoder-fixture.bin')).unlink()
    assert runner.main('ball/internal','gpu',['--seed','11','--n-jobs','2','--status'])==1
    assert not read(Path(plan['seed_root'])/'status.json')['entire_seed_complete']
    Path(plan['shared'],'split.json').write_text('{}')
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2','--status'])==1


def test_external_evaluation_cannot_be_skipped(tiny_launcher):
    plan,calls=tiny_launcher
    for job in plan['jobs']:
        if job['lane']=='cpu':
            job['external']=dict(expected_samples=122,expected_labelled=113)
    plan['identity']=identity(plan)
    assert runner.main('ball/internal','cpu',['--seed','11','--n-jobs','2'])==1
    assert not read(Path(plan['seed_root'])/'status.json')['cpu_complete']


@pytest.mark.parametrize('kind',['core','foundation'])
def test_worker_calls_public_api_through_frozen_loader(tmp_path,monkeypatch,kind):
    import api
    from _shared import worker
    from omiclass.config.loaders import load_config
    plan=build_plan('ball/internal',61,4)
    job=copy.deepcopy(next(j for j in plan['jobs'] if j['kind']==kind))
    attempt=tmp_path/kind;attempt.mkdir()
    old=str(Path(plan['seed_root'])/job['lane']/job['id']/'ATTEMPT')
    job=remap(job,{old:str(attempt)})
    shared=tmp_path/'shared';shared.mkdir(exist_ok=True)
    atomic(shared/'split.json',dict(train_index=['a','b','c','d'],test_index=['e','f']))
    request=dict(job=job,attempt=str(attempt),plan=dict(definition=plan['definition'],shared=str(shared),seed=61,jobs=[job]))
    atomic(attempt/'request.json',request)
    seen=[]
    def call(expression,**kwargs):
        seen.append((expression,kwargs))
        cfg=load_config(kwargs)
        assert cfg.runtime.random_state==61 and cfg.runtime.n_jobs==4
        assert set(kwargs).issubset({'output_dir','raw_count','run_de','run_batch','reuse_split','split_json'})
        return SimpleNamespace(out_dir=fake_output(request))
    monkeypatch.setattr(api,'run',call)
    monkeypatch.setattr(worker,'resources',lambda *a:None)
    monkeypatch.setattr(worker,'expected_candidates',lambda *a:fixture_candidates(job))
    worker.execute(request)
    result=read(attempt/'worker_result.json')
    assert len(seen)==1 and result['status']=='complete' and result['certified_artifacts']
    assert Path(result['api_source']).resolve()==HOME.parent/'api.py'


def test_shared_native_split_and_patient_guard(tmp_path):
    import pandas as pd
    from _shared.inputs import prepare_shared,source_identities
    base=build_plan('als/internal',61,2)
    plan=remap(base,{base['seed_root']:str(tmp_path/'shared_check')})
    task=plan['definition']
    ids=[f's{i}' for i in range(20)]
    matrix=tmp_path/'counts.csv'
    pd.DataFrame([[i+1 for i in range(20)],[i+2 for i in range(20)]],index=['g1','g2'],columns=ids).to_csv(matrix)
    metadata=tmp_path/'meta.csv'
    pd.DataFrame(dict(subtype=['a','b']*10,patient_id=ids,platform=['NovaSeq','HiSeq']*10,sex=['M','F']*10),index=ids).to_csv(metadata)
    task.update(expression=str(matrix),metadata=str(metadata),classes=['a','b'],raw_classes=['a','b'],
                split=dict(kind='native',holdout=None),bert_tpm=None)
    for job in plan['jobs']:
        job['kwargs']['project'].update(meta_path=str(metadata),classes_names=['a','b'],hold_out_path=None)
    sources=source_identities(plan)
    first=prepare_shared(plan,sources)
    assert len(first['split']['train_index'])==16 and len(first['split']['test_index'])==4
    assert first==prepare_shared(plan,sources)
    assert Path(plan['shared'],'expression.csv').is_symlink()
    altered=copy.deepcopy(sources);altered['changed']={'sha256':'x'}
    with pytest.raises(ValueError,match='Input identities changed'):prepare_shared(plan,altered)
    # Make every sample the same donor; a fresh seed namespace must reject it.
    frame=pd.read_csv(metadata,index_col=0);frame['patient_id']='same';frame.to_csv(metadata)
    plan=remap(plan,{plan['seed_root']:str(tmp_path/'overlapping_patients')})
    with pytest.raises(ValueError,match='Patient overlap'):prepare_shared(plan,source_identities(plan))


class FrozenFixture:
    """Test-only frozen prediction stub: deliberately has no fit method."""
    seen=[]

    @property
    def classes_(self):
        import numpy as np
        return np.array([0,1])

    @property
    def feature_names_in_(self):
        import numpy as np
        return np.array(['g1','g2'])

    def predict(self,X):
        import numpy as np
        type(self).seen.append(X.copy())
        return np.zeros(len(X),dtype=int)

    def predict_proba(self,X):
        import numpy as np
        return np.tile([[0.7,0.3]],(len(X),1))


def dkfz_fixture(tmp_path):
    import pandas as pd
    reference=['a','b','c','d','e','f'];external=['x1','x2','x3','x4'];ids=reference+external
    metadata=tmp_path/'metadata.csv'
    pd.DataFrame(dict(cohort=['reference']*6+['DKFZ']*4,
        ighv_mut=['mutated','unmutated']*3+['mutated','unmutated','mutated',None],
        age=[50]*10,sex=['M']*10),index=ids).to_csv(metadata)
    spec=dict(metadata=str(metadata),cohort_column='cohort',cohort_value='DKFZ',expected_samples=4,expected_labelled=3)
    task=dict(external=spec,label='ighv_mut',classes=['mutated','unmutated'],raw_classes=['mutated','unmutated'])
    return reference,external,task


def test_dkfz_unknown_labels_come_from_original_metadata_without_source_mutation(tmp_path):
    import pandas as pd
    from _shared.inputs import external_ids
    reference,ids,task=dkfz_fixture(tmp_path)
    path=Path(task['external']['metadata'])
    frame=pd.read_csv(path,index_col=0)
    frame.loc[ids[-1],'ighv_mut']='unmutated'  # historical merged-file error
    frame.to_csv(path)
    original=tmp_path/'original_patmeta.csv'
    pd.DataFrame({'IGHV':['M','U','M',None]},index=ids).to_csv(original)
    task['external'].update(label_metadata=str(original),label_column='IGHV',label_map={'M':'mutated','U':'unmutated'})
    before=path.read_bytes(),original.read_bytes()
    observed,selected=external_ids(task)
    assert selected==ids and pd.isna(observed.loc[ids[-1],'ighv_mut'])
    assert observed.loc[ids[:-1],'ighv_mut'].notna().all()
    assert before==(path.read_bytes(),original.read_bytes())


def test_core_dkfz_uses_native_loader_and_scores_only_known_labels(tmp_path):
    import joblib
    import numpy as np
    import pandas as pd
    from _shared.worker import core_external
    from omiclass.config.schema import Config
    reference,external,task=dkfz_fixture(tmp_path)
    matrix=tmp_path/'tpm.csv'
    values=pd.DataFrame([[1000+i for i in range(10)],[100+i for i in range(10)]],
                        index=['g1','g2'],columns=reference+external)
    values.loc['g2','x2']=np.nan;values.to_csv(matrix)
    task['external']['core_tpm']=str(matrix)
    shared=tmp_path/'shared';shared.mkdir();atomic(shared/'context.json',dict(sample_ids=reference))
    trained=tmp_path/'trained';(trained/'train_artifacts').mkdir(parents=True)
    joblib.dump(FrozenFixture(),trained/'train_artifacts/plain_random_forest.joblib')
    atomic(trained/'preprocessing/scoped.json',dict(correction_transductive=False,
        selected_model='plain_random_forest',model_path='train_artifacts/plain_random_forest.joblib'))
    cfg=Config(project=dict(meta_path=task['external']['metadata'],cluster_column='ighv_mut',classes_names=task['classes']),
               batch_correction=dict(algorithm='none'),runtime=dict(log_transform=True))
    FrozenFixture.seen=[]
    result=core_external(dict(definition=task,shared=str(shared)),cfg,trained,tmp_path/'evaluation')
    assert result['predicted']==4 and result['scored']==3 and result['fit'] is False
    seen=FrozenFixture.seen[0]
    assert seen.index.tolist()==external
    assert seen.loc['x2','g2']==0  # the existing native loader's documented cleaning
    assert seen.loc['x1','g1']==np.log1p(np.float32(1006))
    assert len(pd.read_csv(tmp_path/'evaluation/predictions.csv'))==4


def test_foundation_dkfz_uses_api_predict_and_native_metrics(tmp_path,monkeypatch):
    import api
    import pandas as pd
    import _shared.inputs as inputs
    from _shared.worker import foundation_external
    reference,external,task=dkfz_fixture(tmp_path)
    trained=tmp_path/'trained';trained.mkdir()
    atomic(trained/'foundation.json',dict(classes=task['classes'],models={'svm':'unused.joblib'},selected_model='svm'))
    expression=tmp_path/'combined.csv';expression.write_text('fixture only\n')
    monkeypatch.setattr(inputs,'prepare_external_foundation',lambda *a:(expression,Path(task['external']['metadata'])))
    calls=[]
    def predict(values,model_dir,output_dir,**kwargs):
        calls.append((values,model_dir,output_dir,kwargs))
        out=output_dir/'Omiclass-prediction';out.mkdir(parents=True)
        frame=pd.DataFrame(dict(sample_id=external,model=['svm']*4,y_pred=[0]*4,
            probability_0=[0.7]*4,probability_1=[0.3]*4))
        frame.to_csv(out/'predictions.csv',index=False)
        return SimpleNamespace(out_dir=out,artifacts={'predictions':out/'predictions.csv'})
    monkeypatch.setattr(api,'predict',predict)
    result=foundation_external(dict(definition=task),dict(model='bulkformer'),trained,tmp_path/'prediction')
    assert len(calls)==1 and result['predicted']==4 and result['scored']==3 and result['fit'] is False
    metrics=read(Path(result['out_dir'])/'external_metrics.json')
    assert metrics['selected_model']=='svm' and metrics['models'][0]['n_test']==3
