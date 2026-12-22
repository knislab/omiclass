"""Recovery is verified reuse, never rewritten producer receipts or retraining."""
import copy
import json
from pathlib import Path
import shutil
import sys

import pytest

from omiclass_runtime.config import load, ROOTS
from omiclass_runtime.io import atomic, identity, read, sha256
from omiclass_runtime.stage_adoption import prepare, preview, guard
from omiclass_runtime.recovery import source_inventory
from omiclass_runtime.stages import node_directory, run_node

REPO=Path(__file__).resolve().parents[1]


@pytest.fixture
def case(tmp_path,monkeypatch):
    monkeypatch.setenv('OMICLASS_NATIVE_CONFIG',str(tmp_path/'unmanaged'))
    for key in ('OMICLASS_STAGE_RECOVERY_MANIFEST','OMICLASS_STAGE_RECOVERY_SHA256',
                'OMICLASS_RECOVERY_MANIFEST','OMICLASS_RECOVERY_SHA256'):
        monkeypatch.delenv(key,raising=False)
    project=tmp_path/'original';source=project/'omiclass'
    code=source/'omiclass/train/execution.py';code.parent.mkdir(parents=True)
    code.write_text((REPO/'tests/fixtures/legacy59_execution_identity.py').read_text())
    shutil.copytree(REPO/'installation/locks',source/'installation/locks')
    roots={k:str(project/('run/'+k if k not in {'inputs','metadata','annotations','models'} else k)) for k in ROOTS}
    for path in roots.values():Path(path).mkdir(parents=True)
    config=load(overrides=dict(source_root=str(source),roots=roots,run_tag='original',
        commands={'python':sys.executable},pool={'pools':{'cpu':dict(kind='cpu',allocation=dict(time='00:10:00'))}}),environ={})
    expression=Path(roots['inputs'])/'matrix.csv';expression.write_text('gene,a,b\ng,1,2\n')
    node=dict(id='ordinary',key='old',task='standalone',seed=11,stage='core',backend='cpu',
        dependencies=[],availability='eligible',reasons=[],expression=str(expression),
        expression_sha256=sha256(expression),inputs={str(expression):sha256(expression)},options={'cv_folds':3})
    old=dict(version=1,config=config,nodes=[node],seeds=[11],tasks=['standalone'],scientific_method='ordinary-api')
    old['identity']=identity(old)
    original=project/'original.plan.json';atomic(original,old)
    model=Path(roots['results'])/'fitted.model';model.write_bytes(b'original fitted state')
    receipt=Path(roots['results'])/'receipt.json';atomic(receipt,dict(files={str(model):sha256(model)},out_dir=str(model.parent)))
    state=node_directory(config,node)/'state.json'
    atomic(state,dict(status='complete',node_identity=identity(node),source_identity=identity({}),
        result=dict(receipt=str(receipt),sha256=sha256(receipt))))
    target_config=copy.deepcopy(config);target_config.update(source_root=str(REPO),run_tag='new')
    for k in ROOTS:
        if k not in {'inputs','metadata','annotations','models'}:target_config['roots'][k]=str(tmp_path/'new'/k)
    target=copy.deepcopy(old);target['config']=target_config;target['identity']=identity({k:v for k,v in target.items() if k!='identity'})
    approved=set(source_inventory(source))|set(source_inventory(REPO))
    return dict(project=project,original=original,target=target,approved=approved,model=model,
                state=state,expression=expression,destination=tmp_path/'adoption')


def adopt(case,execute=True):
    return prepare(case['target'],case['original'],case['project'],case['destination'],
                   execute=execute,approved_changes=case['approved'])


def test_verified_adoption_preview_and_worker_never_retrain(case,monkeypatch):
    before={p:sha256(p) for p in case['project'].rglob('*') if p.is_file()}
    report=adopt(case,execute=False)
    assert report['valid'] and report['verified_historical_completions']==1
    assert not case['destination'].exists()
    report=adopt(case);graph=read(report['manifest'])
    assert preview(graph)['remaining_stages']==0
    from omiclass_runtime.status import summarize
    assert summarize(graph,verify=True)['counts']=={'complete':1}
    def forbidden(*a,**kw):pytest.fail('completed scientific stage must never execute')
    monkeypatch.setattr('omiclass_runtime.stages.execute',forbidden)
    result=run_node(graph,'ordinary')
    assert result['adoption']['original_state']==str(case['state'])
    assert not node_directory(graph['config'],graph['nodes'][0]).exists()
    from omiclass_runtime.pool_slurm import preview as pool_preview,submit
    from omiclass_runtime.slurm import batches
    assert pool_preview(graph)['pools']['cpu']['stages']==0
    assert batches(graph)==[]
    assert submit(graph,execute=True,runner=forbidden)['jobs']==[]
    assert before=={p:sha256(p) for p in case['project'].rglob('*') if p.is_file()}


@pytest.mark.parametrize('damage',['artifact','input','missing','science'])
def test_invalid_recovery_is_reported_and_never_published(case,damage):
    if damage=='artifact':case['model'].write_bytes(b'corruption')
    if damage=='input':case['expression'].write_text('gene,a,b\ng,99,2\n')
    if damage=='missing':case['model'].unlink()
    if damage=='science':
        case['target']['nodes'][0]['options']['cv_folds']=5
        case['target']['identity']=identity({k:v for k,v in case['target'].items() if k!='identity'})
    result=adopt(case)
    assert not result['valid'] and result['errors']
    assert not case['destination'].exists()


def test_corruption_after_adoption_prevents_submission(case):
    from omiclass_runtime.pool_slurm import submit
    from omiclass_runtime.slurm import submit as submit_array
    result=adopt(case);graph=read(result['manifest'])
    case['model'].write_bytes(b'changed after successful verification')
    def forbidden(*a,**kw):pytest.fail('scheduler must never be called')
    with pytest.raises(ValueError,match='changed'):
        submit(graph,execute=True,runner=forbidden)
    with pytest.raises(ValueError,match='changed'):
        submit_array(graph,'unused',case['destination']/'arrays',execute=True,runner=forbidden)


def test_manifest_and_scientific_node_tampering_are_rejected(case):
    result=adopt(case);graph=read(result['manifest'])
    graph['nodes'][0]['options']['cv_folds']=7
    with pytest.raises(ValueError,match='scientific graph'):guard(graph)
    graph=read(result['manifest']);Path(graph['config']['recovery']['manifest']).write_text('{}')
    with pytest.raises(ValueError,match='manifest checksum'):guard(graph)


def test_interrupted_priority_and_failed_history_have_fresh_budget(case):
    old=read(case['original']);node=old['nodes'][0]
    interrupted=copy.deepcopy(node);interrupted.update(id='interrupted',key='partial',task='second')
    failed=copy.deepcopy(node);failed.update(id='failed',key='failed',task='third')
    old['nodes'] += [interrupted,failed]
    old['identity']=identity({k:v for k,v in old.items() if k!='identity'});atomic(case['original'],old)
    for n,status in [(interrupted,'running'),(failed,'failed')]:
        atomic(node_directory(old['config'],n)/'state.json',dict(status=status,node_identity=identity(n),
            source_identity=identity({}),attempt_number=3))
    case['target']['nodes'] += [interrupted,failed]
    case['target']['identity']=identity({k:v for k,v in case['target'].items() if k!='identity'})
    result=adopt(case);graph=read(result['manifest'])
    assert result['interrupted_priority']==1 and result['fresh_retry_stages']==1
    from omiclass_runtime.stage_adoption import history
    assert history(graph,failed)['failures']==0
    assert history(graph,failed)['history']['attempts']==3
    assert history(graph,interrupted)['status']=='interrupted'


def test_unsupported_stage_is_explicit_and_fail_closed(case):
    old=read(case['original']);old['nodes'][0]['stage']='unsupported'
    state=node_directory(old['config'],old['nodes'][0])/'state.json'
    doc=read(state);doc['node_identity']=identity(old['nodes'][0]);atomic(state,doc)
    old['identity']=identity({k:v for k,v in old.items() if k!='identity'});atomic(case['original'],old)
    case['target']['nodes'][0]['stage']='unsupported'
    case['target']['identity']=identity({k:v for k,v in case['target'].items() if k!='identity'})
    result=adopt(case)
    assert not result['valid'] and 'Unsupported' in result['errors'][0]['reason']


def test_relocated_input_is_checked_even_when_original_binding_matches(case):
    target_input=case['destination'].parent/'target-input'
    target_input.mkdir();(target_input/'matrix.csv').write_text('different target data')
    case['target']['config']['roots']['inputs']=str(target_input)
    case['target']['nodes'][0]['expression']=str(target_input/'matrix.csv')
    # The ordinary API input contract is intentionally conservative: changes
    # must never be accepted merely because an old bound file is still intact.
    case['target']['identity']=identity({k:v for k,v in case['target'].items() if k!='identity'})
    result=adopt(case)
    assert not result['valid'] and not case['destination'].exists()


def test_verifier_checks_actual_relocated_asset_not_just_binding(tmp_path):
    from omiclass_runtime.stage_adoption import Verifier
    old=tmp_path/'old';target=tmp_path/'target';old.mkdir();target.mkdir()
    (old/'weights').write_bytes(b'original')
    (target/'weights').write_bytes(b'changed')
    verify=Verifier({}, {str(old/'weights'):dict(path=str(old/'weights'),sha256=sha256(old/'weights'))})
    verify.input_targets={str(old):str(target)}
    with pytest.raises(ValueError,match='checksum'):
        verify.pin(old/'weights',sha256(old/'weights'))
    (target/'a').symlink_to(target/'b');(target/'b').symlink_to(target/'a')
    with pytest.raises(ValueError,match='symlink cycle'):verify.pin(target/'a')


def test_missing_record_in_verified_preservation_inventory_is_not_pending(case):
    directory=case['project'].parent/'preservation'/'snapshot';directory.mkdir(parents=True)
    relative=case['state'].relative_to(case['project'])
    atomic(directory/'source_sha256_inventory.json',dict(rows=[
        dict(type='file',relative=str(relative),sha256=sha256(case['state']))]))
    atomic(directory/'destination_verification.json',dict(ok=True))
    case['state'].unlink()
    result=adopt(case)
    assert not result['valid'] and not case['destination'].exists()


def test_dependency_runtime_mismatch_is_explicit(tmp_path):
    from omiclass_runtime.stage_adoption import Verifier,_producer
    with pytest.raises(ValueError,match='package differs'):
        _producer(Verifier({}),dict(packages={'numpy':'0.0.incompatible'}),{})
    with pytest.raises(FileNotFoundError):
        _producer(Verifier({}),dict(r_packages={'/old/R/limma/DESCRIPTION':'bad'}),dict(r_library=str(tmp_path)))


def test_pinned_index_cannot_be_changed_after_session_is_loaded(case):
    result=adopt(case);graph=read(result['manifest'])
    guard(graph)
    manifest=read(graph['config']['recovery']['manifest'])
    Path(manifest['index']['path']).write_text('{}')
    with pytest.raises(ValueError,match='index checksum'):guard(graph)


def test_preparation_aliases_are_new_and_do_not_copy_or_rewrite_inputs(case):
    from omiclass_runtime.config import activate
    from omiclass_runtime.stage_adoption import prepared,session
    result=adopt(case);graph=read(result['manifest'])
    with activate(graph['config']):
        doc=session(graph);entry=doc['_data']['adopted']['ordinary']
        # Minimal prepared-input adapter fixture, independent of scientific fits.
        node=doc['_data']['target_nodes']['ordinary']
        node['seed_root']=str(case['destination']/'seed')
        entry['context']=dict(prepared_hashes={str(case['expression']):sha256(case['expression'])},split={'train_index':['a'],'test_index':['b']})
        entry['result']['context']=str(case['state'])
        plan=dict(seed=11,seed_root=node['seed_root'],shared=str(Path(graph['config']['roots']['intermediates'])/'shared'))
        before=sha256(case['expression'])
        context=prepared(plan,materialize=True)
        alias=Path(plan['shared'])/'matrix.csv'
        assert alias.is_symlink() and alias.resolve()==case['expression']
        assert context['split']['train_index']==['a'] and sha256(case['expression'])==before
        alias.unlink();alias.symlink_to(case['model'])
        with pytest.raises(ValueError,match='alias changed'):prepared(plan,materialize=True)


def test_mixed_comparison_reads_historical_and_new_receipts_without_fits(tmp_path,case):
    from full_runs.model_runner import comparisons
    receipts={};jobs=[]
    for name,score in [('historical',0.75),('new',0.8)]:
        attempt=tmp_path/name;output=attempt/'output';output.mkdir(parents=True)
        atomic(attempt/'receipt.json',dict(attempt=str(attempt)))
        atomic(attempt/'worker_result.json',dict(out_dir=str(output)))
        (output/'leaderboard.csv').write_text('model,selection_score_mean,selection_scoring\n'+name+','+str(score)+',f1_macro\n')
        jobs.append(dict(id=name,lane='cpu',comparison_group='group'))
        receipts[name]=str(attempt/'receipt.json')
    from omiclass_runtime.config import activate
    with activate(case['target']['config']):
        report=comparisons(dict(jobs=jobs,seed_root=case['target']['config']['roots']['results']),
                           'cpu',set(receipts),receipt_paths=receipts)
    assert report['group']['selected_model']=='new'
    assert report['group']['holdout_used'] is False
    assert {row['model'] for row in report['group']['candidates']}=={'historical','new'}


def test_normalization_adoption_consumes_order_even_if_first_extraction_is_reused(monkeypatch,tmp_path):
    from omiclass_runtime import stage_adoption as adoption
    products=[dict(manifest=str(tmp_path/'internal.json')),dict(manifest=str(tmp_path/'external.json'))]
    doc={'_data':dict(adopted={'normalization':dict(products=products)},
                       target_nodes={'normalization':dict(stage='normalize')})}
    monkeypatch.setattr(adoption,'session',lambda *a:doc)
    monkeypatch.setattr(adoption,'resolver',lambda:adoption.Verifier({}))
    with adoption.executing(dict(dependencies=['normalization'])):
        # adapter() consumes the slot at entry, including a frozen-product hit.
        assert adoption.normalization()==tmp_path/'internal.json'
        assert adoption.normalization()==tmp_path/'external.json'
        with pytest.raises(ValueError,match='count differs'):adoption.normalization()


def test_publication_uses_the_worker_r_context(case,monkeypatch):
    import os
    from omiclass_runtime import recovery
    original=recovery.prepare
    expected=case['destination'].parent/'configured-r-library'
    case['target']['config']['r_library']=str(expected)
    case['target']['identity']=identity({k:v for k,v in case['target'].items() if k!='identity'})
    called=[]
    def checked(*args,**kwargs):
        called.append(os.environ.get('R_LIBS_USER'))
        return original(*args,**kwargs)
    monkeypatch.setattr(recovery,'prepare',checked)
    assert adopt(case)['valid']
    assert called==[str(expected)]


def test_redirecting_configured_input_symlink_prevents_submission(case):
    target=case['destination'].parent/'target-input';target.mkdir()
    alias=target/'matrix.csv';alias.symlink_to(case['expression'])
    graph=case['target'];graph['config']['roots']['inputs']=str(target)
    graph['nodes'][0]['expression']=str(alias)
    graph['identity']=identity({k:v for k,v in graph.items() if k!='identity'})
    result=adopt(case);assert result['valid']
    recovered=read(result['manifest'])
    guard(recovered)
    alias.unlink();alias.symlink_to(case['model'])
    from omiclass_runtime.pool_slurm import submit
    with pytest.raises(ValueError,match='alias changed'):
        submit(recovered,execute=True,runner=lambda *a,**kw:pytest.fail('scheduler must never be called'))
