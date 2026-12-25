"""Benchmark scope changes never change a retained scientific configuration."""
import ast
from pathlib import Path
import subprocess

import pytest

from test_portable_runtime import config
from omiclass_runtime.config import activate,SEEDS
from omiclass_runtime.graph import build
from omiclass_runtime.catalogue import bootstrap,training_plan

REPO=Path(__file__).resolve().parents[1]
RAW='expression__none__omiclass'


def test_complete_benchmark_removals_dependencies_and_scopes(config,monkeypatch):
    graph=build(config)
    bootstrap(config)
    import _shared.catalogue as catalogue
    with monkeypatch.context() as before:
        before.setattr(catalogue,'benchmark_classifiers',lambda *a:catalogue.NATIVE_CLASSIFIERS)
        before.setattr(catalogue,'benchmark_scope',lambda *a:'primary')
        baseline=build(config)
    old={n['id']:n for n in baseline['nodes']};current={n['id']:n for n in graph['nodes']}
    removed=[n for key,n in old.items() if key not in current and n['stage']=='classify']
    assert len(removed)==325 and sum(n['availability']=='blocked' for n in removed)==35
    assert all((n['key'] in {RAW,'expression__limma__omiclass'} or 'fsva_exact' in n['key'].split('__')) for n in removed)
    assert not any(n['key']==RAW and n['task']=='cll/internal' for n in removed)
    assert len([n for key,n in old.items() if key not in current and n['stage']=='predict'])==105
    assert len(graph['benchmark_policy']['supplementary_stage_ids'])==5
    assert sum(n['stage']=='classify' for n in graph['nodes'])==16275
    assert sum(n['stage']=='predict' for n in graph['nodes'])==4875
    # Every retained training, normalization, extraction and prediction node is
    # byte-for-byte identical; only benchmark comparison membership changes.
    assert all(n==old[key] for key,n in current.items() if n['stage']!='compare')
    ids=set(current)
    assert all(set(n['dependencies'])<=ids for n in graph['nodes'])
    for n in graph['nodes']:
        if n['stage']=='compare' and n['key']=='expression__none__benchmark':
            assert n['configuration_ids']==['expression__none__mlp','expression__none__svm','expression__none__lr']
            assert all(current[d]['key']!=RAW for d in n['dependencies'])
    assert {n['seed'] for n in graph['nodes'] if n['stage']=='classify' and n['key']==RAW}==set(SEEDS)
    assert all(n['task']=='cll/internal' for n in graph['nodes'] if n['stage']=='classify' and n['key']==RAW)


def test_cll_training_plans_match_frozen_revision_for_every_seed(config,monkeypatch):
    bootstrap(config)
    import _shared.catalogue as catalogue
    import model_runner
    frozen_source=subprocess.run(['git','-C',str(REPO),'show','ff5c8bd:full_runs/_shared/catalogue.py'],
                                 capture_output=True,text=True)
    if frozen_source.returncode:pytest.skip('Frozen Git fixture is not present in this clone')
    text=frozen_source.stdout
    tree=ast.parse(text);function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_plan')
    namespace=dict(catalogue.__dict__)
    exec(compile(ast.Module(body=[function],type_ignores=[]),'frozen_catalogue.py','exec'),namespace)
    with activate(config):
        for seed in SEEDS:
            current=training_plan('cll/internal',seed,config)
            with monkeypatch.context() as frozen:
                frozen.setattr(model_runner,'grouped_plan',namespace['build_plan'])
                historical=training_plan('cll/internal',seed,config)
            assert current==historical
    assert len(build(config,tasks=['cll/internal'])['nodes'])==705


@pytest.mark.parametrize('condition',['none','limma'])
def test_primary_comparisons_ignore_excluded_candidate_and_preserve_legacy_output(config,tmp_path,monkeypatch,condition):
    bootstrap(config)
    from model_runner import comparisons
    from omiclass_runtime.io import atomic,sha256
    jobs=[];receipts={};group='expression__'+condition;excluded=group+'__omiclass'
    for family,score in [('omiclass',.99),('lr',.8),('svm',.7),('mlp',.6)]:
        name=group+'__'+family;out=tmp_path/name;out.mkdir()
        atomic(out/'worker_result.json',dict(out_dir=str(out)))
        atomic(out/'receipt.json',dict(attempt=str(out)))
        (out/'leaderboard.csv').write_text('model,selection_score_mean,selection_scoring\n'+family+','+str(score)+',f1_macro\n')
        jobs.append(dict(id=name,lane='cpu',comparison_group=group))
        receipts[name]=str(out/'receipt.json')
    plan=dict(task='cll/internal',jobs=jobs,seed_root=str(Path(config['roots']['results'])/'seed'))
    with activate(config):
        legacy=comparisons(plan,'cpu',set(receipts),receipt_paths=receipts,primary_only=False)[group]
        legacy_file=Path(plan['seed_root'])/'comparisons/cpu'/group/'selection.json';before=sha256(legacy_file)
        primary=comparisons(plan,'cpu',set(receipts)-{excluded},receipt_paths=receipts,primary_only=True)[group+'__benchmark']
        assert legacy['selected_model']=='omiclass' and primary['selected_model']=='lr'
        assert {r['model'] for r in primary['candidates']}=={'lr','svm','mlp'}
        assert primary['status']=='complete' and primary['holdout_used'] is False
        assert sha256(legacy_file)==before
        # Historical execution nodes explicitly retain the four-family contract;
        # new nodes request the separately named primary comparison.
        from omiclass_runtime import stages,stage_adoption
        monkeypatch.setattr(stages,'training_plan',lambda *a:plan)
        monkeypatch.setattr(stage_adoption,'classification',lambda p,j:dict(receipt=receipts[j['id']]))
        monkeypatch.setattr(stage_adoption,'resolver',lambda:stage_adoption.Verifier({}))
        node=dict(stage='compare',task='cll/internal',seed=11,lane='cpu',key=group,configuration_ids=list(receipts))
        assert stages.execute(config,node,tmp_path,1)['selected_model']=='omiclass'
        main=dict(node,key=group+'__benchmark',benchmark_primary=True,
                  configuration_ids=[key for key in receipts if key!=excluded])
        assert stages.execute(config,main,tmp_path,1)['selected_model']=='lr'
        assert sha256(legacy_file)==before


def test_status_reports_primary_and_supplementary_separately(config):
    from omiclass_runtime.status import summarize
    graph=build(config,tasks=['cll/internal'],seeds=[11],lanes=['cpu'])
    status=summarize(graph)
    supplementary=[r for r in status['nodes'] if r['benchmark_scope']=='supplementary']
    assert len(supplementary)==1 and supplementary[0]['id'].endswith(RAW)
    assert sum(sum(v.values()) for v in status['by_benchmark_scope'].values())==status['planned']


def test_dry_run_reports_cll_supplementary_count(config,capsys,monkeypatch):
    import json
    bootstrap(config)
    from _shared.runner import dry_run
    monkeypatch.setattr('_shared.compatibility.availability',lambda *a:({},{}))
    with activate(config):dry_run(training_plan('cll/internal',11,config),'cpu')
    report=json.loads(capsys.readouterr().out)
    assert report['supplementary_classification_configurations']==1
    assert report['primary_classification_configurations']==report['classification_configurations']-1


def test_primary_status_can_complete_while_supplementary_is_unfinished(config,monkeypatch):
    from omiclass_runtime.io import atomic,sha256
    bootstrap(config)
    from _shared import runner
    shared=Path(config['roots']['results'])/'shared';shared.mkdir(parents=True)
    matrix=shared/'expression.csv';matrix.write_text('gene,a\ng,1\n')
    atomic(shared/'context.json',dict(prepared_hashes={str(matrix):sha256(matrix)}))
    ids=[RAW,'expression__none__lr','expression__none__svm','expression__none__mlp']
    plan=dict(task='cll/internal',seed=11,seed_root=config['roots']['results'],shared=str(shared),
              jobs=[dict(id=key,lane='cpu') for key in ids],expected=dict(cpu=ids,gpu=[]),exclusions=[])
    for job in plan['jobs'][1:]:atomic(runner.state_path(plan,job),dict(status='complete'))
    monkeypatch.setattr(runner,'verify_receipt',lambda record,*a,**kw:(record.get('status')=='complete','fixture'))
    with activate(config):report=runner.status(plan,dict.fromkeys(ids,'fingerprint'),verify=True)
    assert report['cpu_primary_complete'] is True and report['cpu_complete'] is False
    assert report['missing_configurations']==[RAW]
