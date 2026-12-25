"""The login-node launcher is inspected without SSH, Slurm or tmux execution."""
import ast
from pathlib import Path
import subprocess

import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'docs/migration/deploy-scheduler-v7.sh'


def driver():
    text=SCRIPT.read_text();marker="<<'OMICLASS_DEPLOY_PY'\n"
    source=text.split(marker,1)[1].split('\nOMICLASS_DEPLOY_PY\n',1)[0]
    tree=ast.parse(source)
    # Only load declarations. Never evaluate a real BIU path or dispatch code.
    body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
    body += [n for n in tree.body if isinstance(n,ast.Assign) and
             any(isinstance(t,ast.Name) and t.id=='PROBE' for t in n.targets)]
    namespace={};exec(compile(ast.Module(body=body,type_ignores=[]),str(SCRIPT),'exec'),namespace)
    compile(namespace['PROBE'],'installed-probe','exec')
    return namespace


def test_deployment_syntax_and_exact_job_isolation():
    subprocess.run(['bash','-n',str(SCRIPT)],check=True)
    code=driver();code.update(USER='fixture',NAMES={'omiclass-experiment-cpu':'cpu'},
        POOLS={'cpu':dict(allocations=1)})
    code['run']=lambda *a,**kw:'101|omiclass-experiment-cpu|RUNNING\n202|unrelated|RUNNING\n'
    assert [r['job'] for r in code['queue']()]==['101']
    code['run']=lambda *a,**kw:'101|omiclass-experiment-cpu|RUNNING\n102|omiclass-experiment-cpu|PENDING\n'
    with pytest.raises(RuntimeError,match='Duplicate'):code['queue']()
    code['run']=lambda *a,**kw:'101|omiclass-other-experiment-cpu|RUNNING\n'
    with pytest.raises(RuntimeError,match='Unrelated Omiclass'):code['queue']()
    code['run']=lambda *a,**kw:'unreadable'
    with pytest.raises(RuntimeError,match='Unreadable squeue'):code['queue']()


def test_drain_snapshot_retains_every_completed_state_including_excluded(tmp_path):
    code=driver();code['P']=Path
    g=dict(config=dict(roots=dict(results=str(tmp_path)),run_tag='same'),nodes=[
        dict(id='retained'),dict(id='expression__limma__omiclass'),dict(id='pending')])
    from omiclass_runtime.io import atomic,identity,sha256
    expected={}
    for node in g['nodes'][:2]:
        p=tmp_path/'.execution/same'/identity(node['id'])/'state.json'
        atomic(p,dict(status='complete',original_producer='preserved'))
        expected[node['id']]=sha256(p)
    assert code['completed'](g)['completed']==expected


def test_tmux_environment_preserves_absent_locale_and_python_variables(tmp_path,monkeypatch):
    code=driver();code.update(D=tmp_path,P=Path)
    from omiclass_runtime.io import atomic
    atomic(tmp_path/'runtime-environment.json',{'LANG':'producer-locale','R_HOME':'producer-R'})
    monkeypatch.setenv('TZ','stale-tmux-timezone');monkeypatch.setenv('PYTHONPATH','unintended')
    actual=code['environment']()
    assert actual['LANG']=='producer-locale' and actual['R_HOME']=='producer-R'
    assert 'TZ' not in actual and 'PYTHONPATH' not in actual


def test_recheck_distinguishes_live_allocations_from_a_new_budget_request(tmp_path):
    code=driver();code.update(PY=Path('/fixture/python'),REPO=tmp_path,environment=lambda:{})
    calls=[]
    code['run']=lambda args,**kwargs:calls.append(args) or '{}'
    code['queue']=lambda:[]
    code['probe'](tmp_path/'plan','after',tmp_path)
    assert calls[-1][-1]=='0'
    code['queue']=lambda:[dict(job='101',state='RUNNING')]
    code['probe'](tmp_path/'plan','after',tmp_path)
    assert calls[-1][-1]=='1'
    code['probe'](tmp_path/'plan','before',tmp_path)
    assert calls[-1][-1]=='0'
