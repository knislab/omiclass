"""The login-node launcher is inspected without SSH, Slurm or tmux execution."""
import ast
from pathlib import Path
import subprocess

import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'docs/migration/deploy-scheduler-v8.sh'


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
    code=driver();code.update(PY=Path('/fixture/python'),REPO=tmp_path,SOURCE='fixture-source',environment=lambda:{})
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


def test_stop_disables_only_the_matching_previous_wrapper_before_signalling(tmp_path,monkeypatch):
    from omiclass_runtime.io import atomic
    previous=tmp_path/'previous';previous.mkdir();old=tmp_path/'old.plan.json';calls=[]
    atomic(previous/'journal.json',dict(manifest=str(old)))
    code=driver();code.update(P=Path,OLD=old,PREVIOUS=previous,watchers=lambda:[],free_lock=lambda p:True,
        starttime=lambda pid:'same')
    def signal(pid,number):
        assert (previous/'STOP').exists();calls.append(pid)
    monkeypatch.setattr(code['os'],'kill',signal)
    code['stop_previous']([(123,'same',old),(456,'stale',old)])
    assert calls==[123]
    (previous/'STOP').unlink();atomic(previous/'journal.json',dict(manifest=str(tmp_path/'unrelated.plan.json')))
    with pytest.raises(RuntimeError,match='another manifest'):code['stop_previous']([(123,'same',old)])
    assert not (previous/'STOP').exists() and calls==[123]


def test_cleanup_retries_only_estale_with_the_same_saved_plan(monkeypatch):
    code=driver();code.update(environment=lambda:{},say=lambda text:None)
    monkeypatch.setattr(code['time'],'sleep',lambda seconds:None)
    arguments=['storage','--cleanup-plan','immutable.json','--execute'];calls=[]
    def run(args,**kwargs):
        calls.append(list(args))
        if len(calls)==1:raise RuntimeError('OSError: [Errno 116] Stale file handle')
        return '{"dry_run": false}'
    code['run']=run
    assert code['execute_cleanup'](arguments)=={'dry_run':False}
    assert calls==[arguments,arguments]
    def invalid(args,**kwargs):
        calls.append(list(args));raise RuntimeError('Cleanup payload checksum changed')
    code['run']=invalid
    with pytest.raises(RuntimeError,match='checksum changed'):code['execute_cleanup'](arguments)
    assert len(calls)==3
