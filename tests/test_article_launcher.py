"""Catalogue selection and launcher safety; controller execution is simulated."""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT/'tools/launch_article_benchmark.sh'
spec = importlib.util.spec_from_file_location('article_workflow_test_helper', ROOT/'tools/article_workflows.py')
workflows = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflows)
TASKS = tuple(workflows.catalogue()['tasks'])


@pytest.mark.parametrize('task', TASKS)
@pytest.mark.parametrize('lane', ['cpu', 'gpu'])
def test_every_catalogue_workflow_is_selectable(task, lane, monkeypatch):
    definition = workflows.workflow_definition(task)
    prediction = definition['protocol'] == 'prediction_only'
    def plan(name, tag, seed=11):
        assert name == task and tag == 'custom_repeat'
        assert seed in workflows.SEEDS
        return dict(mode='prediction_only' if prediction else 'training',
                    jobs=[dict(id='one', lane=lane, status='planned_prediction')])
    monkeypatch.setattr(workflows, 'planned_workflow', plan)
    monkeypatch.setattr(workflows, 'blocked_training_jobs', lambda plan: {})
    info = workflows.inspect_workflow(task, lane, 'custom_repeat')
    assert info['workflow'] == task and info['lane'] == lane
    assert info['eligible'] == info['total'] == (5 if prediction else 1)
    assert info['phase'] == ('prediction' if prediction else 'training')


def test_list_contains_every_name_both_lanes_and_blockers(capsys):
    assert workflows.main(['--list-tasks']) == 0
    out = capsys.readouterr().out
    assert 'CPU' in out and 'GPU' in out
    assert all(any(line.startswith(task+' ') for line in out.splitlines()) for task in TASKS)
    assert 'blocked' in out and 'pending_dependency' in out and 'snapshot' in out


@pytest.mark.parametrize('name,reason', [('not-a-workflow', 'Unknown workflow'),
                                         ('brca/tcga', 'Retired workflow'),
                                         ('../../api.py', 'Unknown workflow')])
def test_invalid_workflows_have_reasons_without_planning(name, reason, monkeypatch, capsys):
    monkeypatch.setattr(workflows, 'planned_workflow', lambda *a: pytest.fail('Invalid task was planned'))
    assert workflows.main(['--task', name, '--lane', 'cpu']) == 2
    captured = capsys.readouterr()
    assert reason in captured.err and not captured.out


def test_missing_lane_explains_why_before_planning(tmp_path, monkeypatch, capsys):
    directory = tmp_path/'full_runs/example/workflow'
    directory.mkdir(parents=True)
    (directory/'run_cpu.py').write_text('')
    (tmp_path/'full_runs/registry.json').write_text(json.dumps(dict(tasks={
        'example/workflow': dict(protocol='holdout')})))
    monkeypatch.setattr(workflows, 'ROOT', tmp_path)
    monkeypatch.setattr(workflows, 'planned_workflow', lambda *a: pytest.fail('Unsupported lane was planned'))
    assert workflows.main(['--task', 'example/workflow', '--lane', 'gpu']) == 2
    assert 'no GPU entrypoint' in capsys.readouterr().err


def test_empty_lane_has_a_reason_even_when_entrypoint_exists(monkeypatch, capsys):
    monkeypatch.setattr(workflows, 'planned_workflow', lambda *a: dict(jobs=[dict(id='one', lane='cpu')]))
    assert workflows.main(['--task', 'als/internal', '--lane', 'gpu']) == 2
    assert 'no configured GPU jobs' in capsys.readouterr().err


def test_partial_training_and_unavailable_prediction_reasons(monkeypatch, capsys):
    monkeypatch.setattr(workflows, 'planned_workflow', lambda *a: dict(jobs=[
        dict(id='one', lane='cpu'), dict(id='two', lane='cpu')]))
    monkeypatch.setattr(workflows, 'blocked_training_jobs', lambda plan: {'two': 'Measured counts missing'})
    assert workflows.main(['--task', 'als/internal', '--lane', 'cpu']) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == 'training' and '1/2' in captured.err
    assert 'Measured counts missing' in captured.err
    monkeypatch.setattr(workflows, 'planned_workflow', lambda *a: dict(mode='prediction_only', jobs=[
        dict(id='one', lane='cpu', status='pending_dependency', reasons=['Source model missing']),
        dict(id='two', lane='cpu', status='incompatible', reasons=['Required genes missing'])]))
    assert workflows.main(['--task', 'brca/scanb', '--lane', 'cpu']) == 3
    captured = capsys.readouterr()
    assert captured.out.strip() == 'prediction'
    assert 'Source model missing' in captured.err and 'Required genes missing' in captured.err


def test_prediction_selection_checks_later_seeds_before_refusing(monkeypatch):
    checked = []
    def plan(name, tag, seed=11):
        checked.append(seed)
        return dict(mode='prediction_only', jobs=[dict(id='one', lane='cpu',
            status='planned_prediction' if seed==61 else 'pending_dependency', reasons=['Source model missing'])])
    monkeypatch.setattr(workflows, 'planned_workflow', plan)
    info = workflows.inspect_workflow('brca/scanb', 'cpu', 'custom_repeat')
    assert checked == list(workflows.SEEDS)
    assert info['eligible'] == 1 and info['total'] == 5


@pytest.fixture
def fake_runtime(tmp_path):
    calls = tmp_path/'calls.jsonl'
    python = tmp_path/'fake_python'
    python.write_text('#!'+sys.executable+'\n'+'''import json,os,sys
with open(os.environ['OMICLASS_LAUNCHER_TEST_CALLS'],'a') as stream:
    stream.write(json.dumps(sys.argv[1:])+'\\n')
if sys.argv[2].endswith('article_workflows.py'):
    if '--list-tasks' in sys.argv:
        print('WORKFLOW CPU GPU'); raise SystemExit(0)
    task=sys.argv[sys.argv.index('--task')+1]
    if task=='unknown':
        print('Unknown workflow',file=sys.stderr); raise SystemExit(2)
    if '--execution-preflight' in sys.argv and os.environ.get('OMICLASS_LAUNCHER_TEST_PREFLIGHT_FAILURE'):
        print(os.environ['OMICLASS_LAUNCHER_TEST_PREFLIGHT_FAILURE'],file=sys.stderr)
        raise SystemExit(2)
    if '--execution-preflight' in sys.argv and 'OMICLASS_LAUNCHER_EXPECT_MASK' in os.environ:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==os.environ['OMICLASS_LAUNCHER_EXPECT_MASK']
    print('prediction' if task in {'brca/scanb','ibd/gse235236','ra/peac'} else 'training')
    if task=='ra/internal':
        print('No eligible configurations: missing prepared expression',file=sys.stderr)
        raise SystemExit(3)
''')
    python.chmod(0o755)
    hostname = tmp_path/'hostname'
    hostname.write_text('#!/bin/sh\nprintf "%s\\n" "${OMICLASS_LAUNCHER_TEST_HOST}"\n')
    hostname.chmod(0o755)
    env = dict(os.environ, OMICLASS_PYTHON=str(python), OMICLASS_LAUNCHER_TEST_CALLS=str(calls),
               OMICLASS_LAUNCHER_TEST_HOST='knislab03', PATH=str(tmp_path)+os.pathsep+os.environ['PATH'])
    return python, calls, env


def commands(out, python):
    return [shlex.split(line) for line in out.splitlines() if line.startswith(str(python)+' ')]


@pytest.mark.parametrize('host,task,lane,phase', [
    ('workstation-42', 'als/internal', 'cpu', 'training'),
    ('compute77', 'aml/tcga', 'cpu', 'training'),
    ('knislab03', 'aml/internal', 'gpu', 'training'),
    ('knislab01', 'aml/internal', 'cpu', 'training'),
    ('another-node', 'brca/scanb', 'cpu', 'prediction')])
def test_preview_selects_lane_on_any_local_host(fake_runtime, host, task, lane, phase):
    python, calls, env = fake_runtime
    env['OMICLASS_LAUNCHER_TEST_HOST']=host
    result = subprocess.run(['bash', str(LAUNCHER), '--task', task, '--lane', lane, '--run-tag', 'repeat_2'],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    command, = commands(result.stdout, python)
    assert command[2] == str(ROOT/'full_runs'/task/('run_'+lane+'.py'))
    assert command[command.index('--seed')+1:command.index('--task-jobs')] == ['11','61','73','80','89']
    assert command[command.index('--run-tag')+1] == 'repeat_2' and '--runnable-only' in command
    assert 'phase='+phase in result.stdout
    assert 'Host='+host in result.stdout
    assert command[command.index('--scratch-root')+1]=='/tmp/omiclass-article-'+host+'-'+lane
    invoked = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(invoked) == 1 and invoked[0][1].endswith('article_workflows.py')
    assert '--execution-preflight' not in invoked[0]


@pytest.mark.parametrize('host,count', [('knislab03',10), ('knislab04',8), ('knislab01',17)])
def test_full_batch_preview_never_invokes_python(fake_runtime, host, count):
    python, calls, env = fake_runtime
    result = subprocess.run(['bash', str(LAUNCHER), host], env=env, capture_output=True, text=True)
    assert result.returncode == 0
    assert len(commands(result.stdout, python)) == count
    assert not calls.exists()
    assert all(cmd[cmd.index('--run-tag')+1]=='article_20261213_v1' for cmd in commands(result.stdout,python))


@pytest.mark.parametrize('host', ['knislab03', 'knislab04', 'knislab01'])
def test_existing_prediction_batch_behavior_is_retained(fake_runtime, host):
    python, calls, env = fake_runtime
    result = subprocess.run(['bash', str(LAUNCHER), host, '--prediction'], env=env, capture_output=True, text=True)
    assert not calls.exists()
    if host=='knislab03':
        assert result.returncode==2 and 'Prediction commands are assigned' in result.stderr
    else:
        assert result.returncode==0
        assert [str(Path(cmd[2]).parent.relative_to(ROOT/'full_runs')) for cmd in commands(result.stdout,python)] == ['brca/scanb','ibd/gse235236']


def test_unavailable_task_can_be_previewed_but_never_executed(fake_runtime):
    python, calls, env = fake_runtime
    preview = subprocess.run(['bash',str(LAUNCHER),'--task','ra/internal','--lane','cpu'],
                             env=env,capture_output=True,text=True)
    assert preview.returncode == 0 and len(commands(preview.stdout,python)) == 1
    assert 'missing prepared expression' in preview.stderr
    execution = subprocess.run(['bash',str(LAUNCHER),'--task','ra/internal','--lane','cpu','--execute'],
                               env=env,capture_output=True,text=True)
    assert execution.returncode == 3
    assert all(json.loads(line)[1].endswith('article_workflows.py') for line in calls.read_text().splitlines())


def test_execute_dispatches_only_the_selected_workflow_with_fake_controller(fake_runtime):
    python, calls, env = fake_runtime
    env['OMICLASS_LAUNCHER_TEST_HOST']='arbitrary-server'
    result = subprocess.run(['bash',str(LAUNCHER),'--task','als/internal','--lane','cpu','--execute'],
                            env=env,capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    invoked = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(invoked) == 2
    assert invoked[0][1].endswith('article_workflows.py')
    assert '--execution-preflight' in invoked[0]
    assert invoked[0][invoked[0].index('--scratch-root')+1]=='/tmp/omiclass-article-arbitrary-server-cpu'
    assert invoked[1][1] == str(ROOT/'full_runs/als/internal/run_cpu.py')
    assert invoked[1][invoked[1].index('--seed')+1:invoked[1].index('--task-jobs')] == ['11','61','73','80','89']


@pytest.mark.parametrize('args', [[], ['--task'], ['--task',''], ['--task','--execute'],
    ['--task','als/internal'], ['--task','als/internal','--lane'],
    ['--task','als/internal','--lane','tpu'], ['--lane','cpu'],
    ['--task','als/internal','--lane','cpu','--lane','gpu'],
    ['--task','als/internal','--task','aml/internal'], ['--list-tasks','--execute'],
    ['--list-tasks','--lane','cpu'], ['--prediction','--task','als/internal','--lane','cpu'],
    ['knislab03','--task','als/internal','--lane','cpu']])
def test_invalid_arguments_never_reach_controller(fake_runtime, args):
    python, calls, env = fake_runtime
    result = subprocess.run(['bash',str(LAUNCHER),*args],env=env,capture_output=True,text=True)
    assert result.returncode == 2
    if calls.exists():
        assert all(json.loads(line)[1].endswith('article_workflows.py') for line in calls.read_text().splitlines())


def test_wrong_host_still_refuses_full_batch_before_any_python_call(fake_runtime):
    python, calls, env = fake_runtime
    env['OMICLASS_LAUNCHER_TEST_HOST']='knislab02'
    result = subprocess.run(['bash',str(LAUNCHER),'knislab03','--execute'],
                            env=env,capture_output=True,text=True)
    assert result.returncode == 2 and 'Run only on knislab03' in result.stderr
    assert not calls.exists()


@pytest.mark.parametrize('reason', ['Required input file missing', 'No usable CUDA GPU', 'Python environment incompatible'])
def test_execution_preflight_failure_prevents_controller_start(fake_runtime, reason):
    python, calls, env = fake_runtime
    env.update(OMICLASS_LAUNCHER_TEST_HOST='new-gpu-server',OMICLASS_LAUNCHER_TEST_PREFLIGHT_FAILURE=reason)
    result = subprocess.run(['bash',str(LAUNCHER),'--task','aml/internal','--lane','gpu','--execute'],
                            env=env,capture_output=True,text=True)
    assert result.returncode==2 and reason in result.stderr
    invoked=[json.loads(line) for line in calls.read_text().splitlines()]
    assert len(invoked)==1 and '--execution-preflight' in invoked[0]


def test_single_task_preserves_explicit_empty_gpu_mask(fake_runtime):
    python, calls, env = fake_runtime
    env.update(CUDA_VISIBLE_DEVICES='',OMICLASS_LAUNCHER_EXPECT_MASK='')
    result = subprocess.run(['bash',str(LAUNCHER),'--task','aml/internal','--lane','gpu','--execute'],
                            env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr  # All runtime/controller calls use the fake interpreter.
