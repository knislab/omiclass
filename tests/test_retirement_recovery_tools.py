"""Guard-only tests. Never signal a real process or fit a model."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT/'tools'/file)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


retire = module('retirement_review', 'retire_paused_cpu.py')
recovery = module('recovery_review', 'run_preserved_als.py')


def fixture_tree():
    rows = [dict(pid=1,ppid=100,state='T',start_ticks='11',argv=['python','run_cpu.py']),
            dict(pid=2,ppid=1,state='T',start_ticks='22',argv=['python','model_worker.py']),
            dict(pid=3,ppid=2,state='T',start_ticks='33',argv=['python','loky'])]
    return dict(launcher_pid=1,processes=rows), {r['pid']:copy.deepcopy(r) for r in rows}


def test_only_exact_closed_tree_is_accepted():
    plan, observed = fixture_tree()
    observed[99] = dict(pid=99,ppid=0,state='R',start_ticks='99',argv=['unrelated'])
    assert set(retire.validate_live(plan,observed)) == {1,2,3}


@pytest.mark.parametrize('change', ['recycled','active','argv','parent','missing','extra_child'])
def test_changed_target_aborts_before_any_signal(change,monkeypatch):
    monkeypatch.setattr(retire,'pidfd_send',lambda *a:pytest.fail('A signal was sent'))
    plan, observed = fixture_tree()
    if change=='recycled':observed[2]['start_ticks']='wrong'
    elif change=='active':observed[2]['state']='R'
    elif change=='argv':observed[2]['argv']=['unrelated']
    elif change=='parent':observed[2]['ppid']=99
    elif change=='missing':del observed[2]
    else:observed[4]=dict(pid=4,ppid=1,state='T',start_ticks='44',argv=['another_job'])
    with pytest.raises(ValueError):retire.validate_live(plan,observed)


def test_outer_restart_script_refuses_retirement(monkeypatch):
    plan, observed = fixture_tree()
    observed[100] = dict(pid=100,ppid=0,state='S',start_ticks='100',argv=['bash','restart_loop.sh'])
    monkeypatch.setattr(retire.socket,'gethostname',lambda:'knislab03')
    monkeypatch.setattr(retire,'processes',lambda:observed)
    monkeypatch.setattr(retire.os,'readlink',lambda p:'/dev/pts/7')
    monkeypatch.setattr(retire,'pidfd_open',lambda *a:pytest.fail('Opened signalling target before outer-loop check'))
    with pytest.raises(ValueError,match='parent'):
        retire.execute({'hosts':{'knislab03':plan}},'hash','knislab03')


def test_wrong_host_refuses_before_process_access(monkeypatch):
    monkeypatch.setattr(retire.socket,'gethostname',lambda:'wrong_host')
    monkeypatch.setattr(retire,'processes',lambda:pytest.fail('Read another host plan'))
    with pytest.raises(ValueError,match='terminal'):retire.execute({},'hash','knislab03')


def test_execute_requires_approved_plan_hash(monkeypatch):
    monkeypatch.setattr(retire,'load_plan',lambda p:({},'approved_hash'))
    monkeypatch.setattr(retire,'execute',lambda *a:pytest.fail('Executed without matching approval hash'))
    monkeypatch.setattr(retire.sys,'argv',['retire','--execute','--host','knislab03'])
    with pytest.raises(SystemExit) as result:retire.main()
    assert result.value.code==2


def test_legacy_path_insertions_stay_pinned():
    original=Path('/tmp/old_omiclass_source');saved=Path('/tmp/frozen_omiclass_source')
    path=recovery.PinnedSourcePath([str(original),'/usr/lib/python'],
        {str(original):str(saved),str(original/'full_runs'):str(saved/'full_runs')})
    path.insert(0,str(original/'full_runs'));path.append(str(original));path.extend([str(original/'full_runs')])
    assert str(original) not in path and str(original/'full_runs') not in path
    assert path[0]==str(saved/'full_runs') and path[-1]==str(saved/'full_runs')


def retirement_certificate(tmp_path):
    record=dict(status='retired',host='knislab04',root=str(tmp_path),
        retirement_plan_sha256='approved',all_target_processes_exited=True,
        processes=[dict(pid=2,start_ticks='22')])
    cert=tmp_path/'certificate.json';cert.write_text(json.dumps(record))
    cert.with_suffix('.sha256').write_text(hashlib.sha256(cert.read_bytes()).hexdigest())
    plan=dict(hosts={'knislab04':dict(processes=record['processes'],requests={'/old/request.json':'hash'})})
    return cert,record,plan


@pytest.mark.parametrize('state', ['gone','still_alive','restarted_launcher'])
def test_recovery_requires_actual_retirement(tmp_path,state):
    cert,record,plan=retirement_certificate(tmp_path)
    current=dict(pid=2,start_ticks='22',state='T',argv=['python']) if state=='still_alive' else None
    rows={9:dict(pid=9,state='S',argv=[str(tmp_path/'full_runs/als/internal/run_cpu.py')])} if state=='restarted_launcher' else {}
    guard=SimpleNamespace(load_plan=lambda p:(plan,'approved'),process=lambda pid:current,processes=lambda:rows)
    if state=='gone':assert recovery.verify_retired(cert,tmp_path,guard)==record
    else:
        with pytest.raises(ValueError):recovery.verify_retired(cert,tmp_path,guard)


def test_recovery_rejects_corrupt_retirement_certificate(tmp_path):
    cert,record,plan=retirement_certificate(tmp_path);cert.write_text('{}')
    guard=SimpleNamespace(load_plan=lambda p:pytest.fail('Used corrupted certificate'))
    with pytest.raises(ValueError,match='checksum'):recovery.verify_retired(cert,tmp_path,guard)
