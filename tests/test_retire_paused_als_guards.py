"""ALS retirement guard checks; all processes and signals are simulated."""
import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('als_retirement_review', ROOT / 'tools/retire_paused_als.py')
als = importlib.util.module_from_spec(spec)
spec.loader.exec_module(als)
guard = als.guard_module()


def fixture_tree():
    rows = [dict(pid=1, ppid=100, state='T', start_ticks='11', argv=['python', 'run_cpu.py']),
            dict(pid=2, ppid=1, state='T', start_ticks='22', argv=['python', 'model_worker.py']),
            dict(pid=3, ppid=2, state='T', start_ticks='33', argv=['python', 'loky'])]
    context = dict(executable='/python', cwd='/old-ALS-attempt',
                   environment={'OMICLASS_CHECKPOINT_ROOT': '/ALS-checkpoints'})
    original = {p['pid']: dict(copy.deepcopy(p), **copy.deepcopy(context)) for p in rows}
    return dict(launcher_pid=1, processes=rows), original, {p['pid']: copy.deepcopy(p) for p in rows}, context


def test_children_precede_parents():
    target, original, observed, context = fixture_tree()
    assert als.children_first(observed) == [3, 2, 1]
    assert set(als.initial_inventory(target, original, observed, guard, lambda pid: context)) == {1, 2, 3}


@pytest.mark.parametrize('change', ['pid_reused', 'resumed', 'command', 'ancestry', 'missing', 'extra_child'])
def test_initial_tree_changes_refuse_before_signals(change, monkeypatch):
    target, original, observed, context = fixture_tree()
    monkeypatch.setattr(guard, 'pidfd_send', lambda *args: pytest.fail('Signal sent'))
    if change == 'pid_reused':
        observed[2]['start_ticks'] = 'changed'
    elif change == 'resumed':
        observed[2]['state'] = 'R'
    elif change == 'command':
        observed[2]['argv'] = ['unrelated']
    elif change == 'ancestry':
        observed[2]['ppid'] = 100
    elif change == 'missing':
        del observed[2]
    else:
        observed[4] = dict(pid=4, ppid=2, state='T', start_ticks='44', argv=['unreviewed'])
    with pytest.raises(ValueError):
        als.initial_inventory(target, original, observed, guard, lambda pid: context)


@pytest.mark.parametrize('change', ['executable', 'cwd', 'environment'])
def test_context_changes_are_refused(change):
    target, original, observed, context = fixture_tree()
    context[change] = {'OMICLASS_CHECKPOINT_ROOT': '/unrelated'} if change == 'environment' else '/unrelated'
    with pytest.raises(ValueError, match='environment changed'):
        als.initial_inventory(target, original, observed, guard, lambda pid: context)


def test_post_kill_state_and_reparenting_do_not_abandon_approved_identity():
    target, original, observed, context = fixture_tree()
    observed[3].update(state='S', ppid=1)
    assert als.check_one(3, original[3], observed[3], lambda pid: context)
    observed[3]['start_ticks'] = 'reused'
    with pytest.raises(ValueError, match='identity changed'):
        als.check_one(3, original[3], observed[3], lambda pid: context)


def test_wrong_host_rejected_before_plan_or_process_access(monkeypatch):
    monkeypatch.setattr(als.socket, 'gethostname', lambda: 'knislab01')
    monkeypatch.setattr(als, 'guard_module', lambda: pytest.fail('Loaded process guard'))
    monkeypatch.setattr(als.sys, 'argv', ['retire', '--execute', '--approved-plan-sha256', als.PLAN_SHA,
                                        '--reviewed-tool-sha256', als.digest(als.__file__)])
    with pytest.raises(ValueError, match='knislab04'):
        als.main()


def test_tool_checksum_required_before_process_access(monkeypatch):
    monkeypatch.setattr(als.socket, 'gethostname', lambda: 'knislab04')
    monkeypatch.setattr(als, 'guard_module', lambda: pytest.fail('Loaded process guard'))
    monkeypatch.setattr(als.sys, 'argv', ['retire', '--execute', '--approved-plan-sha256', als.PLAN_SHA,
                                        '--reviewed-tool-sha256', 'wrong'])
    with pytest.raises(ValueError, match='checksums'):
        als.main()


def test_complete_retirement_loop_uses_only_approved_handles_and_preserves_files(monkeypatch):
    # Real immutable plan/context; simulated target processes. File descriptors
    # point only to /dev/null, and the send callback never sends a real signal.
    plan, plan_sha = guard.load_plan(als.AUDIT / 'cpu_retirement_plan.json')
    target = plan['hosts'][als.HOST]
    observed = {p['pid']: copy.deepcopy(p) for p in target['processes']}
    report = json.loads(als.REPORT.read_text())
    contexts = {p['pid']: {k: copy.deepcopy(p[k]) for k in ('executable', 'cwd', 'environment')}
                for p in report['processes']}
    for context in contexts.values():
        context['environment'] = {k: v for k, v in context['environment'].items() if k in als.CONTEXT_KEYS}
    handles, sent, certificates, audits = {}, [], [], []

    def open_handle(pid):
        fd = os.open(os.devnull, os.O_RDONLY)
        handles[fd] = pid
        return fd

    def send_fake(fd, sig):
        assert sig == als.signal.SIGKILL
        pid = handles[fd]
        sent.append(pid)
        observed[pid]['state'] = 'Z'
        if len(sent) == 1:
            # Regression for the state/parent transition that interrupted AML.
            observed[1250228].update(state='S', ppid=1)

    fake = SimpleNamespace(load_plan=lambda path: (plan, plan_sha),
        validate_live=guard.validate_live, processes=lambda: observed,
        process=lambda pid: observed.get(pid), pidfd_open=open_handle, pidfd_send=send_fake)
    monkeypatch.setattr(als, 'guard_module', lambda: fake)
    monkeypatch.setattr(als.socket, 'gethostname', lambda: als.HOST)
    monkeypatch.setattr(als, 'read_context', lambda pid: contexts[pid])
    monkeypatch.setattr(als, 'check_parent', lambda *args: None)
    monkeypatch.setattr(als, 'write_new', lambda path, data: certificates.append(data))
    monkeypatch.setattr(als, 'audit_host', lambda: audits.append(True))
    monkeypatch.setattr(als.sys, 'argv', ['retire', '--execute', '--approved-plan-sha256', als.PLAN_SHA,
                                        '--reviewed-tool-sha256', als.digest(als.__file__)])
    assert als.main() == 0
    assert len(sent) == 51 and set(sent) == set(observed)
    assert sent[-1] == als.LAUNCHER
    assert sent == als.children_first({p['pid']: p for p in target['processes']})
    assert len(certificates) == 1 and certificates[0]['all_target_processes_exited']
    assert certificates[0]['existing_files_deleted'] is False
    assert certificates[0]['old_receipts_rewritten'] is False
    assert certificates[0]['GPU_processes_touched'] is False
    assert audits == [True]
