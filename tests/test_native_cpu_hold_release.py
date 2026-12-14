"""The released operational hold must dispatch native jobs to the runner."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


def test_native_omiclass_reaches_normal_runner_after_hold_release(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'full_runs/tools/old_stacking_launch_guard.py'
    spec = importlib.util.spec_from_file_location('released_native_cpu_entrypoint', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    requested = ['--seed', '11', '61', '73', '80', '89', '--runnable-only']
    job = dict(id='expression__none__omiclass', classifier='omiclass', classifiers=['omiclass'],
               configuration=dict(seed=11, stacking_method='training-local family selection'))
    calls = []

    def launch(plan, candidate, fingerprint, *args, **kwargs):
        calls.append((plan, candidate, fingerprint))
        return 0

    runner = SimpleNamespace(launch=launch,
        legacy=SimpleNamespace(state_path=lambda *a: tmp_path/'absent-receipt.json'))
    monkeypatch.setitem(sys.modules, 'model_runner', runner)

    def main(task, lane, argv):
        assert (task, lane, argv) == ('als/internal', 'cpu', requested)
        return runner.launch({'task': task}, job, 'new-source-fingerprint')

    assert module.guarded_main(main, 'als/internal', 'cpu', requested) == 0
    assert len(calls) == 1 and calls[0][1] is job
    assert calls[0][2] == 'new-source-fingerprint'
    assert runner.launch is launch
