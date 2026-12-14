"""Prediction subset execution must retain blockers and advance usable seeds."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('runnable_only,expected', [(False, 1), (True, 0)])
def test_prediction_subset_skips_unavailable_jobs_without_fitting(tmp_path, monkeypatch, runnable_only, expected):
    from full_runs.third_cohort_runner import run_plan
    from _shared import common, third_cohort
    from omiclass.utils import scratch
    import shutil

    calls = []
    jobs = [dict(id='usable', lane='cpu', status='planned_prediction', reasons=[]),
            dict(id='waiting', lane='cpu', status='pending_dependency', reasons=['Source model missing']),
            dict(id='incompatible', lane='cpu', status='incompatible', reasons=['Required genes missing']),
            dict(id='other_lane', lane='gpu', status='planned_prediction', reasons=[])]
    args = SimpleNamespace(dry_run=False, resume_plan=False, status=False, runnable_only=runnable_only,
                           validate_schema=False, scratch_root=tmp_path/'scratch',
                           cpu_budget=2, within_task_jobs=1)

    @contextmanager
    def no_lock(*args, **kwargs):
        yield

    monkeypatch.setattr(common, 'lock', no_lock)
    monkeypatch.setenv('OMICLASS_ARTIFACT_ROOT', str(tmp_path/'artifacts'))
    monkeypatch.setattr(scratch, 'validate_root', lambda path: None)
    monkeypatch.setattr(shutil, 'disk_usage', lambda path: SimpleNamespace(free=32*1024**3))
    monkeypatch.setattr(third_cohort, 'execute_prediction', lambda job: calls.append(job['id']))
    assert run_plan(dict(jobs=jobs, seed_root=str(tmp_path/'seed')), 'cpu', args) == expected
    assert calls == ['usable']
    assert jobs[1]['status'] == 'pending_dependency' and jobs[2]['status'] == 'incompatible'
    assert list(args.scratch_root.iterdir()) == []


def test_runnable_subset_does_not_hide_actual_prediction_error(tmp_path, monkeypatch):
    from full_runs.third_cohort_runner import run_plan
    from _shared import common, third_cohort
    from omiclass.utils import scratch
    import shutil

    @contextmanager
    def no_lock(*args, **kwargs):
        yield

    def fail(job):
        raise RuntimeError('Actual prediction failure')

    monkeypatch.setattr(common, 'lock', no_lock)
    monkeypatch.setenv('OMICLASS_ARTIFACT_ROOT', str(tmp_path/'artifacts'))
    monkeypatch.setattr(scratch, 'validate_root', lambda path: None)
    monkeypatch.setattr(shutil, 'disk_usage', lambda path: SimpleNamespace(free=32*1024**3))
    monkeypatch.setattr(third_cohort, 'execute_prediction', fail)
    args = SimpleNamespace(dry_run=False, resume_plan=False, status=False, runnable_only=True,
                           validate_schema=False, scratch_root=tmp_path/'scratch',
                           cpu_budget=2, within_task_jobs=1)
    with pytest.raises(RuntimeError, match='Actual prediction failure'):
        run_plan(dict(jobs=[dict(id='usable', lane='cpu', status='planned_prediction', reasons=[])],
                      seed_root=str(tmp_path/'seed')), 'cpu', args)
    assert list(args.scratch_root.iterdir()) == []
