"""Resume policy regressions; no writes to actual CLL results."""
import copy
import json
from pathlib import Path
import sys

import pytest

HOME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HOME), str(HOME.parent)]
from _shared import resume_compat
from _shared import execution_scheduler
import model_runner


def compatibility(tmp_path, monkeypatch):
    root = tmp_path/'cll/internal/results/seed_11'
    root.mkdir(parents=True)
    old, new = {'model.py': 'old'}, {'model.py': 'new', 'repair.py': 'added'}
    inputs = {'input.csv': {'sha256': 'input', 'bytes': 4}}
    manifest = dict(seed_root=str(root), plan_identity='same-science', original_implementation=old,
        repaired_implementation=new, input_identities=inputs)
    path = tmp_path/'compatibility.json';path.write_text(json.dumps(manifest))
    for lane in ('cpu','gpu'):
        (root/(lane+'_provenance.json')).write_text(json.dumps(dict(implementation=old,input_identities=inputs)))
    monkeypatch.setattr(resume_compat, 'MANIFEST', path)
    monkeypatch.setattr(resume_compat, 'HOME', tmp_path)
    return dict(seed_root=str(root),identity='same-science'), old, new, inputs


def test_compatibility_accepts_only_exact_audited_source_inputs_and_plan(tmp_path, monkeypatch):
    plan, old, new, inputs = compatibility(tmp_path, monkeypatch)
    effective, manifest = resume_compat.resolve(plan, new, inputs)
    assert effective == old and Path(manifest).is_file()
    with pytest.raises(ValueError, match='source'):
        resume_compat.resolve(plan, dict(new, **{'unreviewed.py':'change'}), inputs)
    with pytest.raises(ValueError, match='input'):
        resume_compat.resolve(plan, new, {'input.csv':{'sha256':'changed'}})
    with pytest.raises(ValueError, match='configuration'):
        resume_compat.resolve(dict(plan,identity='new-search-space'), new, inputs)
    unrelated = dict(plan,seed_root=str(tmp_path/'another-dataset'))
    assert resume_compat.resolve(unrelated,new,inputs) == (new,None)


@pytest.mark.parametrize('lane,completed,pending', [('cpu',7,1), ('gpu',80,20)])
def test_scheduler_filters_completed_tasks_before_gpu_extraction(tmp_path, monkeypatch, lane, completed, pending):
    jobs = [dict(id=f'job{i}',lane=lane,comparison_group='one',kwargs={'runtime':{'n_jobs':4}})
            for i in range(completed+pending)]
    plan = dict(jobs=jobs,seed_root=str(tmp_path),identity='same')
    monkeypatch.setattr(model_runner,'resume_actions',lambda *a: dict(reused=[j['id'] for j in jobs[:completed]],pending=[j['id'] for j in jobs[completed:]]))
    scheduled = []
    def schedule(ready, **kwargs):
        scheduled.extend(j['id'] for j in ready)
        assert kwargs['task_jobs']==4 and kwargs['cpu_budget']==16
        assert callable(kwargs['extract']) if lane=='gpu' else kwargs['extract'] is None
        return [(j,True,None) for j in ready]
    monkeypatch.setattr(execution_scheduler,'schedule',schedule)
    results=model_runner.run_jobs(plan,lane,{j['id']:'fp' for j in jobs},{},None,{},4,{}, {},cpu_budget=16,within_task_jobs=16)
    assert len(results)==completed+pending and all(results)
    assert scheduled==[j['id'] for j in jobs[completed:]]


def test_invalid_complete_receipt_is_never_silently_rescheduled(tmp_path, monkeypatch):
    job=dict(id='successful',lane='cpu')
    path=tmp_path/'cpu/successful/state.json';path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(status='complete')))
    plan=dict(seed_root=str(tmp_path),jobs=[job])
    monkeypatch.setattr(model_runner,'verify_receipt',lambda *a:(False,'checksum mismatch'))
    before=path.read_bytes()
    with pytest.raises(ValueError,match='preserved'):
        model_runner.resume_actions(plan,'cpu',{'successful':'fp'})
    assert path.read_bytes()==before


def test_completed_comparisons_are_read_only_and_tampering_is_not_overwritten(tmp_path):
    root=HOME/'_execution_checks'
    # This test's basetemp is already below full_runs, as required by owned().
    # conftest scopes write ownership to this isolated pytest fixture.
    attempt=tmp_path/'attempt';out=attempt/'out';out.mkdir(parents=True)
    (attempt/'worker_result.json').write_text(json.dumps(dict(out_dir=str(out))))
    (out/'leaderboard.csv').write_text('model,selection_score_mean,selection_scoring\nrf,0.8,f1_macro\n')
    job=dict(id='job',lane='cpu',comparison_group='same')
    state=tmp_path/'cpu/job/state.json';state.parent.mkdir(parents=True)
    state.write_text(json.dumps(dict(attempt=str(attempt))))
    plan=dict(seed_root=str(tmp_path),jobs=[job])
    model_runner.comparisons(plan,'cpu',{'job'})
    directory=tmp_path/'comparisons/cpu/same'
    before={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in directory.iterdir()}
    model_runner.comparisons(plan,'cpu',{'job'})
    assert before=={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in directory.iterdir()}
    (directory/'leaderboard.csv').write_text('model,selection_score_mean,selection_scoring,task,run\nrf,0.1,f1_macro,job,changed\n')
    tampered=(directory/'leaderboard.csv').read_bytes()
    with pytest.raises(ValueError,match='preserved'):
        model_runner.comparisons(plan,'cpu',{'job'})
    assert (directory/'leaderboard.csv').read_bytes()==tampered
