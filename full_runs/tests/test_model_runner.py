"""Bounded model-task scheduling checks; no manuscript runs or GPU extraction."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import pytest

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
sys.path.insert(0, str(HOME.parent))
sys.path.insert(0, str(HOME / 'tests'))
sys.dont_write_bytecode = True

import model_runner as models
import model_worker
from _shared import runner, common
from _shared.catalogue import registry, validate_schema


@pytest.mark.parametrize('task', list(registry()[0]['tasks']))
def test_model_plan_stays_in_one_dataset_and_preserves_configs(task):
    original = models.grouped_plan(task, 11, 1)
    plan = models.build_plan(task, 11, 16)
    if plan.get('mode') == 'prediction_only':
        assert len(plan['jobs']) == 332
        assert all(j['kind']=='prediction' and not j['training'] for j in plan['jobs'])
        return
    by_id = {job['id']: job for job in original['jobs']}
    assert len(plan['expected']['cpu']) == len(original['expected']['cpu']) * 4
    assert len(plan['expected']['gpu']) == len(original['expected']['gpu']) * 5
    assert plan['identity'] == models.build_plan(task, 11, 1)['identity']
    for job in plan['jobs']:
        group = by_id[job['comparison_group']]
        classifier = job['classifier']
        assert job['classifiers'] == [classifier]
        assert job['kwargs']['runtime']['n_jobs'] == 1
        assert Path(job['kwargs']['project']['out_dir']).is_relative_to(Path(plan['seed_root']))
        cfg = validate_schema(job)
        assert cfg.runtime.random_state == 11
        assert (cfg.classification.requested if job['lane'] == 'cpu' else cfg.foundation.classifiers) == [classifier]
        for key in ('models', 'de', 'de_gene_selection', 'normalization'):
            assert job['kwargs'][key] == group['kwargs'][key]
        assert job['condition'] == group['condition']


@pytest.mark.parametrize('lane,expected', [('cpu', 8), ('gpu', 100)])
def test_entrypoint_preview_contains_only_brca_internal(lane, expected):
    result = subprocess.run([sys.executable, '-B', str(HOME / f'brca/internal/run_{lane}.py'),
        '--seed', '11', '--n-jobs', '16', '--dry-run', '--validate-schema'],
        cwd='/tmp', capture_output=True, text=True, check=True)
    output = json.loads(result.stdout)
    assert output['task'] == 'brca/internal' and 'dataset_schedule' not in output
    available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    assert output['scheduling'] == dict(dataset='brca/internal', max_parallel_tasks=min(16, expected, available),
        model_tasks=expected, per_task_n_jobs=1, cv_parallelism=1)
    assert output['schema_validation'] == 'passed'
    assert output['classification_configurations'] == expected
    assert len(output['configurations']) == expected


@pytest.mark.parametrize('lane', ['cpu', 'gpu'])
def test_bounded_scheduler_overlaps_models_and_keeps_failures(monkeypatch, tmp_path, lane):
    plan = models.build_plan('brca/internal', 11, 16)
    jobs = [job for job in plan['jobs'] if job['lane'] == lane][:5]
    plan['jobs'] = jobs
    expected = {job['id']: job['id'] for job in jobs}
    mutex = threading.Lock()
    barrier = threading.Barrier(3)
    active, peak, started, cache_keys = 0, 0, [], {}
    def launch(plan, job, fingerprint, context, lane_lock, extraction_key):
        nonlocal active, peak
        with mutex:
            active += 1
            peak = max(peak, active)
            started.append(job['id'])
            cache_keys[job['id']] = extraction_key
            number = len(started)
        if number <= 3:
            barrier.wait(timeout=3)
        time.sleep(.02)
        with mutex:
            active -= 1
        return job['classifier'] != 'svm'
    monkeypatch.setattr(models, 'launch', launch)
    monkeypatch.setattr(runner, 'update_status', lambda *a, **k: None)
    outcomes = models.run_jobs(plan, lane, expected, {}, None, {}, 3, {}, {})
    assert peak == 3 and active == 0 and set(started) == set(expected)
    assert len(outcomes) == 5 and not all(outcomes)
    for a in jobs:
        for b in jobs:
            if a['comparison_group'] == b['comparison_group']:
                assert cache_keys[a['id']] == cache_keys[b['id']]


def test_shared_extraction_runs_once_and_rejects_modified_payload(tmp_path, monkeypatch):
    from omiclass.foundation.extraction import Extraction
    from omiclass.foundation import assets
    signature = {'weights': 'one'}
    monkeypatch.setattr(assets, 'encoder_identities', lambda cfg: dict(signature))
    cfg = validate_schema(next(j for j in models.build_plan('brca/internal', 11, 16)['jobs'] if j['lane'] == 'gpu'))
    counts = pd.DataFrame([[1, 2], [3, 4]], index=['g1', 'g2'], columns=['s1', 's2'])
    calls = []
    def extract(counts, cfg, out, metadata, **options):
        calls.append(out)
        out.mkdir(parents=True)
        (out / 'extraction.json').write_text('{}')
        return Extraction(counts.T.copy(), {'original': True})
    cached = model_worker.cached_extraction(extract, tmp_path / 'cache', 'same-configuration')
    other = cfg.model_copy(deep=True)
    other.foundation.classifier = 'svm'
    other.foundation.classifiers = ['svm']
    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(cached, counts, cfg, tmp_path / 'first')
        two = pool.submit(cached, counts, other, tmp_path / 'second')
        first, second = one.result(), two.result()
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first.features, second.features)
    try:
        first.features.iloc[0, 0] = 999
    except ValueError:  # immutable mmap arrays are the new shared contract
        pass
    assert second.features.iloc[0, 0] == 1
    pca = cfg.model_copy(deep=True)
    pca.foundation.representation = 'pca'
    pca.bulkformer.reduction.strategy = 'pca'
    cached_pca = model_worker.cached_extraction(extract, tmp_path / 'cache', 'different-representation-group')
    third = cached_pca(counts, pca, tmp_path / 'pca')
    assert len(calls) == 1
    pd.testing.assert_frame_equal(second.features, third.features)
    signature['weights'] = 'two'
    cached(counts, cfg, tmp_path / 'new-assets')
    assert len(calls) == 2
    key = common.read(tmp_path / 'new-assets/shared_cache.json')['key']
    manifest = common.read(tmp_path / 'cache' / key / 'cache.json')
    Path(manifest['payload']).write_bytes(b'altered')
    with pytest.raises(ValueError, match='checksum changed'):
        cached(counts, cfg, tmp_path / 'third')


def test_cpu_training_cannot_fall_back_to_gpu_extraction(tmp_path, monkeypatch):
    from omiclass.foundation import assets
    monkeypatch.setattr(assets, 'encoder_identities', lambda cfg: {'weights': 'fixture'})
    cfg = validate_schema(next(j for j in models.build_plan('brca/internal', 11, 1)['jobs'] if j['lane'] == 'gpu'))
    counts = pd.DataFrame([[1, 2]], index=['g1'], columns=['s1', 's2'])
    def forbidden(*a, **k):
        raise AssertionError('CPU training attempted a GPU forward')
    cached = model_worker.cached_extraction(forbidden, tmp_path / 'cache', require_cached=True)
    with pytest.raises(ValueError, match='CPU training cannot extract'):
        cached(counts, cfg, tmp_path / 'output')


def test_extraction_producer_populates_cpu_cache_without_training(tmp_path, monkeypatch):
    from omiclass.foundation import assets, extraction
    from _shared import worker
    job = copy.deepcopy(next(j for j in models.build_plan('brca/internal', 11, 1)['jobs'] if j['lane'] == 'gpu'))
    shared = tmp_path / 'shared';shared.mkdir()
    expression = shared / 'expression.csv'
    pd.DataFrame([[1., 2., 3., 4.], [4., 3., 2., 1.]],
                 index=['g1', 'g2'], columns=['a', 'b', 'c', 'd']).to_csv(expression)
    metadata = shared / 'metadata.csv'
    pd.DataFrame({'label': ['A', 'B', 'A', 'B']}, index=['a', 'b', 'c', 'd']).to_csv(metadata)
    split = shared / 'split.json'
    common.atomic(split, dict(train_index=['a', 'b'], test_index=['c', 'd']))
    job['expression'] = str(expression)
    job['external'] = None
    job['kwargs']['project'].update(meta_path=str(metadata), cluster_column='label', classes_names=['A', 'B'])
    job['kwargs']['foundation']['split_path'] = str(split)
    monkeypatch.setattr(worker, 'resources', lambda *a: None)
    monkeypatch.setattr(assets, 'encoder_identities', lambda cfg: {'weights': 'fixture'})
    calls = []
    def forward(counts, cfg, out, metadata, **options):
        calls.append(cfg.foundation.representation)
        out.mkdir(parents=True)
        common.atomic(out / 'extraction.json', dict(representation=cfg.foundation.representation))
        return extraction.Extraction(counts.T, {'frozen': True})
    monkeypatch.setattr(extraction, 'extract', forward)
    attempt = tmp_path / 'producer';attempt.mkdir()
    model_worker.execute(dict(phase='extraction', plan=dict(shared=str(shared), seed=11, definition={}),
                              job=job, attempt=str(attempt)))
    assert calls == ['full'] and (attempt / 'extraction_complete.json').is_file()
    cfg = validate_schema(job)
    cfg.foundation.representation = 'pca'
    cfg.bulkformer.reduction.strategy = 'pca'
    def forbidden(*a, **kw):
        pytest.fail('Classifier phase attempted extraction')
    cached = model_worker.cached_extraction(forbidden, shared / 'foundation_cache', require_cached=True)
    result = cached(extraction.read_expression(expression), cfg, tmp_path / 'cpu-extraction', extraction.read_expression(expression).T)
    assert result.features.shape == (4, 2)
    assert common.read(tmp_path / 'cpu-extraction/shared_cache.json')['representation'] == 'pca'
    assert not (attempt / 'worker_result.json').exists()


def test_task_and_internal_parallelism_do_not_change_scientific_plan():
    serial = models.build_plan('brca/internal', 11, 1, within_task_jobs=1)
    parallel = models.build_plan('brca/internal', 11, 4, within_task_jobs=8)
    assert serial['identity'] == parallel['identity']
    for one, many in zip(serial['jobs'], parallel['jobs']):
        assert many['kwargs']['runtime']['n_jobs'] == 8
        expected = copy.deepcopy(many['kwargs'])
        expected['runtime']['n_jobs'] = 1
        assert expected == one['kwargs']


def test_fresh_refuses_partial_output_without_receipt(tmp_path, monkeypatch):
    plan = models.build_plan('brca/internal', 11, 1)
    plan['seed_root'] = str(tmp_path)
    partial = tmp_path / 'cpu/orphan/attempt_0001'
    partial.mkdir(parents=True)
    (partial / 'run.log').write_text('unfinished fitting')
    monkeypatch.setattr(models, 'build_plan', lambda *a, **kw: plan)
    assert models.main('brca/internal', 'cpu', ['--seed', '11', '--task-jobs', '1', '--fresh']) == 1
    assert (partial / 'run.log').read_text() == 'unfinished fitting'


def test_classifier_group_selection_uses_cv_and_never_partial_results(tmp_path):
    plan = models.build_plan('brca/internal', 11, 16)
    plan = copy.deepcopy(plan)
    plan['seed_root'] = str(tmp_path)
    plan['jobs'] = [j for j in plan['jobs'] if j['lane'] == 'cpu' and j['comparison_group'] == 'expression__none']
    completed = []
    for number, job in enumerate(plan['jobs']):
        attempt = tmp_path / f'attempt{number}'
        run = attempt / 'run'
        run.mkdir(parents=True)
        # SVM has the highest CV score; no held-out metric enters this table.
        score = .9 if job['classifier'] == 'svm' else .5
        pd.DataFrame([dict(model=job['classifier'], selection_score_mean=score,
            selection_scoring='f1_macro')]).to_csv(run / 'leaderboard.csv', index=False)
        common.atomic(attempt / 'worker_result.json', dict(out_dir=str(run)))
        common.atomic(runner.state_path(plan, job), dict(attempt=str(attempt)))
        completed.append(job['id'])
    result = models.comparisons(plan, 'cpu', set(completed))['expression__none']
    assert result['selected_model'] == 'svm' and result['holdout_used'] is False
    result = models.comparisons(plan, 'cpu', set(completed[:-1]))['expression__none']
    assert result['status'] == 'incomplete' and result['selected_model'] is None


@pytest.mark.parametrize('family', ['svm', 'lr', 'mlp', 'omiclass'])
def test_real_cpu_family_api_and_receipt(tmp_path, monkeypatch, family):
    from test_reference_runners import tiny_request, small_native_builders
    request, counts, split = tiny_request(tmp_path, 'frozen_quantile')
    job = request['job']
    job['classifiers'] = [family]
    job['classifier'] = family
    job['kwargs']['classification']['classifiers'] = [family]
    job['kwargs']['runtime']['n_jobs'] = 1
    small_native_builders(monkeypatch)
    model_worker.execute(request)
    result = common.read(Path(request['attempt']) / 'worker_result.json')
    assert result['status'] == 'complete'
    manifest = common.read(Path(result['out_dir']) / 'classification.json')
    assert manifest['classifiers'] == [family]
    receipt = models.complete_receipt(Path(request['attempt']), job, 'fixture', split)
    assert models.verify_receipt(receipt, 'fixture')[0]
    expected = 4 if family == 'omiclass' else 1
    assert len(receipt['verification']['models']) == expected


def test_entrypoints_no_longer_schedule_across_datasets():
    assert not (HOME / 'dataset_runner.py').exists()
    corrected={'als/internal','als/hiseq','ibd/internal','ibd/ibdmdb','ibd/gse235236'}
    for path in HOME.glob('*/*/run_*.py'):
        task=path.parent.relative_to(HOME).as_posix()
        expected=('from tools.dataset_labels import main' if path.name=='run_gpu.py' and task in corrected
                  else 'from model_runner import main')
        assert expected in path.read_text()


def test_worker_launch_budget_and_single_dataset_paths(tmp_path, monkeypatch):
    from _shared.catalogue import remap
    plan = models.build_plan('brca/internal', 11, 16)
    plan = remap(plan, {plan['seed_root']: str(tmp_path / 'seed_11')})
    job = next(j for j in plan['jobs'] if j['lane'] == 'cpu' and j['classifier'] == 'svm')
    calls = []
    def invoke(command, **options):
        calls.append((command, options))
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(models.subprocess, 'run', invoke)
    with (tmp_path / 'lane.lock').open('w') as stream:
        assert not models.launch(plan, job, 'fingerprint', {'split': {}}, stream, 'cache-key')
        command, options = calls[0]
        assert Path(command[2]).name == 'model_worker.py'
        assert options['pass_fds'] == (stream.fileno(),)
        assert all(options['env'][name] == '1' for name in models.THREAD_ENV)
        assert options['env']['CUDA_VISIBLE_DEVICES'] == ''
        request = common.read(command[3])
        assert request['job']['classifiers'] == ['svm']
        assert request['job']['kwargs']['runtime']['n_jobs'] == 1
        assert request['plan']['definition']['label'] == plan['definition']['label']


def test_existing_dataset_lock_prevents_any_status_change(tmp_path, monkeypatch):
    plan = models.build_plan('brca/internal', 11, 16)
    plan['seed_root'] = str(tmp_path)
    monkeypatch.setattr(models, 'build_plan', lambda *a, **kw: plan)
    state = tmp_path / 'status.json'
    state.write_text('existing running job')
    with common.lock(tmp_path / '.cpu.lock'):
        assert models.main('brca/internal', 'cpu', ['--seed', '11', '--n-jobs', '16']) == 1
    assert state.read_text() == 'existing running job'


def test_real_subprocesses_complete_svm_and_lr_tasks(tmp_path,monkeypatch):
    from test_reference_runners import tiny_request
    from _shared.catalogue import remap
    request, _, split = tiny_request(tmp_path, 'frozen_quantile')
    plan = request['plan']
    base = request['job']
    jobs = []
    for family in ('svm', 'lr'):
        job = copy.deepcopy(base)
        job.update(id=base['id'] + '__' + family, classifiers=[family], classifier=family,
                   comparison_group=base['id'])
        placeholder = Path(plan['seed_root']) / 'cpu' / job['id'] / 'ATTEMPT'
        job = remap(job, {request['attempt']: str(placeholder)})
        job['kwargs']['classification']['classifiers'] = [family]
        job['kwargs']['runtime']['n_jobs'] = 1
        jobs.append(job)
    plan['jobs'] = jobs
    plan['expected'] = dict(cpu=[j['id'] for j in jobs], gpu=[])
    # Child interpreters do not inherit Python monkeypatches. Give their normal
    # production containment helper the explicit isolated writable root instead.
    monkeypatch.setenv('OMICLASS_PORTABLE','1')
    monkeypatch.setenv('OMICLASS_RESULTS_ROOT',str(tmp_path))
    monkeypatch.setenv('OMICLASS_ARTIFACT_ROOT',str(tmp_path/'artifacts'))
    expected = {job['id']: 'synthetic-' + job['classifier'] for job in jobs}
    with common.lock(Path(plan['seed_root']) / '.cpu.lock') as lane_lock:
        outcomes = models.run_jobs(plan, 'cpu', expected, {'split': split}, lane_lock, {}, 2, {}, {})
    assert all(outcomes) and len(outcomes) == 2
    for job in jobs:
        receipt = common.read(runner.state_path(plan, job))
        assert receipt['n_jobs'] == 1
        assert models.verify_receipt(receipt, expected[job['id']])[0]
