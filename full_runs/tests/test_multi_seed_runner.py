"""Sequential seed dispatch and real CLI previews; never launch experiments."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
import model_runner as models


@pytest.mark.parametrize('lane', ['cpu', 'gpu'])
@pytest.mark.parametrize('seeds', [[61], [61, 73, 80, 89]])
def test_each_seed_finishes_before_next_and_keeps_all_options(monkeypatch, lane, seeds):
    events = []
    seen = []
    def run(task, actual_lane, args):
        events.append(('start', args.seed))
        assert actual_lane == lane and task == 'cll/internal'
        assert isinstance(args.seed, int)
        seen.append(args)
        events.append(('finish', args.seed))
        return 0
    monkeypatch.setattr(models, '_run_seed', run)
    assert models.main('cll/internal', lane, ['--seed', *map(str, seeds),
        '--task-jobs', '4', '--within-task-jobs', '8', '--cpu-budget', '32',
        '--scratch-root', '/tmp/scratch', '--settings', '/tmp/settings.json',
        '--run-tag', 'example', '--fresh', '--runnable-only', '--dry-run',
        '--validate-schema', '--status', '--resume-plan']) == 0
    assert events == [event for seed in seeds for event in [('start', seed), ('finish', seed)]]
    assert [args.seed for args in seen] == seeds
    for args in seen:
        assert vars(args) == dict(seed=args.seed, n_jobs=4, within_task_jobs=8,cpu_budget=32,
            scratch_root=Path('/tmp/scratch'),settings=Path('/tmp/settings.json'),run_tag='example',source_run_tag=None,
            fresh=True,runnable_only=True,dry_run=True,validate_schema=True,status=True,resume_plan=True)


def test_failure_returns_original_code_and_does_not_start_later_seeds(monkeypatch):
    seen = []
    def run(task, lane, args):
        seen.append(args.seed)
        return 1 if args.seed == 73 else 0
    monkeypatch.setattr(models, '_run_seed', run)
    assert models.main('cll/internal', 'cpu', ['--seed', '61', '73', '80', '89', '--n-jobs', '4']) == 1
    assert seen == [61, 73]


@pytest.mark.parametrize('values', [[], ['61', 'bad']])
def test_invalid_seed_list_is_rejected_before_any_execution(monkeypatch, values):
    monkeypatch.setattr(models, '_run_seed', lambda *args: pytest.fail('Invalid arguments executed'))
    with pytest.raises(SystemExit) as exc:
        models.main('cll/internal', 'cpu', ['--seed', *values, '--n-jobs', '4'])
    assert exc.value.code == 2


@pytest.mark.parametrize('lane', ['cpu', 'gpu'])
def test_real_entrypoint_previews_each_seed_with_unchanged_single_seed_output(lane):
    command = [sys.executable, '-B', str(HOME/f'cll/internal/run_{lane}.py'),
               '--n-jobs', '4', '--dry-run', '--validate-schema', '--seed']
    one = subprocess.run([*command, '61'], cwd='/tmp', capture_output=True, text=True, check=True)
    original = json.loads(one.stdout)
    many = subprocess.run([*command, '61', '73'], cwd='/tmp', capture_output=True, text=True, check=True)
    decoder = json.JSONDecoder()
    remaining = many.stdout
    previews = []
    while remaining.strip():
        value, end = decoder.raw_decode(remaining.lstrip())
        previews.append(value)
        remaining = remaining.lstrip()[end:]
    assert len(previews) == 2 and previews[0] == original
    for seed, preview in zip((61, 73), previews):
        assert preview['seed'] == seed and preview['task'] == 'cll/internal'
        assert preview['schema_validation'] == 'passed'
        for job in preview['configurations']:
            configuration = next(call['configuration'] for call in job['calls']
                if call['function'] == 'omiclass.config.loaders.freeze_config')
            assert configuration['runtime']['random_state'] == seed
