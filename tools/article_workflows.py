#!/usr/bin/env python3
"""Read-only catalogue discovery and single-workflow eligibility for the launcher.

Listing uses the checked-in catalogue snapshot. Selection asks the existing
planner for current data/protocol readiness, without fitting or launching jobs.
The selector writes only its phase token to stdout; explanations go to stderr.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import difflib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 61, 73, 80, 89)


def catalogue():
    original=ROOT/'full_runs/registry.json'
    return json.loads((original if original.is_file() else ROOT/'full_runs/config/registry.json').read_text())


def workflow_definition(name):
    data = catalogue()
    if name in data.get('retired_tasks', {}):
        raise ValueError('Retired workflow '+name+': '+data['retired_tasks'][name]['reason'])
    if name not in data['tasks']:
        matches = difflib.get_close_matches(name, data['tasks'], n=3)
        hint = ' Did you mean '+', '.join(matches)+'?' if matches else ''
        raise ValueError('Unknown workflow '+repr(name)+'. Use --list-tasks.'+hint)
    return data['tasks'][name]


def entrypoint(name, lane):
    workflow_definition(name)  # Validate before constructing a path.
    path = ROOT/'full_runs'/name/('run_'+lane+'.py')
    if not path.is_file():
        raise ValueError('Workflow '+name+' has no '+lane.upper()+' entrypoint: '+str(path))
    return path


def planned_workflow(name, tag, seed=11):
    sys.path[:0] = [str(ROOT), str(ROOT/'full_runs')]
    from model_runner import build_plan
    return build_plan(name, seed, 1, run_tag=tag)


def blocked_training_jobs(plan):
    from _shared.compatibility import availability
    return availability(plan)[0]


def inspect_workflow(name, lane, tag, *, execution_preflight=False, scratch_root=None):
    entrypoint(name, lane)
    plan = planned_workflow(name, tag)
    jobs = [job for job in plan['jobs'] if job['lane'] == lane]
    if not jobs:
        raise ValueError('Workflow '+name+' has no configured '+lane.upper()+' jobs')
    phase = 'prediction' if plan.get('mode') == 'prediction_only' else 'training'
    reasons = Counter()
    statuses = Counter()
    if phase == 'prediction':
        # Source artifacts can be complete for a later seed while seed11 is
        # still pending. Do not reject that otherwise usable prediction run.
        plans = [plan] + [planned_workflow(name, tag, seed) for seed in SEEDS[1:]]
        jobs = [job for current in plans for job in current['jobs'] if job['lane'] == lane]
        for job in jobs:
            statuses[job['status']] += 1
            if job['status'] != 'planned_prediction':
                reasons['; '.join(job.get('reasons', [])) or job['status']] += 1
        eligible = statuses['planned_prediction']
        eligible_jobs = [job for job in jobs if job['status']=='planned_prediction']
    else:
        blocked = blocked_training_jobs(plan)
        for job in jobs:
            if job['id'] in blocked:
                reasons[blocked[job['id']]] += 1
        eligible = sum(job['id'] not in blocked for job in jobs)
        eligible_jobs = [job for job in jobs if job['id'] not in blocked]
        statuses.update(runnable=eligible, blocked=len(jobs)-eligible)
    if execution_preflight and eligible_jobs:
        if scratch_root is None:
            raise ValueError('Execution preflight requires --scratch-root')
        from article_execution_preflight import check_execution
        try:
            check_execution(ROOT, plan, eligible_jobs, lane, scratch_root)
        except Exception as error:
            raise ValueError('Execution preflight failed: '+str(error)) from error
    return dict(workflow=name, lane=lane, phase=phase, total=len(jobs), eligible=eligible,
                scope='prediction jobs across five seeds' if phase == 'prediction' else 'configurations per seed',
                statuses=dict(statuses), reasons=dict(reasons))


def list_workflows():
    data = catalogue()
    counts = {}
    path = ROOT/'full_runs/CONFIGURATIONS.tsv'
    if path.is_file():
        with path.open() as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                key = (row['task'], row['lane'])
                counts.setdefault(key, Counter())[row['availability']] += int(row['classifier_configurations'])

    def lane_text(name, lane):
        if not (ROOT/'full_runs'/name/('run_'+lane+'.py')).is_file():
            return 'no entrypoint'
        statuses = counts.get((name, lane))
        if not statuses:
            return 'configured; readiness not catalogued'
        return 'yes; '+', '.join(str(n)+' '+status for status, n in sorted(statuses.items()))

    rows = []
    for name, definition in sorted(data['tasks'].items()):
        phase = 'prediction' if definition['protocol'] == 'prediction_only' else 'training'
        rows.append((name, phase, lane_text(name, 'cpu'), lane_text(name, 'gpu')))
    widths = [max(len(row[i]) for row in [('WORKFLOW', 'MODE', 'CPU', 'GPU'), *rows]) for i in range(4)]
    for row in [('WORKFLOW', 'MODE', 'CPU', 'GPU'), *rows]:
        print('  '.join(value.ljust(widths[i]) for i, value in enumerate(row)).rstrip())
    print('\nLane support and counts above are the checked-in catalogue snapshot.')
    print('Use --task WORKFLOW --lane cpu|gpu for current eligibility and blocker reasons.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--list-tasks', action='store_true')
    group.add_argument('--task')
    parser.add_argument('--lane', choices=['cpu', 'gpu'])
    parser.add_argument('--run-tag', default='article_20261213_v1')
    parser.add_argument('--execution-preflight', action='store_true',
                        help='Check the local execution environment without starting a controller')
    parser.add_argument('--scratch-root', type=Path)
    args = parser.parse_args(argv)
    if args.list_tasks:
        list_workflows()
        return 0
    if not args.lane:
        parser.error('--task requires --lane')
    try:
        with redirect_stdout(sys.stderr):
            info = inspect_workflow(args.task, args.lane, args.run_tag,
                                    execution_preflight=args.execution_preflight, scratch_root=args.scratch_root)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print('Cannot select '+repr(args.task)+': '+str(error), file=sys.stderr)
        return 2
    print(info['phase'])
    print(info['workflow']+' ['+info['lane']+', '+info['phase']+']: '+str(info['eligible'])+
          '/'+str(info['total'])+' currently eligible '+info['scope']+'.', file=sys.stderr)
    for reason, count in info['reasons'].items():
        print('  '+str(count)+' unavailable: '+reason, file=sys.stderr)
    if not info['eligible']:
        print('No eligible configurations: preview only; --execute will refuse this workflow/lane.', file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
