"""GPU-only task-label correction while fingerprinted CPU code is running.

Profiles are immutable historical templates. The registry owns each task's
label and canonical class order. Corrected GPU jobs receive an explicit repair
record and a distinct fingerprint; unaffected task/CPU identities are retained.
"""
from contextlib import contextmanager
import copy
import csv
from pathlib import Path

KEY = '_dataset_label_repair'
BASE_ID = '_dataset_label_original_identity'
SOURCE = 'full_runs/tools/dataset_labels.py'


def check_metadata(task):
    """Read labels only; never prepare inputs, rename columns or fit anything."""
    path = Path(task['metadata'])
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t' if path.suffix=='.tsv' else ',')
        if task['label'] not in (reader.fieldnames or []):
            raise ValueError(f"Task {task['label']!r} label column is absent from source metadata {path}")
        present = {row[task['label']] for row in reader}
    missing = set(map(str,task['raw_classes'])) - present
    if missing:
        raise ValueError(f'Task metadata {path} lacks declared source classes: {sorted(missing)}')


def repair_plan(plan):
    """Only repair mismatched GPU label fields; preserve the entire CPU plan."""
    if plan.get('mode') == 'prediction_only':
        return plan
    from _shared.common import sha256, identity
    task = plan['definition']
    check_metadata(task)
    changed = []
    for job in plan['jobs']:
        project = job['kwargs']['project']
        if project['classes_names'] != task['classes']:
            raise ValueError('Task/profile canonical class order differs: '+job['id'])
        if project['cluster_column'] != task['label']:
            if job['lane'] != 'gpu':
                raise ValueError('CPU task label mismatch; refusing to change an active CPU configuration: '+job['id'])
            changed.append(job['id'])
    if not changed:
        return plan
    result = copy.deepcopy(plan)
    for job in result['jobs']:
        if job['id'] not in changed:
            continue
        project = job['kwargs']['project']
        job[KEY] = dict(version=1,task=plan['task'],
            original_column=project['cluster_column'],corrected_column=task['label'],
            canonical_classes=copy.deepcopy(task['classes']),
            implementation_sha256=sha256(Path(__file__)))
        project['cluster_column'] = task['label']
    result[BASE_ID] = plan['identity']
    result['identity'] = identity(dict(original_plan_identity=plan['identity'],
        dataset_label_repairs={job['id']:job[KEY] for job in result['jobs'] if KEY in job}))
    # Unaffected receipts retain the original identity. Corrected GPU receipts
    # MUST bind the changed label and this exact implementation instead.
    return result


def fingerprints(plan, sources, implementation, original):
    from _shared.common import identity
    original_plan = dict(plan,identity=plan.get(BASE_ID,plan['identity']))
    original_impl = {k:v for k,v in implementation.items() if k!=SOURCE}
    result = original(original_plan,sources,original_impl)
    for job in plan['jobs']:
        repair = job.get(KEY)
        if repair is None:
            continue
        project = job['kwargs']['project']
        if (job['lane']!='gpu' or repair['task']!=plan['task'] or
                project['cluster_column']!=repair['corrected_column'] or
                project['classes_names']!=repair['canonical_classes'] or
                repair['corrected_column']!=plan['definition']['label'] or
                repair['implementation_sha256']!=implementation.get(SOURCE,repair['implementation_sha256'])):
            raise ValueError('Dataset label repair identity/configuration mismatch: '+job['id'])
        result[job['id']] = identity(dict(original_fingerprint=result[job['id']],dataset_label_repair=repair))
    return result


@contextmanager
def corrected_plans():
    """Apply only in the new GPU controller; child requests already carry the fix."""
    import model_runner
    original_plan = model_runner.build_plan
    original_fingerprints = model_runner.legacy.fingerprints
    original_implementation = model_runner.implementation
    def build_plan(*args,**kwargs):
        return repair_plan(original_plan(*args,**kwargs))
    def bound_fingerprints(plan,sources,implementation):
        return fingerprints(plan,sources,implementation,original_fingerprints)
    def implementation():
        from _shared.common import sha256
        return dict(original_implementation(),**{SOURCE:sha256(Path(__file__))})
    model_runner.build_plan = build_plan
    model_runner.legacy.fingerprints = bound_fingerprints
    model_runner.implementation = implementation
    try:
        yield
    finally:
        model_runner.build_plan = original_plan
        model_runner.legacy.fingerprints = original_fingerprints
        model_runner.implementation = original_implementation


def main(task,lane,argv=None):
    if lane!='gpu':
        raise ValueError('Dataset label correction entrypoint is GPU-only')
    import model_runner
    from tools.bulkrnabert_cuda_python import configure_runtime
    configure_runtime()
    with corrected_plans():
        return model_runner.main(task,lane,argv)
