"""Read-only DKFZ preflight. Never extracts, fits, repairs, or writes inputs."""
from pathlib import Path


def availability(plan):
    from .references import availability as reference_availability
    blocked, evidence = reference_availability(plan)
    task = plan['definition']
    if 'input_units' in task:
        blocked.update(_new_task_blockers(plan))
    if plan['definition']['protocol'] != 'frozen_external':
        return blocked, evidence
    import numpy as np
    import pandas as pd
    from omiclass.utils.io import load_matrix

    def gene_ids(path):
        # Read only the gene column; leave measured values untouched.
        return pd.read_csv(path, usecols=[0], dtype=str).iloc[:, 0].tolist()

    task = plan['definition']
    spec = task['external']
    from .inputs import external_ids
    _, ids = external_ids(task)
    reasons = {}
    try:
        reference, external = set(gene_ids(task['expression'])), set(gene_ids(spec['counts']))
        missing, extra = sorted(reference-external), sorted(external-reference)
        evidence['counts'] = dict(reference=task['expression'], external=spec['counts'],
            missing_genes=missing, additional_genes=extra)
        if missing or extra:
            reason = (f'DKFZ counts differ from the frozen reference gene universe: {len(missing)} missing, '
                f'{len(extra)} extra. A compatible measured count export is required; no zero filling or '
                'count-universe intersection is permitted by this recovered protocol.')
            for model in ['bulkformer', 'cellfm_1view', 'cellfm_20view']:
                reasons[model] = reason
    except (OSError, ValueError, KeyError) as exc:
        for model in ['bulkformer', 'cellfm_1view', 'cellfm_20view']:
            reasons[model] = f'DKFZ count-input preflight failed: {exc}'
    try:
        job = next(j for j in plan['jobs'] if j.get('model') == 'bulkrnabert')
        vocabulary_path = job['kwargs']['bulkrnabert']['vocabulary_path']
        vocabulary = Path(vocabulary_path).read_text().splitlines()
        tpm = load_matrix(spec['tpm'])
        missing = sorted(set(vocabulary)-set(tpm.index))
        present = [g for g in vocabulary if g in tpm.index]
        values = tpm.loc[present, ids].to_numpy()
        invalid = np.logical_not(np.isfinite(values)).any(axis=1)
        invalid_genes = np.asarray(present)[invalid].tolist()
        evidence['bulkrnabert'] = dict(tpm=spec['tpm'], vocabulary=vocabulary_path,
            missing_vocabulary_genes=missing, nonfinite_vocabulary_genes=invalid_genes)
        if missing or invalid_genes:
            reasons['bulkrnabert'] = (f'DKFZ TPM lacks {len(missing)} measured vocabulary genes and has '
                f'{len(invalid_genes)} additional present vocabulary rows with nonfinite values. '
                'A compatible measured TPM export is required; no invented measurements are permitted.')
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        reasons['bulkrnabert'] = f'DKFZ TPM-input preflight failed: {exc}'
    for job in plan['jobs']:
        if job.get('model') in reasons:
            blocked[job['id']] = reasons[job['model']]
    return blocked, evidence


def _new_task_blockers(plan):
    """Apply declared source-unit and readiness contracts to new tasks only."""
    task = plan['definition']
    blocked = {}
    reason = task.get('blocked_reason')
    missing = [task[k] for k in ['expression', 'metadata'] if not Path(task[k]).is_file()]
    if missing:
        reason = '; '.join(filter(None, [reason, 'Missing prepared inputs: ' + ', '.join(missing)]))
    for job in plan['jobs']:
        why = '; '.join(filter(None, [reason, job.get('blocked_reason'), task.get('model_blockers', {}).get(job.get('model'))]))
        count_path = (task.get('de_training_counts') if job['kwargs'].get('run_de') else
                      task.get('foundation_counts') if job.get('model','').startswith('cellfm') else None)
        if count_path and not Path(count_path).is_file():
            why = '; '.join(filter(None, [why, 'Missing measured count input: '+count_path]))
        if why:
            blocked[job['id']] = why
    return blocked
