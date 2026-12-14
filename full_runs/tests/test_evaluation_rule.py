"""Regression checks for evaluation scope, real correction designs and input scales."""
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))

from _shared.catalogue import build_plan, registry, remap, validate_schema
from _shared import references
from _shared.common import atomic


@pytest.mark.parametrize('key', list(registry()[0]['tasks']))
def test_evaluation_rule_and_external_correction_metadata(key):
    plan = build_plan(key, 11, 16)
    if plan.get('mode')=='prediction_only':
        assert len(plan['jobs'])==332 and all(not j['training'] for j in plan['jobs'])
        return
    internal = key.endswith('/internal')
    assert len(plan['expected']['cpu']) == (2 if internal else 6)
    assert len(plan['expected']['gpu']) == (20 if internal else 40)
    if internal:
        assert all(job['condition'] == 'none' for job in plan['jobs'])
        return
    task = plan['definition']
    corrected = next(job for job in plan['jobs'] if job['id'] == 'expression__limma')
    bc = corrected['kwargs']['batch_correction']
    assert bc['batch_column'] != task['label']
    assert task['label'] not in bc['design_columns']
    meta = pd.read_csv(task['metadata'], index_col=0, dtype=str)
    columns = [bc['batch_column']] + bc['design_columns']
    assert not meta[columns].isna().any().any()
    assert meta[bc['batch_column']].nunique() >= 2
    if 'input_units' in task:
        assert bc['batch_column'] == 'cohort'
        assert bc['method'] == ['batch']
        assert bc['design_columns'] == []
        split = json.loads(Path(task['split']['source']).read_text())
        assert set(meta.loc[split['train_index'], 'cohort']).isdisjoint(
            meta.loc[split['test_index'], 'cohort'])


@pytest.mark.parametrize('key', ['brca/apollo', 'ucec/cptac', 'heart/gse116250'])
def test_normalized_external_corrections_remain_enabled(key):
    plan = build_plan(key, 11, 16)
    for job in plan['jobs']:
        if job['lane'] != 'cpu':
            continue
        if job['kwargs']['run_de']:
            if plan['definition'].get('de_training_counts'):
                assert job['kwargs']['de']['training_counts_path'] == plan['definition']['de_training_counts']
                assert not job.get('blocked_reason')
            else:
                assert job['blocked_reason']
                continue
        assert job['kwargs']['raw_count'] is False
        assert job['kwargs']['runtime']['log_transform'] is False
        assert job['kwargs']['run_batch'] == (job['condition'] != 'none')
        if job['condition'] in references.REFERENCE_METHODS:
            assert job['normalization_input_scale'] == 'log1p_tpm'


@pytest.mark.parametrize('method', references.REFERENCE_METHODS)
def test_reference_preparation_preserves_logged_input(tmp_path, monkeypatch, method):
    plan = build_plan('brca/apollo', 11, 16)
    plan = remap(plan, {plan['seed_root']: str(tmp_path / 'seed_11')})
    job = next(job for job in plan['jobs'] if job['condition'] == method)
    shared = Path(plan['shared'])
    shared.mkdir(parents=True)
    frame = pd.DataFrame([[0.0, 0.5, 1.25], [2.0, 3.0, 4.5]],
                         index=['g1', 'g2'], columns=['a', 'b', 'c'])
    frame.to_csv(shared / 'expression.csv')
    atomic(shared / 'split.json', dict(train_index=['a', 'b'], test_index=['c']))
    from omiclass.data.processor import DataProcessor
    def forbidden(*args, **kwargs):
        pytest.fail('Declared log1p(TPM) was normalized again')
    monkeypatch.setattr(DataProcessor, 'normalize_raw_counts', forbidden)
    references.prepare_input(plan, job, validate_schema(job))
    pd.testing.assert_frame_equal(pd.read_csv(job['expression'], index_col=0), frame)
    provenance = json.loads(Path(job['expression']).with_name('provenance.json').read_text())
    assert provenance['reference_fitted_during_preparation'] is False
    assert provenance['source_counts'] is None
    assert Path(job['kwargs']['batch_correction']['training_samples_path']).read_text().splitlines() == ['a', 'b']
