"""Corrected TCGA-first BRCA contracts; no training or encoder extraction.

The preceding SCAN-B-first contracts are archived with their development files.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

HOME = Path(__file__).resolve().parents[1]
REPO = HOME.parent
sys.path.insert(0, str(HOME))
sys.path.insert(1, str(REPO))
sys.path.insert(2, str(REPO / 'data/_new_dataset_preparation'))

from _shared.catalogue import build_plan, registry, validate_schema
from _shared.compatibility import availability
from _shared import runner


def star(path, counts):
    pd.DataFrame(dict(gene_id=['ENSG00000000001.1', 'ENSG00000000002.2'],
        unstranded=counts, tpm_unstranded=[400000, 600000])).to_csv(path, sep='\t', index=False)


def test_primary_selection_preserves_verified_existing_but_never_picks_first_ambiguous(tmp_path):
    choose_primary=pytest.importorskip('prepare_brca_scanb').choose_primary
    a, b = tmp_path/'a.tsv', tmp_path/'b.tsv'
    star(a, [3, 6]); star(b, [4, 7])
    options = [dict(path=str(a)), dict(path=str(b))]
    previous = pd.Series([4, 7], index=['ENSG00000000001', 'ENSG00000000002'])
    chosen, why = choose_primary(options, previous)
    assert chosen == options[1] and 'verified' in why
    assert choose_primary(options)[0] is None
    star(a, [4, 7])
    assert choose_primary(options, previous)[0] is None  # Two equal candidates remain ambiguous.
    assert choose_primary([])[0] is None


def test_only_primary_rna_aliquots_enter_candidates(tmp_path):
    primary_candidates=pytest.importorskip('prepare_brca_scanb').primary_candidates
    records = []
    for number, sample_type in enumerate(['01', '11', '06']):
        folder = tmp_path/str(number); folder.mkdir()
        path = folder/'x.star_gene_counts.tsv'; star(path, [3, 6])
        records.append(dict(file_id=str(number), file_name=path.name, md5sum='unused',
            associated_entities=[dict(entity_submitter_id='TCGA-AA-0001-'+sample_type+'A-11R-ABCD-07')]))
    selected = primary_candidates(records, tmp_path, ['TCGA-AA-0001'])
    assert len(selected['TCGA-AA-0001']) == 1
    assert selected['TCGA-AA-0001'][0]['plate'] == 'ABCD'
    assert '-01A-' in selected['TCGA-AA-0001'][0]['aliquot']


def test_gdc_counts_cannot_be_fabricated_from_normalized_values(tmp_path):
    read_star=pytest.importorskip('prepare_brca_scanb').read_star
    path = tmp_path/'bad.tsv'; star(path, [0.5, 4])
    with pytest.raises(ValueError, match='Invalid counts'):
        read_star(path)


def test_bulkformer_tpm_is_logged_once_without_count_normalization(monkeypatch):
    from omiclass.foundation.extraction import continuous_input
    from omiclass.features import bulkformer
    from omiclass.config.schema import FoundationCfg
    from omiclass.errors.errors import DataError
    def forbidden(*args, **kwargs):
        pytest.fail('TPM was routed through a count normalizer')
    monkeypatch.setattr(bulkformer, 'normalize_counts_to_log_tpm', forbidden)
    cfg = SimpleNamespace(foundation=FoundationCfg(enabled=True, model='bulkformer', input_scale='tpm'))
    tpm = pd.DataFrame([[0., 12.], [50., 100.]], index=['g1','g2'], columns=['train','test'])
    pd.testing.assert_frame_equal(continuous_input(tpm, cfg), np.log1p(tpm))
    with pytest.raises(ValueError):
        FoundationCfg(enabled=True, model='cellfm_1view', input_scale='tpm')
    with pytest.raises(DataError):
        continuous_input(tpm.assign(test=[-1., 2.]), cfg)


def test_bulkformer_counts_route_is_unchanged(monkeypatch):
    from omiclass.foundation.extraction import continuous_input
    from omiclass.features import bulkformer
    values = pd.DataFrame([[20., 40.], [80., 60.]], index=['g1','g2'])
    monkeypatch.setattr(bulkformer, 'load_bulkformer_gene_lengths', lambda _: {'g1':1000., 'g2':2000.})
    cfg = SimpleNamespace(foundation=SimpleNamespace(model='bulkformer', input_scale='counts'),
                          bulkformer=SimpleNamespace(gene_lengths_path='unused'))
    expected = bulkformer.normalize_counts_to_log_tpm(values, {'g1':1000., 'g2':2000.})
    pd.testing.assert_frame_equal(continuous_input(values, cfg), expected)


@pytest.mark.parametrize('key', ['brca/internal', 'brca/apollo'])
def test_brca_active_scope_namespaces_and_explicit_model_blockers(key):
    plan = build_plan(key, 11, 16)
    task = plan['definition']
    assert task['training_cohort'] == 'brca_tcga_primary_v1'
    assert '/results/tcga_primary_v2/seed_11' in plan['seed_root']
    assert '/results/tcga_primary_v2/custom/seed_11' in build_plan(key, 11, 16, run_tag='custom')['seed_root']
    blocked, _ = availability(plan)
    for job in plan['jobs']:
        cfg = validate_schema(job)
        if key == 'brca/scanb' and job.get('model','').startswith('cellfm'):
            assert job['id'] in blocked and job['blocked_reason']
        elif job['condition'] != 'fsva_exact':
            assert job['id'] not in blocked
        if job['lane'] == 'cpu':
            assert not job['kwargs']['raw_count'] and not cfg.runtime.log_transform
            assert job['kwargs']['run_batch'] == (job['condition'] != 'none')
            if job['kwargs']['run_de']:
                assert str(cfg.de.training_counts_path) == task['de_training_counts']
        if job.get('model') in ['bulkformer', 'bulkrnabert']:
            assert cfg.foundation.input_scale == 'tpm'
        elif job.get('model','').startswith('cellfm'):
            assert cfg.foundation.input_scale == 'counts'
        if job['condition'] == 'limma':
            assert cfg.batch_correction.batch_column == 'cohort'
            assert cfg.batch_correction.design_columns == []
            if job['lane'] == 'gpu':
                assert cfg.foundation.allow_transductive_correction


def test_scanb_first_tcga_external_task_is_retired_before_any_launch(monkeypatch, capsys):
    assert 'brca/tcga' not in registry()[0]['tasks']
    monkeypatch.setattr(runner, 'launch', lambda *a: pytest.fail('Retired task launched'))
    assert runner.main('brca/tcga', 'cpu', ['--seed','11','--n-jobs','1']) == 1
    assert 'retired' in capsys.readouterr().err


def test_missing_raw_training_counts_block_de_without_disabling_expression_models(tmp_path):
    from _shared.compatibility import _new_task_blockers
    plan = build_plan('brca/apollo',11,1)
    plan['definition']['de_training_counts'] = str(tmp_path/'missing_counts.csv')
    blocked = _new_task_blockers(plan)
    assert 'de__none' in blocked and 'de__limma' in blocked
    assert 'expression__none' not in blocked


def test_blocked_scanb_cellfm_never_declares_normalized_expression_as_counts():
    plan = build_plan('brca/scanb',11,1)
    assert plan['mode']=='prediction_only'
    for job in plan['jobs']:
        if job['source_job'].get('model','').startswith('cellfm'):
            assert job['status']=='incompatible'
            assert job['source_job']['kwargs']['foundation']['input_scale']=='counts'


@pytest.mark.parametrize('key', ['brca/internal', 'brca/apollo', 'brca/scanb'])
@pytest.mark.parametrize('lane', ['cpu', 'gpu'])
def test_brca_entrypoint_dry_run_cannot_prepare_or_train(monkeypatch, capsys, key, lane):
    from _shared import inputs
    def forbidden(*args, **kwargs):
        pytest.fail('Dry-run attempted preparation or training')
    monkeypatch.setattr(runner, 'launch', forbidden)
    monkeypatch.setattr(inputs, 'prepare_shared', forbidden)
    assert runner.main(key, lane, ['--seed','11','--n-jobs','16','--dry-run','--validate-schema']) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview['schema_validation'] == 'passed'
    if key=='brca/scanb':
        assert preview['mode']=='prediction_only'
        assert preview['base_fits']==preview['searches']==0
        return
    assert '/results/tcga_primary_v2/' in preview['seed_root']
    expected = (2 if key.endswith('/internal') else 6) if lane == 'cpu' else (20 if key.endswith('/internal') else 24 if key.endswith('/scanb') else 40)
    assert preview['runnable_training_api_calls'] == expected


def test_canonical_patients_labels_and_seeded_internal_split():
    from omiclass.utils.splits import holdout_split
    path=REPO/'data/brca_tcga_primary_v1/processed/metadata.csv'
    if not path.is_file():pytest.skip('Authorized BRCA source data not installed')
    canonical = pd.read_csv(path, index_col=0, dtype=str)
    assert len(canonical) == canonical.patient_id.nunique() == 816
    a = build_plan('brca/internal', 11, 16)
    b = build_plan('brca/internal', 80, 1)
    assert a['definition']['split'] == b['definition']['split'] == dict(kind='native', holdout=None)
    observed = []
    for key in ['brca/apollo']:
        task = build_plan(key, 11, 16)['definition']
        meta = pd.read_csv(task['metadata'], index_col=0, dtype=str)
        split = json.loads(Path(task['split']['source']).read_text())
        train = meta.loc[split['train_index']]
        assert train.original_sample_id.tolist() == canonical.index.tolist()
        assert train.label.tolist() == canonical.label.tolist()
        assert set(train.patient_id).isdisjoint(meta.loc[split['test_index'], 'patient_id'])
        observed.append(train[['label','patient_id','original_sample_id']])
    assert len(observed)==1
    *_, split = holdout_split(pd.DataFrame(index=canonical.index), canonical.label,
                              random_state=11, method='stratified', train_ratio=.8)
    assert (len(split['train_index']), len(split['test_index'])) == (652,164)
    assert set(split['train_index']).isdisjoint(split['test_index'])
    *_, other = holdout_split(pd.DataFrame(index=canonical.index), canonical.label,
                              random_state=80, method='stratified', train_ratio=.8)
    assert other['test_index'] != split['test_index']


def test_transductive_correction_never_receives_outcome_labels(tmp_path, monkeypatch):
    from omiclass.foundation.extraction import correct_input
    from omiclass.config.schema import Config
    seen = []
    class LimmaSpy:
        def run_limma(self, *, expr_df, meta_df, output_dir, out_csv, **kwargs):
            seen.append(meta_df.copy())
            expr_df.to_csv(output_dir/out_csv)
    monkeypatch.setitem(sys.modules, 'omiclass.batch.limma_runner', SimpleNamespace(LimmaRunner=LimmaSpy))
    cfg = Config(project=dict(cluster_column='label', meta_path=tmp_path/'meta.csv'),
        batch_correction=dict(algorithm='limma', batch_column='cohort', method=['batch'], design_columns=[]),
        foundation=dict(enabled=True, model='bulkformer', input_scale='tpm', correction='limma',
                        allow_transductive_correction=True))
    frame = pd.DataFrame([[1.,2.],[3.,4.]], index=['g1','g2'], columns=['train','external'])
    meta = pd.DataFrame(dict(cohort=['scanb','tcga'], label=['LumA','Basal']), index=frame.columns)
    (tmp_path/'first').mkdir()
    (tmp_path/'second').mkdir()
    first = correct_input(frame, cfg, tmp_path/'first', meta)
    meta.loc['external','label'] = 'Her2'
    second = correct_input(frame, cfg, tmp_path/'second', meta)
    pd.testing.assert_frame_equal(first, second)
    assert all(x.columns.tolist() == ['cohort'] for x in seen)
