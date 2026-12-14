#!/usr/bin/env python3
"""Read-only completed AML verification: checksums, populations and frozen predictions.

No fits/searches, no model writes. Only an explicitly new audit report is saved.
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise ValueError('Preserve the previous report; choose a new report path')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    started = time.monotonic()
    base = ROOT/'stacking_fast_runs/aml_internal_seed11_expression_fixed_six_v1_lockfix'
    attempt = base/'attempt_0001'
    result = json.loads((base/'migration_result.json').read_text())
    worker = json.loads((attempt/'worker_result.json').read_text())
    if result['status'] != 'complete' or worker['status'] != 'complete':
        raise ValueError('AML replacement did not certify completion')
    if result['certified_artifacts'] != worker['certified_artifacts']:
        raise ValueError('Migration/worker artifact certificates differ')
    mismatches = []
    operational = []
    for name, expected in worker['certified_artifacts'].items():
        path = (attempt/name).resolve()
        if not path.is_relative_to(attempt) or digest(path) != expected:
            (operational if name == 'progress_summary.json' else mismatches).append(name)
    if mismatches:
        raise ValueError('Scientific artifact checksums differ: '+str(mismatches))
    if operational:
        terminal = json.loads((attempt/'progress_summary.json').read_text())
        if terminal != result['operational_summary'] or terminal['counts'].get('job_complete') != 1:
            raise ValueError('Final operational summary is not bound to successful migration completion')
    run = Path(worker['out_dir'])
    if not run.resolve().is_relative_to(attempt):
        raise ValueError('Completed run escapes its isolated attempt')
    request = json.loads((attempt/'request.json').read_text())
    split = json.loads((run/'split.json').read_text())
    original = json.loads((ROOT/'full_runs/aml/internal/results/seed_11/shared/split.json').read_text())
    if split != original or set(split['train_index']) & set(split['test_index']):
        raise ValueError('AML split differs or leaks holdout membership')
    import numpy as np
    import pandas as pd
    import joblib
    import yaml
    from omiclass.config.schema import Config
    from omiclass.data.processor import DataProcessor
    from omiclass.eval.prediction import predict_estimator, match_features
    from omiclass.train.execution import cap_cached_resources
    from sklearn.metrics import accuracy_score, f1_score
    cfg = Config(**yaml.safe_load((run/'config.freeze.yaml').read_text()))
    spec = json.loads((run/'classification.json').read_text())
    selection = json.loads((run/'selection.json').read_text())
    board = pd.read_csv(run/'leaderboard.csv')
    metrics = pd.read_csv(run/'test_metrics.csv').set_index('model')
    expected_models = set(worker['verification']['models'])
    if len(expected_models) != 7 or set(spec['models']) != expected_models or set(board.model) != expected_models:
        raise ValueError('AML candidate suite is incomplete')
    winner = board.sort_values(['selection_score_mean', 'model'], ascending=[False, True]).iloc[0].model
    if not (winner == spec['selected_model'] == selection['selected_model'] == 'stacked_ensemble'
            and selection['source'] == 'training_outer_cv' and selection['holdout_used'] is False
            and board.status.eq('ok').all()):
        raise ValueError('Training-only winner provenance differs')
    oof = pd.read_csv(run/'oof_predictions.csv')
    for name, frame in oof.groupby('model', sort=False):
        if frame.sample_id.tolist() != split['train_index']:
            raise ValueError('OOF row membership/order differs: '+name)
        p = frame[['probability_0','probability_1']].to_numpy()
        # Native XGBoost outputs are float32; use the production probability tolerance.
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6):
            raise ValueError('Invalid OOF probabilities: '+name)
    if set(oof.model) != expected_models:
        raise ValueError('Missing OOF model')
    if set(metrics.index) != expected_models or not metrics.n_test.eq(119).all():
        raise ValueError('Holdout coverage differs')
    fit_calls = []
    inference_class_encoder_calls = []
    def tripwire(frame, event, arg):
        if event == 'call' and frame.f_code.co_name in {'fit', 'fit_transform', 'fit_resample'}:
            obj = frame.f_locals.get('self')
            module = type(obj).__module__ if obj is not None else frame.f_globals.get('__name__', '')
            # sklearn calibration predicts using a temporary class-label encoder.
            # This uses the already fitted [0,1] classes, never patient outcomes.
            if module == 'sklearn.preprocessing._label' and type(obj).__name__ == 'LabelEncoder':
                np.testing.assert_array_equal(frame.f_locals['y'], [0,1])
                inference_class_encoder_calls.append(1)
                return
            if module.startswith(('sklearn', 'skopt', 'omiclass', 'xgboost', 'lightgbm')):
                fit_calls.append(module)
                raise AssertionError('Fitting is forbidden in AML result verification')
    previous = sys.getprofile()
    sys.setprofile(tripwire)
    checks = []
    try:
        processor = DataProcessor(cfg)
        counts = processor.load_expression_and_genes(Path(request['job']['expression'])).X
        lengths = joblib.load(run/'preprocessing/raw_count_gene_lengths.joblib')
        values = processor.normalize_raw_counts(counts.loc[:,split['test_index']], gene_lengths=lengths).T
        del counts
        # Bound restored estimators to one CPU; prediction arithmetic/settings stay fixed.
        import tempfile
        with tempfile.TemporaryDirectory(prefix='omiclass-aml-verification-') as temporary:
            allocation = Path(temporary)/'allocation.json'
            allocation.write_text('{"jobs":1}')
            old = os.environ.get('OMICLASS_ALLOCATION_FILE')
            os.environ['OMICLASS_ALLOCATION_FILE'] = str(allocation)
            try:
                for name, relative in spec['models'].items():
                    model = cap_cached_resources(joblib.load(run/relative))
                    inputs = match_features(values, model)
                    pred = np.asarray(model.predict(inputs))
                    p = np.asarray(model.predict_proba(inputs))
                    np.testing.assert_array_equal(model.classes_, [0, 1])
                    reference = pd.read_csv(run/'pdf_plots/base_files/classification/curves'/(name+'.csv'))
                    q = reference[['proba__0','proba__1']].to_numpy()
                    # Reconstruct the CSV's original float32 values before comparison.
                    # Float64 native outputs retain the ordinary 1e-12 parity bound.
                    np.testing.assert_allclose(p, q.astype(p.dtype), rtol=0, atol=1e-12)
                    truth = reference.y_true.to_numpy()
                    accuracy = float(accuracy_score(truth, pred))
                    macro_f1 = float(f1_score(truth, pred, average='macro'))
                    np.testing.assert_allclose([accuracy, macro_f1],
                        metrics.loc[name,['accuracy','f1_macro']].to_numpy(dtype=float), rtol=0, atol=1e-12)
                    checks.append(dict(model=name, loaded=True, predicted=119,
                        classes=list(map(int, model.classes_)), max_probability_difference=float(np.max(np.abs(p-q))),
                        probability_dtype=str(p.dtype),
                        max_difference_after_CSV_dtype_roundtrip=float(np.max(np.abs(p-q.astype(p.dtype)))),
                        accuracy=accuracy, f1_macro=macro_f1))
                    del model
                    gc.collect()
            finally:
                if old is None:
                    os.environ.pop('OMICLASS_ALLOCATION_FILE', None)
                else:
                    os.environ['OMICLASS_ALLOCATION_FILE'] = old
    finally:
        sys.setprofile(previous)
    monitor = json.loads((ROOT/'stacking_optimization_audit/aml_seed11_expression_disk_measurement_lockfix/summary.json').read_text())
    if monitor['returncode'] != 0 or monitor['status'] != 'complete':
        raise ValueError('Monitored replacement did not exit successfully')
    report = dict(status='verified_complete', verified_at_utc=datetime.now(timezone.utc).isoformat(),
        run=str(run), worker_result_sha256=digest(attempt/'worker_result.json'),
        migration_result_sha256=digest(base/'migration_result.json'),
        checked_certificate_entries=len(worker['certified_artifacts']),
        scientific_checksum_mismatches=mismatches, operational_certificate_changes=operational,
        operational_change_explanation='Original worker certificate predates the final job_complete logging update; '
            'terminal progress summary exactly matches migration_result.operational_summary. Production certificate is preserved.',
        train_patients=len(split['train_index']), holdout_patients=len(split['test_index']),
        oof_rows=len(oof), selected_model=winner,
        selected_outer_cv=board.loc[board.model.eq(winner),['f1_macro_mean','accuracy_mean']].iloc[0].to_dict(),
        model_checks=checks, fit_calls=len(fit_calls), searches=0,
        inference_class_encoder_calls=len(inference_class_encoder_calls),
        class_encoder_scope='Temporary sklearn calibration encoding of fitted classes [0,1]; no patient labels or model fitting',
        elapsed_seconds=time.monotonic()-started, replacement_returncode=monitor['returncode'],
        completed_at_utc=monitor['finished_at'], production_files_changed=False,
        retirement_ready_for_old_AML_saved_work=True,
        method='fixed-six-honest-native-v1; original family-selecting stack remains a distinct paused attempt')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
