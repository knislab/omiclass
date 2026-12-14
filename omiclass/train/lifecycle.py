"""Certification and release eligibility, never deletion or lock manipulation."""
import json
from pathlib import Path
import joblib
import numpy as np
from omiclass.utils.artifacts import checksum


def certify_export(path, X, live=None):
    """Load and use the actual export; compare with its live fitted model."""
    from omiclass.eval.prediction import match_features, predict_estimator, canonical_classes
    loaded=joblib.load(path)
    probe=X.iloc[:min(3,len(X))]
    pred,p=predict_estimator(loaded,match_features(probe,loaded))
    delta=None
    if live is not None:
        expected,q=predict_estimator(live,match_features(probe,live))
        np.testing.assert_array_equal(pred,expected)
        if p is not None:
            np.testing.assert_array_equal(canonical_classes(loaded),canonical_classes(live))
            np.testing.assert_allclose(p,q,rtol=0,atol=1e-12)
            delta=float(np.max(np.abs(p-q)))
    return dict(path=str(Path(path).resolve()),sha256=checksum(path),loaded=True,predicted=True,
        sample_ids=probe.index.tolist(),classes=canonical_classes(loaded).tolist(),
        max_probability_difference=delta,refitted=False,required_features=required_features(loaded))


def required_features(model):
    """Actual inference inputs, including calibration children and passthrough."""
    from omiclass.train.preprocessing import TrainingPreprocessor
    from omiclass.train.scoped import PartitionClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline
    if isinstance(model,TrainingPreprocessor):
        return list(model.feature_names_in_ if model.reference else
                    model.cptac_columns_ if model.cptac else model.selected_features_)
    if isinstance(model,PartitionClassifier):
        return required_features(model.preprocessor_) if model.preprocessor_ is not None else list(model.selected_features_)
    if isinstance(model,CalibratedClassifierCV):
        return list(dict.fromkeys(g for member in model.calibrated_classifiers_ for g in required_features(member.estimator)))
    if isinstance(model,Pipeline):
        return required_features(model.steps[0][1])
    if getattr(model,'_stack_schema_version_',None)==1:
        genes=[g for _,base in model.estimators for g in required_features(base)]
        if model.passthrough:
            prep=getattr(model,'passthrough_preprocessor_',None)
            genes+=required_features(prep) if prep is not None else list(model._passthrough_features_in_)
        return list(dict.fromkeys(genes))
    values=getattr(model,'feature_names_in_',None)
    if values is not None:return list(values)
    transform=getattr(model,'transform',None)
    if transform is not None and hasattr(transform,'feature_names_in_'):return list(transform.feature_names_in_)
    return []


def release_eligibility(seed_status, receipts):
    """Require verified whole-seed completion AND successful exported-model use.

    This does not supersede live-worker or manifest pins and does not delete.
    Old resumes without the new certificates stay ineligible by default.
    """
    if not (seed_status.get('entire_seed_complete') and seed_status.get('artifacts_fully_reverified')
            and seed_status.get('shared_inputs_verified') and not seed_status.get('runner_errors')):
        return dict(eligible=False,reason='Seed is not fully verified complete',release=[])
    if set(receipts)!=set(seed_status['completed_configurations']):
        return dict(eligible=False,reason='Configuration receipt coverage differs',release=[])
    releases=[];keep=[];runtime_handles={};final_handles={}
    for key,receipt in receipts.items():
        from full_runs._shared.verification import verify_receipt
        valid,reason=verify_receipt(receipt,receipt.get('fingerprint'),hash_files=True)
        if not valid:
            return dict(eligible=False,reason='Completion receipt no longer verifies: '+str(reason),release=[])
        attempt=Path(receipt['attempt']);result=json.loads((attempt/'worker_result.json').read_text())
        run=Path(result['out_dir']);certificate=run/'export_verification.json'
        if not certificate.is_file():
            return dict(eligible=False,reason='Export load/use certificate absent: '+key,release=[])
        cert=json.loads(certificate.read_text())
        spec=json.loads((run/('foundation.json' if (run/'foundation.json').exists() else 'classification.json')).read_text())
        if set(cert)!=set(spec['models']):
            return dict(eligible=False,reason='Export certificate candidate coverage differs: '+key,release=[])
        for name,row in cert.items():
            path=run/spec['models'][name]
            if not (row['loaded'] and row['predicted'] and row['sample_ids'] and
                    row['sha256']==checksum(path) and row['max_probability_difference'] is not None and
                    row['max_probability_difference']<=1e-12):
                return dict(eligible=False,reason='Export verification failed: '+key+'/'+name,release=[])
        releases.append(str(attempt.parent/'checkpoints_v2'));keep.append(str(run))
        for filename,group in [('artifact_dependencies.json',runtime_handles),
                               ('final_artifact_dependencies.json',final_handles)]:
            pin=attempt/filename
            if pin.is_file():group.update(json.loads(pin.read_text())['dependencies'])
    candidates=[h for p,h in runtime_handles.items() if p not in final_handles and '/fsva-references/' in p]
    return dict(eligible=True,release=releases,keep=keep,deletes_performed=False,
        candidate_reference_objects=candidates,global_pin_check_required=True,
        condition='Eligibility only: no live workers or manifest readers may pin these paths. '
                  'Keep final models, inference references, paper provenance and all stable locks. '
                  'Candidate reference objects require a whole-store pin check; release their fit-key '
                  'indices and correction indices together. Other seeds may still consume them.')
