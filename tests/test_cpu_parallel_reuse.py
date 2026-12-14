"""Exercise the actual native CV/loky/read-through boundary with tiny fits."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from full_runs.tools import cpu_job_runtime as runtime, fixed_six_stacking as fast
from omiclass.train import cv_engine, execution as ex


class RecordingForest(RandomForestClassifier):
    def fit(self, X, y, **kwargs):
        path = Path(os.environ['OMICLASS_TEST_FITS']) / f'{os.getpid()}-{time.time_ns()}.json'
        path.write_text(json.dumps(dict(pid=os.getpid(), rows=len(X))))
        return super().fit(X, y, **kwargs)


class ParallelReuseTests(unittest.TestCase):
    def test_native_cv_cold_and_checkpoint_reuse_with_two_loky_workers(self):
        from joblib.externals.cloudpickle import dumps
        with tempfile.TemporaryDirectory(prefix='native-cv-reuse-test-') as temporary:
            root = Path(temporary)
            fits = root / 'fits'
            fits.mkdir()
            values = np.random.RandomState(11).normal(size=(40, 8))
            X = pd.DataFrame(values, index=[f'p{i}' for i in range(40)])
            y = pd.Series([0, 1] * 20, index=X.index)
            original_environment = os.environ.copy()
            results = []
            try:
                os.environ['OMICLASS_TEST_FITS'] = str(fits)
                for reuse in (False, True):
                    output = root / ('warm' if reuse else 'cold')
                    (output / 'attempt_0001').mkdir(parents=True)
                    arrivals = output / 'arrivals'
                    arrivals.mkdir()
                    os.environ.update(OMICLASS_CHECKPOINT_ROOT=str(output / 'cp'),
                                      OMICLASS_CACHE_ROOT=str(output / 'cache'))
                    with runtime.job_runtime(output, scratch_root=root, minimum_free_bytes=1):
                        original_obtain = ex.Store.obtain
                        with fast.read_through(checkpoint_sources=[root / 'cold/cp'] if reuse else []) as hits:
                            # This exact native method used to pull JobLog.RLock
                            # into cloudpickle through its global emitter.
                            dumps(original_obtain)
                            self.assertIs(ex.emit, runtime.emit)
                            base = cv_engine.Store

                            class AuditedStore(base):
                                def compute(self, payload, calculate):
                                    (arrivals / str(os.getpid())).touch()
                                    until = time.monotonic() + 20
                                    while len(list(arrivals.iterdir())) < 2:
                                        if time.monotonic() > until:
                                            raise AssertionError('Two distinct loky workers did not arrive')
                                        time.sleep(.01)
                                    result = super().compute(payload, calculate)
                                    pred, probability, metric, recipe = result
                                    return pred, probability, dict(metric, worker_pid=os.getpid()), recipe

                            cv_engine.Store = AuditedStore
                            try:
                                cv = cv_engine.nested_oof_cv(
                                    model_builder=lambda: RecordingForest(n_estimators=3, n_jobs=1, random_state=11),
                                    X=X, y=y, outer_splits=2, seed=11, tune_space={}, tune_iter=0,
                                    tune_scoring='f1_macro', tune_inner_cv=2, n_jobs=2, feature_cfg=None,
                                    eval_calibrated_in_cv=False, calib_method='sigmoid', calib_cv=2)
                            finally:
                                cv_engine.Store = base
                            self.assertEqual(len({m['worker_pid'] for m in cv.per_fold_metrics}), 2)
                            results.append(cv.oof_proba)
                    self.assertEqual(len(list(fits.iterdir())), 2)
                    if reuse:
                        summary = json.loads((output / 'attempt_0001/progress_summary.json').read_text())
                        self.assertEqual(summary['saved_work_loaded']['outer-folds:exact'], 2)
                np.testing.assert_array_equal(results[0], results[1])
            finally:
                os.environ.clear()
                os.environ.update(original_environment)


if __name__ == '__main__':
    unittest.main()
