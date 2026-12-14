"""Operational tests only: spawn workers and write tiny fixtures; never fit."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from full_runs.tools import cpu_job_runtime as runtime


def worker_probe(number, array):
    import warnings
    from omiclass.train import execution as ex
    from full_runs.tools import cpu_job_runtime as child_runtime
    assert ex.emit is child_runtime.emit
    assert child_runtime._installed_pid == os.getpid()
    for _ in range(20003):
        ex.emit('stage_end', stage='model_fit')
    ex.emit('compatible_saved_work_loaded', namespace='outer-folds', verified_manifest=True)
    warnings.warn('worker warning ' + str(number))
    os.write(1, b'worker-output\n' * 1000)
    with tempfile.NamedTemporaryFile(delete=False) as f:
        return dict(path=f.name, tempdir=tempfile.gettempdir(), joblib=os.environ['JOBLIB_TEMP_FOLDER'],
                    memmap=str(array.filename), identity=ex.source_identity(),
                    pid=os.getpid(), progress_enabled='OMICLASS_PROGRESS_FILE' in os.environ)


def budget_worker(number):
    from omiclass.train import execution as ex
    for i in range(1100):
        ex.emit('stage_end', stage='candidate', message=str(number) + 'm' * 4000)
    for i in range(130):
        ex.emit('warning', message=f'{number}-{i}' + 'w' * 4000)
    for _ in range(20):
        os.write(1, b'x' * 65536)


class CpuRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cpu-runtime-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / 'isolated'
        (self.output / 'attempt_0001').mkdir(parents=True)

    def summary(self):
        return json.loads((self.output / 'attempt_0001/progress_summary.json').read_text())

    def test_fresh_workers_inherit_policy_aggregate_and_clean_after_exit(self):
        from joblib import Parallel, delayed
        from omiclass.train import execution as ex
        identity = ex.source_identity()
        before = os.environ.copy()
        import numpy as np
        with runtime.job_runtime(self.output, scratch_root=self.root, minimum_free_bytes=1):
            values = np.arange(300000, dtype=float)
            results = Parallel(n_jobs=2, backend='loky')(delayed(worker_probe)(i, values) for i in range(2))
            scratch = Path(os.environ['TMPDIR'])
            self.assertTrue(scratch.is_dir())
            for result in results:
                self.assertEqual(Path(result['tempdir']), scratch)
                self.assertTrue(Path(result['path']).is_relative_to(scratch))
                self.assertTrue(Path(result['joblib']).is_relative_to(scratch))
                self.assertTrue(Path(result['memmap']).is_relative_to(scratch))
                self.assertEqual(result['identity'], identity)
                self.assertFalse(result['progress_enabled'])
            self.assertEqual(ex.source_identity(), identity)
        self.assertFalse(scratch.exists())
        self.assertEqual(os.environ, before)
        summary = self.summary()
        self.assertEqual(summary['counts']['stage_end:model_fit'], 40006)
        self.assertEqual(summary['saved_work_loaded']['outer-folds:verified'], 2)
        self.assertEqual(summary['counts']['warning'], 2)
        self.assertTrue(json.loads((self.output / 'runtime_policy.json').read_text())['cleaned'])

    def test_one_total_budget_includes_native_stdout_and_diagnostics(self):
        with runtime.job_runtime(self.output, scratch_root=self.root, minimum_free_bytes=1) as writer:
            # FD writes exercise capture used by C libraries and descendants.
            for _ in range(40):
                os.write(1, b'x' * 65536)
            for i in range(1700):
                writer.emit('stage_end', stage='candidate', message='m' * 4000)
            for i in range(260):
                writer.emit('warning', message=str(i) + 'w' * 4000)
            writer.emit('error', message='error after diagnostic budget is full')
        files = self.output / 'attempt_0001'
        total = sum((files / name).stat().st_size for name in runtime.LIMITS if (files / name).exists())
        self.assertLessEqual(total, runtime.LOG_CAP_BYTES)
        self.assertGreater(self.summary()['dropped_log_records'], 0)
        self.assertEqual(self.summary()['latest_milestone']['event'], 'job_complete')
        self.assertEqual(self.summary()['last_error']['message'], 'error after diagnostic budget is full')

    def test_exception_keeps_error_and_cleans_local_directory(self):
        with self.assertRaisesRegex(RuntimeError, 'intentional test'):
            with runtime.job_runtime(self.output, scratch_root=self.root, minimum_free_bytes=1):
                scratch = Path(os.environ['TMPDIR'])
                raise RuntimeError('intentional test')
        self.assertFalse(scratch.exists())
        self.assertIn('intentional test', (self.output / 'attempt_0001/diagnostics.jsonl').read_text())

    def test_concurrent_workers_share_one_budget(self):
        from joblib import Parallel, delayed
        with runtime.job_runtime(self.output, scratch_root=self.root, minimum_free_bytes=1):
            Parallel(n_jobs=2, backend='loky')(delayed(budget_worker)(i) for i in range(2))
        files = self.output / 'attempt_0001'
        total = sum((files / name).stat().st_size for name in runtime.LIMITS if (files / name).exists())
        self.assertLessEqual(total, runtime.LOG_CAP_BYTES)
        self.assertEqual(self.summary()['counts']['stage_end:candidate'], 2200)
        self.assertEqual(self.summary()['counts']['warning'], 260)
        self.assertGreater(self.summary()['dropped_log_records'], 0)

    def test_low_space_rejected_before_scratch_creation(self):
        before = list(self.root.iterdir())
        with patch.object(runtime.shutil, 'disk_usage', return_value=type('Usage', (), {'free': 1})()):
            with self.assertRaisesRegex(ValueError, 'Insufficient local scratch'):
                with runtime.job_runtime(self.output, scratch_root=self.root):
                    self.fail('must not start')
        self.assertEqual(list(self.root.iterdir()), before)

    def test_network_and_memory_filesystems_rejected(self):
        for filesystem in ('nfs4', 'tmpfs', 'lustre'):
            with patch.object(Path, 'read_text', return_value=f'1 0 0:1 / / rw - {filesystem} none rw\n'):
                with self.assertRaisesRegex(ValueError, 'node-local disk'):
                    runtime.scratch_info(self.root, 1)

    def test_python_and_r_temporary_environment_is_local(self):
        with runtime.job_runtime(self.output, scratch_root=self.root, minimum_free_bytes=1):
            expected = os.environ['TMPDIR']
            command = 'import os,tempfile; print(tempfile.gettempdir()); print(os.environ["TEMP"]); print(os.environ["TMP"])'
            probe = subprocess.check_output([sys.executable, '-B', '-c', command], text=True)
            self.assertEqual(probe.splitlines(), [expected] * 3)

    def test_r_uses_the_jobs_local_directory(self):
        executable = Path(sys.base_prefix) / 'bin/Rscript'
        if not executable.is_file():
            self.skipTest('Rscript not installed')
        with runtime.job_runtime(self.output, scratch_root=self.root, minimum_free_bytes=1):
            root = Path(os.environ['TMPDIR'])
            value = subprocess.check_output([str(executable), '--vanilla', '-e',
                'cat(tempdir())'], text=True)
            self.assertTrue(Path(value).is_relative_to(root))


if __name__ == '__main__':
    unittest.main()
