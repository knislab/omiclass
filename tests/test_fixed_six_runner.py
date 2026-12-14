"""Migration preflight must not write or acquire production locks."""
import json
from pathlib import Path
import sys
import contextlib
import io
import tempfile
import unittest
import types
from unittest.mock import patch

from full_runs.tools import run_fixed_six_cpu as runner


def setup_run(tmp_path):
    home = tmp_path / 'repo/full_runs'
    seed = home / 'als/internal/results/seed_61'
    attempt = seed / 'cpu/expression__none__omiclass/attempt_0001'
    attempt.mkdir(parents=True)
    (seed / 'shared').mkdir()
    (seed / 'shared/split.json').write_text(json.dumps(dict(train_index=['a'], test_index=['b'])))
    (seed / 'cpu_provenance.json').write_text(json.dumps(dict(implementation={})))
    (seed / '.cpu.lock').write_text('')
    (home / 'tools').mkdir()
    (home / 'tools/fixed_six_stacking.py').write_text('# test-only implementation\n')
    request = dict(fingerprint='source', plan=dict(shared=str(seed / 'shared'), seed=61),
                   job=dict(id='expression__none__omiclass', lane='cpu', classifier='omiclass',
                            kwargs=dict(project=dict(classes_names=['A', 'B']))))
    (attempt / 'request.json').write_text(json.dumps(request))
    output = tmp_path / 'new_output'
    argv = ['run_fixed_six_cpu.py', '--source-attempt', str(attempt),
            '--output', str(output), '--jobs', '12']
    return home, output, argv


def snapshot(root):
    return {str(p): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


class MigrationPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='fixed-six-preflight-test-')
        self.addCleanup(self.temp.cleanup)
        self.home, self.output, self.argv = setup_run(Path(self.temp.name))
        self.before = snapshot(self.home)
        for name, value in [('REPO', self.home.parent), ('HOME', self.home)]:
            p = patch.object(runner, name, value)
            p.start()
            self.addCleanup(p.stop)

    def unchanged(self):
        self.assertEqual(snapshot(self.home), self.before)
        self.assertFalse(self.output.exists())

    def test_preflight_only_reads(self):
        captured = io.StringIO()
        with patch.object(sys, 'argv', self.argv), contextlib.redirect_stdout(captured):
            self.assertEqual(runner.main(), 0)
        self.assertIn('PREPARED ONLY', captured.getvalue())
        self.unchanged()

    def test_worker_paths_and_atomic_writes_are_isolated(self):
        with patch.object(sys, 'path', list(sys.path)):
            sys.path.insert(0, str(Path(runner.__file__).resolve().parents[1]))
            from _shared import common
            original = common.owned
            with runner.isolated_worker_paths(self.output):
                common.atomic(self.output / 'attempt_0001/result.json', {'status': 'test'})
                self.assertEqual(json.loads((self.output / 'attempt_0001/result.json').read_text()), {'status': 'test'})
                with self.assertRaisesRegex(ValueError, 'isolated output'):
                    common.atomic(self.home / 'must_not_write.json', {})
            self.assertIs(common.owned, original)
            self.assertEqual(snapshot(self.home), self.before)

    def test_newly_imported_worker_alias_is_restored(self):
        with patch.object(sys, 'path', list(sys.path)):
            sys.path.insert(0, str(Path(runner.__file__).resolve().parents[1]))
            from _shared import common
            original = common.owned
            module = types.ModuleType('_shared.fixed_six_test_alias')
            with patch.dict(sys.modules, {module.__name__: module}):
                with runner.isolated_worker_paths(self.output):
                    module.owned = common.owned
                    self.assertEqual(module.owned(self.output / 'new'), self.output / 'new')
                self.assertIs(module.owned, original)
            self.unchanged()

    def test_execute_rejects_wrong_host_before_writes(self):
        with patch.object(sys, 'argv', self.argv + ['--execute']), \
                patch.object(runner.socket, 'gethostname', return_value='knislab02'), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'requires knislab04'):
                runner.main()
        self.unchanged()

    def test_execute_requires_old_workers_paused_before_writes(self):
        with patch.object(sys, 'argv', self.argv + ['--execute']), \
                patch.object(sys, 'path', list(sys.path)), \
                patch.object(runner.socket, 'gethostname', return_value='knislab04'), \
                patch.object(runner, 'check_paused', side_effect=ValueError('old source worker is still active')), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'still active'):
                runner.main()
        self.unchanged()


if __name__ == '__main__':
    unittest.main()
