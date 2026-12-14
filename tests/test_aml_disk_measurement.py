"""Only dummy subprocesses/files; never launch a scientific worker or fit."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from full_runs.tools import measure_aml_fixed_six as monitor


class DiskMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='aml-disk-monitor-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / 'new_output'
        self.scratch = self.root / 'scratch'
        self.report = self.root / 'report'
        self.scratch.mkdir()
        self.report.mkdir()

    def test_allocated_blocks_deduplicate_hardlinks_and_skip_symlinks(self):
        path = self.scratch / 'data'
        path.write_bytes(b'x' * 16384)
        os.link(path, self.scratch / 'hardlink')
        (self.scratch / 'symlink').symlink_to(path)
        usage, _ = monitor.tree_usage(self.scratch)
        expected = self.scratch.stat().st_blocks * 512 + path.stat().st_blocks * 512
        self.assertEqual(usage['allocated_bytes'], expected)
        self.assertEqual(usage['logical_file_bytes'], 16384)

    def test_monitor_precedes_child_tracks_peaks_and_reports_retained_size(self):
        script = self.root / 'dummy.py'
        script.write_text('''import sys,json,time,os
from pathlib import Path
output,scratch,report=map(Path,sys.argv[1:])
assert json.loads((report/'live.json').read_text())['samples'] >= 1
output.mkdir()
(output/'result').write_bytes(b'x'*65536)
f=(scratch/'temporary').open('wb')
f.write(b'y'*262144); f.flush(); os.fsync(f.fileno())
(scratch/'temporary').unlink()
time.sleep(.5)
f.close()
(output/'migration_result.json').write_text(json.dumps(dict(status='complete')))
(output/'runtime_policy.json').write_text(json.dumps(dict(cleaned=True)))
''')
        command = [sys.executable, '-B', str(script), str(self.output), str(self.scratch), str(self.report)]
        with contextlib.redirect_stdout(io.StringIO()):
            code = monitor.measure(command, self.output, self.scratch, self.report, interval=.02)
        self.assertEqual(code, 0)
        summary = json.loads((self.report / 'summary.json').read_text())
        self.assertEqual(summary['status'], 'complete')
        self.assertGreaterEqual(summary['peak_local_scratch_bytes'], 262144)
        self.assertGreaterEqual(summary['peak_additional_shared_output_bytes'], 65536)
        self.assertEqual(summary['retained_output_bytes_after_completion'], monitor.tree_usage(self.output)[0]['allocated_bytes'])
        self.assertEqual(summary['final_local_scratch_bytes'], 0)
        self.assertFalse(self.scratch.exists())

    def test_failure_is_not_reported_as_completed(self):
        with contextlib.redirect_stdout(io.StringIO()):
            code = monitor.measure([sys.executable, '-c', 'raise SystemExit(3)'],
                self.output, self.scratch, self.report, interval=.01)
        self.assertEqual(code, 3)
        summary = json.loads((self.report / 'summary.json').read_text())
        self.assertEqual(summary['status'], 'failed')
        self.assertIsNone(summary['retained_output_bytes_after_completion'])
        self.assertTrue(self.scratch.exists())

    def test_default_is_prepare_only(self):
        with patch.object(sys, 'argv', ['measure_aml_fixed_six.py']), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(monitor.main(), 0)

    def test_wrong_host_rejected_without_writes(self):
        with patch.object(sys, 'argv', ['measure_aml_fixed_six.py', '--execute']), \
                patch.object(monitor.socket, 'gethostname', return_value='knislab02'), \
                patch.object(monitor, 'OUTPUT', self.output), patch.object(monitor, 'REPORT', self.root / 'unused'):
            with self.assertRaisesRegex(ValueError, 'knislab03'):
                monitor.main()
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / 'unused').exists())

    def test_tagged_retry_preserves_failed_output_and_report(self):
        self.output.mkdir()
        old_output = self.output / 'failure-evidence'
        old_report = self.report / 'failure-evidence'
        old_output.write_text('keep old output')
        old_report.write_text('keep old report')
        before = [(p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino) for p in (old_output, old_report)]
        with patch.object(sys, 'argv', ['measure_aml_fixed_six.py', '--execute', '--run-tag', 'lockfix']), \
                patch.object(sys, 'path', list(sys.path)), \
                patch.object(monitor.socket, 'gethostname', return_value='knislab03'), \
                patch.object(monitor, 'OUTPUT', self.output), patch.object(monitor, 'REPORT', self.report), \
                patch('full_runs.tools.run_fixed_six_cpu.check_paused', return_value=[123]), \
                patch('full_runs.tools.cpu_job_runtime.scratch_info', return_value={'root': str(self.root)}), \
                patch.object(monitor, 'measure', return_value=0) as measure:
            self.assertEqual(monitor.main(), 0)
        command, output, scratch, report = measure.call_args.args
        self.assertEqual(output, self.output.with_name(self.output.name + '_lockfix'))
        self.assertEqual(report, self.report.with_name(self.report.name + '_lockfix'))
        self.assertEqual(command[command.index('--output') + 1], str(output))
        self.assertEqual(command[command.index('--jobs') + 1], '50')
        self.assertEqual(before, [(p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino) for p in (old_output, old_report)])

    def test_retry_tag_rejects_directory_traversal(self):
        with patch.object(sys, 'argv', ['measure_aml_fixed_six.py', '--run-tag', '../old']), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                monitor.main()


if __name__ == '__main__':
    unittest.main()
