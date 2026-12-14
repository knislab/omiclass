"""Reject mismatched legacy artifacts before a migration can start fitting."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from full_runs.tools.fixed_six_stacking import CANDIDATES
from full_runs.tools.verified_stacking_manifest import digest, load_manifest


class VerifiedManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='verified-stacking-manifest-test-')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.path = root / 'manifest.json'
        self.source = root / 'source_attempt'
        self.source.mkdir()
        request = self.source / 'request.json'
        request.write_text('{}')
        ids = [f'p{i}' for i in range(20)]
        features = ['g0', 'g1']
        feature_sha = hashlib.sha256(json.dumps(features).encode()).hexdigest()
        folds, blocks = [], []
        for outer in range(1, 6):
            validation = ids[(outer - 1) * 4:outer * 4]
            train = [i for i in ids if i not in validation]
            inner_folds = []
            for inner, (start, end) in enumerate([(0, 4), (4, 7), (7, 10), (10, 13), (13, 16)], 1):
                prediction = train[start:end]
                fit = [i for i in train if i not in prediction]
                inner_folds.append(dict(inner=inner, train_ids=fit, prediction_ids=prediction))
                for candidate in CANDIDATES:
                    blocks.append(dict(outer=outer, inner=inner, candidate=candidate,
                        train_ids=fit, prediction_ids=prediction, class_order=[0, 1],
                        feature_schema_sha256=feature_sha, status='missing', semantic_key='test-key'))
            folds.append(dict(outer=outer, train_ids=train, validation_ids=validation, inner_folds=inner_folds))
        self.directory = root / 'derived/outer-folds/test-key'
        self.directory.mkdir(parents=True)
        (self.directory / 'value.joblib').write_bytes(b'fixture: preflight does not unpickle')
        checksum = digest(self.directory / 'value.joblib')
        (self.directory / 'complete.json').write_text(json.dumps(dict(source='source', sha256=checksum)))
        blocks[0].update(status='verified', entry=dict(namespace='outer-folds', semantic_key='test-key',
            directory=str(self.directory), source='source', sha256=checksum))
        self.data = dict(format_version=1, source_attempt=str(self.source), source_identity='source',
            bindings=[dict(path=str(request), sha256=digest(request))], candidates=list(CANDIDATES),
            input_features=features, feature_schema_sha256=feature_sha, full_training_ids=ids,
            class_order=[0, 1], outer_folds=folds, blocks=blocks, searches=[], origins=[],
            counts=dict(verified=1, missing=149, ambiguous=0, unreadable=0))
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.data))
        self.path.with_suffix('.sha256').write_text(digest(self.path))

    def test_load_constructs_one_exact_alias_without_writes(self):
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.path.parent.rglob('*') if p.is_file()}
        loaded = load_manifest(self.path, self.source)
        self.assertEqual(len(loaded['_aliases']), 1)
        entry = loaded['_aliases'][('outer-folds', 'test-key')]
        self.assertEqual(entry['prediction_ids'], self.data['blocks'][0]['prediction_ids'])
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.path.parent.rglob('*') if p.is_file()})

    def test_corrupt_payload_is_rejected(self):
        (self.directory / 'value.joblib').write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'artifact checksum'):
            load_manifest(self.path, self.source)

    def test_wrong_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'another source'):
            load_manifest(self.path, self.source / 'other')

    def test_changed_row_order_classes_and_features_are_rejected(self):
        original = copy.deepcopy(self.data)
        for field, value in [('prediction_ids', list(reversed(self.data['blocks'][0]['prediction_ids']))),
                             ('class_order', [1, 0]), ('feature_schema_sha256', 'wrong')]:
            with self.subTest(field=field):
                self.data = copy.deepcopy(original)
                self.data['blocks'][0][field] = value
                self.save()
                with self.assertRaisesRegex(ValueError, 'row order, classes or feature'):
                    load_manifest(self.path, self.source)

    def test_outer_validation_leak_is_rejected(self):
        self.data['outer_folds'][0]['inner_folds'][0]['train_ids'].append('p0')
        self.save()
        with self.assertRaisesRegex(ValueError, 'Outer validation'):
            load_manifest(self.path, self.source)

    def test_manifest_checksum_is_required(self):
        self.path.write_text(self.path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'manifest checksum'):
            load_manifest(self.path, self.source)


if __name__ == '__main__':
    unittest.main()
