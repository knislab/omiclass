"""Checked legacy aliases for fixed-six stacking. Importing this module fits nothing."""
import hashlib
import json
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def load_manifest(path, source_attempt, *, verify_payloads=True):
    """Read-only validation, also used by fresh-process switch preflights."""
    path, source_attempt = Path(path).resolve(), Path(source_attempt).resolve()
    expected = path.with_suffix('.sha256').read_text().strip()
    if digest(path) != expected:
        raise ValueError('Verified stacking manifest checksum differs')
    data = json.loads(path.read_text())
    if data.get('format_version') != 1 or Path(data['source_attempt']).resolve() != source_attempt:
        raise ValueError('Verified stacking manifest belongs to another source attempt')
    checked = {}

    def check_file(filename, checksum):
        filename = str(Path(filename).resolve())
        if filename not in checked:
            checked[filename] = digest(filename)
        if checked[filename] != checksum:
            raise ValueError('Manifest-bound artifact checksum differs: ' + filename)

    for binding in data['bindings']:
        check_file(binding['path'], binding['sha256'])
    candidates = data['candidates']
    if hashlib.sha256(json.dumps(data['input_features']).encode()).hexdigest() != data['feature_schema_sha256']:
        raise ValueError('Manifest feature order checksum differs')
    if len(candidates) != 6 or len(set(candidates)) != 6 or len(data['outer_folds']) != 5:
        raise ValueError('Manifest candidate or outer fold inventory differs')
    scopes = {}
    for outer in data['outer_folds']:
        train, validation = outer['train_ids'], outer['validation_ids']
        if set(train) & set(validation) or train + validation == [] or len(outer['inner_folds']) != 5:
            raise ValueError('Invalid manifest outer partition')
        if (set(train + validation) != set(data['full_training_ids']) or
                [i for i in data['full_training_ids'] if i in set(train)] != train or
                [i for i in data['full_training_ids'] if i in set(validation)] != validation):
            raise ValueError('Manifest outer membership or row order differs')
        for inner in outer['inner_folds']:
            ids, prediction = inner['train_ids'], inner['prediction_ids']
            if (set(ids) & set(prediction) or set(ids + prediction) != set(train) or
                    set(ids + prediction) & set(validation) or
                    [i for i in train if i in set(ids)] != ids or
                    [i for i in train if i in set(prediction)] != prediction):
                raise ValueError('Outer validation patients entered a manifest training block')
            scopes[(outer['outer'], inner['inner'])] = (ids, prediction)
    if len(data['blocks']) != 150:
        raise ValueError('Manifest must account for all 150 required inner OOF blocks')
    identities = set()
    aliases = {}
    for block in data['blocks']:
        identity = (block['outer'], block['inner'], block['candidate'])
        if identity in identities or block['candidate'] not in candidates:
            raise ValueError('Duplicate or unknown manifest probability block')
        identities.add(identity)
        if ((block['train_ids'], block['prediction_ids']) != scopes[identity[:2]] or
                block['class_order'] != data['class_order'] or
                block['feature_schema_sha256'] != data['feature_schema_sha256']):
            raise ValueError('Manifest fold membership, row order, classes or feature schema differs')
    records = [b for b in data['blocks'] if b['status'] == 'verified']
    for status in ('verified', 'missing', 'ambiguous', 'unreadable'):
        if data['counts'][status] != sum(b['status'] == status for b in data['blocks']):
            raise ValueError('Manifest probability counts differ from its records')
    records += [s for s in data.get('searches', []) if s['status'] == 'verified']
    for record in records:
        entry = dict(record['entry'])
        if entry['namespace'] == 'outer-folds':
            if entry['semantic_key'] != record['semantic_key']:
                raise ValueError('Manifest probability semantic key differs')
            for field in ('train_ids', 'prediction_ids', 'class_order'):
                if field in entry and entry[field] != record[field]:
                    raise ValueError('Manifest probability descriptor differs')
                entry[field] = record[field]
        directory = Path(entry['directory']).resolve()
        if entry['namespace'] not in ('outer-folds', 'searches') or entry['source'] != data['source_identity']:
            raise ValueError('Manifest namespace or scientific source identity differs')
        metadata = json.loads((directory / 'complete.json').read_text())
        if metadata['source'] != entry['source'] or metadata['sha256'] != entry['sha256']:
            raise ValueError('Legacy checkpoint completion record differs')
        if verify_payloads:
            check_file(directory / 'value.joblib', entry['sha256'])
        key = (entry['namespace'], entry['semantic_key'])
        if key in aliases and aliases[key] != entry:
            raise ValueError('Ambiguous verified legacy alias')
        aliases[key] = entry
    if verify_payloads:
        for origin in data.get('origins', []):
            check_file(origin['path'], origin['sha256'])
    data['_manifest_path'] = str(path)
    data['_manifest_sha256'] = expected
    data['_aliases'] = aliases
    return data


def load_entry(entry):
    """Load exactly one checksum-verified probability block or finished search."""
    import joblib
    from omiclass.train import execution as ex
    directory = Path(entry['directory'])
    metadata = json.loads((directory / 'complete.json').read_text())
    if (entry['source'] != ex.source_identity() or metadata['source'] != entry['source'] or
            metadata['sha256'] != entry['sha256'] or digest(directory / 'value.joblib') != entry['sha256']):
        raise ValueError('Verified manifest checkpoint changed: ' + str(directory))
    value = ex.cap_cached_resources(joblib.load(directory / 'value.joblib'))
    if entry['namespace'] == 'outer-folds':
        import numpy as np
        pred, probability, metric, recipe = value
        if (probability.shape != (len(entry['prediction_ids']), len(entry['class_order'])) or
                not np.isfinite(probability).all() or
                not np.allclose(probability.sum(axis=1), 1, atol=1e-6, rtol=0) or
                metric['train_ids'] != entry['train_ids'] or
                metric['validation_ids'] != entry['prediction_ids'] or
                not metric.get('preprocessing_fit_ids') or
                any(ids != entry['train_ids'] for ids in metric['preprocessing_fit_ids'])):
            raise ValueError('Verified probability payload scope or class dimensions differ')
    return value
