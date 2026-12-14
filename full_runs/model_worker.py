#!/usr/bin/env python3
"""One isolated classifier task; reuse only frozen, unselected embeddings."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import traceback
from uuid import uuid4

sys.dont_write_bytecode = True
HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
sys.path.insert(0, str(HOME.parent))

from _shared.common import atomic, identity, lock, owned, read, sha256
from model_runner import verify_training


def extraction_configuration(cfg):
    """Only inputs to the frozen forward pass, never downstream reductions."""
    from omiclass.foundation.extraction import backend_name
    from omiclass.train.execution import source_identity
    encoder = getattr(cfg, backend_name(cfg)).model_dump(mode='json')
    encoder.pop('reduction', None)
    encoder.pop('cache_dir', None)
    foundation = cfg.foundation.model_dump(mode='json')
    fields = ('model', 'pooling', 'input_scale', 'correction', 'seed_policy', 'extraction_seed')
    configuration = dict(version=3, implementation=source_identity(), encoder=encoder,
        foundation={key: foundation[key] for key in fields},
        normalization=cfg.normalization.model_dump(mode='json'),
        correction=cfg.batch_correction.model_dump(mode='json') if cfg.foundation.correction != 'none' else None)
    # Schema validation and _resolve_paths must describe the same resources,
    # including the repository's /home versus /data01 and staging symlinks.
    def canonical(value):
        if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
        if isinstance(value,list):return [canonical(v) for v in value]
        if isinstance(value,str) and value.startswith('/') and Path(value).exists():return str(Path(value).resolve())
        return value
    return canonical(configuration)


def load_shared_extraction(manifest, out, representation):
    """Verify/pin a canonical product after the caller proves its request key."""
    import joblib
    from omiclass.foundation.extraction import Extraction
    payload = Path(manifest['payload']).resolve()
    if sha256(payload) != manifest['payload_sha256']:
        raise ValueError('Frozen extraction cache checksum changed')
    dependencies = [dict(format='omiclass-artifact-v1',path=str(payload),
        sha256=manifest['payload_sha256'],bytes=payload.stat().st_size)]
    for relative, digest in manifest['files'].items():
        path = (payload.parent/'extraction'/relative).resolve()
        if not path.is_relative_to((payload.parent/'extraction').resolve()) or sha256(path) != digest:
            raise ValueError('Frozen extraction artifact changed or escapes canonical tree: '+relative)
        dependencies.append(dict(format='omiclass-artifact-v1',path=str(path),sha256=digest,bytes=path.stat().st_size))
    for path in (payload.parent/'extraction').rglob('*.shared_artifacts.json'):
        dependencies.extend(read(path)['dependencies'])
    for handle in dependencies:
        if sha256(handle['path'])!=handle['sha256']:
            raise ValueError('Transitive shared extraction dependency changed')
    result=joblib.load(payload,mmap_mode='r')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    canonical=payload.parent.parent/'cache.json'
    descriptor=dict(version=3,key=manifest.get('key',payload.parent.parent.name),payload=dependencies[0],
                    representation=representation)
    if canonical.is_file():
        descriptor['canonical_manifest']=dict(path=str(canonical),sha256=sha256(canonical))
    else:
        descriptor['dependencies']=dependencies
    atomic(out/'shared_cache.json',descriptor)
    return Extraction(result.features.copy(deep=False),result.metadata.copy(),None,dependencies[0])


def cached_extraction(original, root, group_key=None, *, require_cached=False):
    """Cache the original extractor result, never preprocessing or fitted heads."""
    def extract(counts, cfg, out, metadata=None, **options):
        import joblib
        from omiclass.foundation.extraction import Extraction
        from omiclass.foundation.assets import encoder_identities
        require_pooled = cfg.foundation.representation in {'full', 'supervised', 'pca', 'supervised_pca'}
        if not require_pooled:
            raise ValueError('Shared extraction is restricted to the four pooled representations')
        values = counts.to_numpy()
        content = hashlib.sha256(values.tobytes()).hexdigest()
        key = identity(dict(configuration=extraction_configuration(cfg), encoder_assets=encoder_identities(cfg),
            input_values=content, genes=counts.index.tolist(),
            samples=counts.columns.tolist(), dtype=str(values.dtype), options=options,
            metadata=metadata.to_json(orient='split') if metadata is not None and cfg.foundation.correction != 'none' else None))
        directory = owned(Path(root) / key)
        directory.mkdir(parents=True, exist_ok=True)
        with lock(directory / '.lock'):
            manifest_path = directory / 'cache.json'
            if manifest_path.is_file():
                manifest = read(manifest_path)
                payload = Path(manifest['payload']).resolve()
                if sha256(payload) != manifest['payload_sha256']:
                    raise ValueError('Frozen extraction cache checksum changed')
                for relative, digest in manifest['files'].items():
                    if sha256(payload.parent / 'extraction' / relative) != digest:
                        raise ValueError('Frozen extraction artifact changed: ' + relative)
                result = joblib.load(payload)
            else:
                if require_cached:
                    raise ValueError('CPU training cannot extract embeddings; extraction stage cache is missing: ' + key)
                attempt = directory / ('attempt_' + uuid4().hex)
                attempt.mkdir()
                result = original(counts, cfg, attempt / 'extraction', metadata, **options)
                if result.token_cache is not None:
                    raise ValueError('Token caches cannot be shared by these pooled classifier tasks')
                from omiclass.utils.artifacts import deduplicate_tree
                deduplicate_tree(attempt/'extraction')
                payload = attempt / 'embedding.joblib'
                joblib.dump(result, payload)
                files = {str(p.relative_to(attempt / 'extraction')): sha256(p)
                         for p in (attempt / 'extraction').rglob('*') if p.is_file()}
                manifest = dict(payload=str(payload), payload_sha256=sha256(payload), files=files)
                atomic(manifest_path, manifest)
            return load_shared_extraction(manifest,out,cfg.foundation.representation)
    return extract


def preextract(request):
    from omiclass.train.execution import scope
    with scope(stage='embedding_extraction', model=request['job'].get('model'),
               pooling=request['job'].get('pooling'), seed=request['plan']['seed']):
        return _preextract(request)


def _preextract(request):
    from _shared.catalogue import validate_schema
    from _shared.worker import resources
    from _shared.inputs import prepare_external_foundation
    from omiclass.foundation import extraction
    from omiclass.foundation.runner import _metadata, _resolve_paths, _split
    cfg = _resolve_paths(validate_schema(request['job']))
    resources(request['job'], cfg)
    if request['job'].get('external'):
        prepare_external_foundation(request['plan'], request['job']['model'])
    cfg.foundation.seed_policy = 'runtime_v1'
    cfg.foundation.extraction_seed = cfg.runtime.random_state
    if extraction.backend_name(cfg) == 'cellfm':
        cfg.cellfm.random_state = cfg.runtime.random_state
    counts = extraction.read_expression(request['job']['expression'], protocol=extraction.input_identifier_protocol(cfg))
    metadata = _metadata(cfg)
    _split(counts, metadata, cfg)  # Reject invalid populations before extraction.
    cached = cached_extraction(extraction.extract, Path(request['plan']['shared']) / 'foundation_cache')
    cached(counts, cfg, Path(request['attempt']) / 'extraction', metadata)
    if request['job'].get('external'):
        expression, meta_path = prepare_external_foundation(request['plan'], request['job']['model'])
        external_cfg = cfg.model_copy(deep=True)
        external_cfg.project.meta_path = Path(meta_path)
        if request['job']['model'] == 'bulkrnabert':
            external_cfg.bulkrnabert.tpm_input_path = Path(expression)
        external_counts = extraction.read_expression(expression, protocol=extraction.input_identifier_protocol(external_cfg))
        cached(external_counts, external_cfg, Path(request['attempt']) / 'external_extraction',
               _metadata(external_cfg) if external_cfg.foundation.correction != 'none' else None)
    atomic(Path(request['attempt']) / 'extraction_complete.json', dict(status='complete'))


def execute(request):
    if request.get('phase') == 'extraction':
        return preextract(request)
    from _shared import worker
    from omiclass.foundation import extraction
    original_verify = worker.verify_training
    original_extract = extraction.extract
    worker.verify_training = verify_training
    if request['job']['kind'] == 'foundation':
        extraction.extract = cached_extraction(original_extract,
            Path(request['plan']['shared']) / 'foundation_cache', request.get('extraction_cache_key'),
            require_cached=request.get('preextracted', False))
    try:
        worker.execute(request)
    finally:
        worker.verify_training = original_verify
        extraction.extract = original_extract


def main():
    request_path = Path(sys.argv[1])
    try:
        from omiclass.train.execution import heartbeat
        from full_runs.tools import cpu_job_runtime as operational
        operational.install()
        from contextlib import nullcontext
        try:
            capture = operational.capture_output(operational._writer) if operational._writer is not None else nullcontext()
            with capture:
                try:
                    with heartbeat():
                        execute(read(request_path))
                finally:
                    # Descendant stdout stays bounded until all workers exit.
                    operational.shutdown_workers()
        finally:
            operational.shutdown_workers()
            if operational._writer is not None:
                operational._writer.flush()
        return 0
    except Exception as exc:
        if os.environ.get('OMICLASS_CPU_LOG_DIR'):
            from full_runs.tools.cpu_job_runtime import emit
            emit('exception',traceback=traceback.format_exc())
        else:
            traceback.print_exc()
        atomic(request_path.parent / 'failure.json',
               dict(status='failed', exception=type(exc).__name__, reason=str(exc)))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
