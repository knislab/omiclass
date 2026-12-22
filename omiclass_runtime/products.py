"""Certified frozen products shared between independent producer/consumer images.

Request identity describes scientific inputs and implementation bytes. Producer
runtime is separately pinned and certified; consumer library versions never
participate in the extraction request key. Learned reductions are not shared here.
"""
from contextlib import contextmanager
import copy
import importlib.metadata
import os
from pathlib import Path
import sys
import time
import subprocess
import shutil
from uuid import uuid4

from .config import root, source_root
from .io import atomic, identity, lock, read, sha256


def implementation():
    source=source_root()
    paths=sorted((source/'omiclass').rglob('*.py'))+sorted((source/'omiclass').rglob('*.R'))
    paths += [source/'omiclass_runtime/products.py',source/'full_runs/tools/bulkrnabert_attention.py',
              source/'full_runs/tools/bulkrnabert_cuda_python.py']
    return identity({str(p.relative_to(source)):sha256(p) for p in paths if p.is_file()})


def runtime(backend):
    names=['numpy','pandas','scipy','torch','rpy2']
    names += {'bulkformer':['torch-geometric','torch-sparse','performer-pytorch'],
              'cellfm':['mindspore','scanpy','anndata'], 'bulkrnabert':['jax','jaxlib','dm-haiku']}.get(backend,[])
    versions={}
    for name in names:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    result=dict(python=sys.version,executable=sys.executable,packages=versions,
                image=os.environ.get('OMICLASS_IMAGE_ID'),producer_id=os.environ.get('OMICLASS_PRODUCER_ID'))
    libraries=[Path(p) for name in ('R_LIBS','R_LIBS_USER','R_LIBS_SITE','OMICLASS_R_LIBRARY')
               for p in os.environ.get(name,'').split(os.pathsep) if p]
    libraries.append(Path(os.environ.get('R_HOME',Path(sys.base_prefix)/'lib/R'))/'library')
    result['r_packages']={str(p):sha256(p) for lib in sorted(set(libraries))
        for package in ('limma','edgeR','sva','jsonlite','BiocParallel')
        for p in [lib/package/'DESCRIPTION'] if p.is_file()}
    if backend=='bulkrnabert':
        from full_runs.tools.bulkrnabert_cuda_python import PYTHON
        executable=Path(os.environ.get('OMICLASS_BULKRNABERT_BASE_PYTHON',str(PYTHON)))
        code='import sys,json,importlib.metadata as m;print(json.dumps(dict(python=sys.version,prefix=sys.prefix,packages={n:m.version(n) for n in ("jax","jaxlib","dm-haiku","numpy","pandas","pydantic","joblib")})))'
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1');env.pop('PYTHONPATH',None)
        response=subprocess.run([str(executable),'-B','-c',code],env=env,capture_output=True,text=True,timeout=30,check=True)
        import json
        result['child_runtime']=json.loads(response.stdout.strip().splitlines()[-1])
        result['child_executable_sha256']=sha256(executable)
    return result


def request(counts,cfg,metadata=None,options=None):
    import joblib
    from omiclass.foundation.extraction import backend_name
    from omiclass.foundation.assets import encoder_identities
    backend=backend_name(cfg)
    encoder=getattr(cfg,backend).model_dump(mode='json')
    for key in ('reduction','cache_dir','python_executable','tpm_input_path','vendor_dir','root_dir'):
        encoder.pop(key,None)
    # Source/assets are identified by content, including the configured vocabulary.
    assets=encoder_identities(cfg)
    assets.pop('python_executable',None)
    def content(value):
        if isinstance(value,dict):
            return {k:content(v) for k,v in value.items() if k!='path'}
        if isinstance(value,list):return [content(v) for v in value]
        return value
    for key in list(encoder):
        if key.endswith(('_path','_directory')):
            encoder[key]=content(assets.get(key,{'configured':encoder[key] is not None}))
    foundation=cfg.foundation.model_dump(mode='json')
    fields=('model','pooling','input_scale','correction','seed_policy','extraction_seed')
    normalization=cfg.normalization.model_dump(mode='json')
    for key,val in list(normalization.items()):
        if val is not None:
            normalization[key]={'sha256':sha256(val)}
    correction=cfg.batch_correction.model_dump(mode='json') if cfg.foundation.correction!='none' else None
    # A path to reference training IDs is operational; cohort correction uses the
    # actual aligned metadata and full configured input, as in the original code.
    if correction is not None:
        for key in ('training_samples_path','reference_path','rscript_path','r_library_path'):
            correction.pop(key,None)
    tpm=cfg.bulkrnabert.tpm_input_path if backend=='bulkrnabert' else None
    return dict(version=1,implementation=implementation(),backend=backend,
        output_kind='tokens' if cfg.foundation.representation=='tokens' else 'pooled',
        input=joblib.hash(counts,hash_name='sha1'),samples=counts.columns.tolist(),genes=counts.index.tolist(),
        metadata=joblib.hash(metadata,hash_name='sha1') if cfg.foundation.correction!='none' else None,
        encoder=encoder,assets=content(assets),normalization=normalization,correction=correction,
        foundation={k:foundation[k] for k in fields},options=options or {},
        tpm_sha256=sha256(tpm) if tpm is not None else None)


def verify(manifest, expected, directory, expected_producer=None):
    directory=Path(directory).resolve()
    if manifest.get('status')!='complete' or manifest.get('request_id')!=identity(expected):
        raise ValueError('Incomplete or incompatible extraction product')
    verify_files(manifest,directory,expected_producer)


def verify_files(manifest,directory,expected_producer=None):
    """Payload/producer checks shared with explicitly certified old stages."""
    directory=Path(directory).resolve()
    if expected_producer and manifest['producer'].get('producer_id')!=expected_producer:
        raise ValueError('Extraction producer identity differs')
    for name,digest in manifest['files'].items():
        p=(directory/name).resolve()
        if not p.is_relative_to(directory) or not p.is_file() or sha256(p)!=digest:
            raise ValueError('Extraction artifact missing/changed: '+name)
    for handle in manifest.get('dependencies',[]):
        from omiclass.utils.artifacts import verify_file
        verify_file(handle['path'],handle['sha256'])


def adapter(original, *, consumer=False, producer_id=None, index=None):
    def extract(counts,cfg,out,metadata=None,**options):
        from .stage_adoption import normalization
        adopted_normalization=normalization()
        from omiclass.foundation.extraction import Extraction
        from omiclass.foundation.io import load_frame,save_frame,write_json
        spec=request(counts,cfg,metadata,options);key=identity(spec)
        base=root('artifacts')
        if base is None:
            raise ValueError('Certified extraction requires a configured artifact root')
        directory=base/'frozen-products-v1'/key
        lock_path=directory.with_suffix('.lock')
        from .extraction_certificate import find
        certificate=find(spec,base)
        certified_spec=None
        recovered=False
        if certificate is None and os.environ.get('OMICLASS_RECOVERY_MANIFEST'):
            from .recovery import extraction,assert_writable
            assert_writable(base)
            certificate=extraction(spec);recovered=certificate is not None
        if certificate is not None:
            certified_spec=read(certificate)['request']
            directory=certificate.parent
        from .metrics import track_paths
        track_paths(directory)
        with lock(lock_path):
            document=directory/'product.json'
            reused=document.is_file()
            if not document.is_file():
                if consumer:
                    raise ValueError('Extraction dependency has not completed: '+key)
                pending=directory.with_name('.pending-'+key+'-'+uuid4().hex)
                track_paths(pending)
                pending.mkdir(parents=True,exist_ok=False)
                start=time.monotonic()
                with encoder_mode(cfg,spec['backend']),normalized_input(counts,cfg,metadata,options,
                        adopted_manifest=adopted_normalization):
                    result=original(counts,cfg,pending/'extraction',metadata,**options)
                save_frame(pending/'features.npz',result.features)
                atomic(pending/'metadata.json',result.metadata)
                dependencies=[]
                for p in pending.rglob('*.shared_artifacts.json'):
                    dependencies.extend(read(p)['dependencies'])
                files={str(p.relative_to(pending)):sha256(p) for p in pending.rglob('*') if p.is_file()}
                provenance=runtime(spec['backend']);provenance['producer_id']=producer_id
                manifest=dict(version=1,status='complete',request_id=key,request=spec,
                    producer=provenance,files=files,dependencies=dependencies,
                    token_cache=str(Path(result.token_cache).relative_to(pending)) if result.token_cache else None,
                    samples=result.features.index.tolist(),features=result.features.columns.tolist(),
                    elapsed_seconds=time.monotonic()-start,worker_metadata=result.metadata)
                atomic(pending/'product.json',manifest)
                os.replace(pending,directory)
                from omiclass.utils.storage_events import notice
                notice(*(directory/name for name in [*files,'product.json']))
            manifest=read(document)
            verify(manifest,certified_spec or spec,directory,producer_id)
            # A producer cannot silently reuse another locally installed runtime.
            if not consumer and not producer_id:
                actual=runtime(spec['backend'])
                def comparable(value,key):
                    result=value.get(key)
                    return sorted(result.values()) if recovered and key=='r_packages' and result is not None else result
                if any(comparable(manifest['producer'],k)!=comparable(actual,k) for k in ('packages','python','r_packages','child_runtime','child_executable_sha256')):
                    raise ValueError('Existing extraction was made by another runtime; pin a producer ID/new run')
            if recovered:
                atomic(base/'recovery-products'/key/'recovery.json',dict(
                    source=str(document),sha256=sha256(document),request=spec,
                    recovery_manifest_sha256=os.environ['OMICLASS_RECOVERY_SHA256']))
            frame=load_frame(directory/'features.npz')
            if frame.index.tolist()!=manifest['samples'] or frame.columns.tolist()!=manifest['features']:
                raise ValueError('Extraction sample/feature ordering changed')
            if frame.index.tolist()!=counts.columns.tolist():
                raise ValueError('Extraction input sample ordering differs')
            out=Path(out);out.mkdir(parents=True,exist_ok=False)
            deps=[dict(path=str(directory/name),sha256=digest) for name,digest in manifest['files'].items()]
            deps.append(dict(path=str(document),sha256=sha256(document)))
            deps.extend(manifest.get('dependencies',[]))
            write_json(out/'portable.shared_artifacts.json',dict(dependencies=deps,request_id=key))
            if index is not None:
                index.append(dict(request_id=key,manifest=str(document),sha256=sha256(document),reused=reused))
            handle=dict(format='omiclass-frame-v1',path=str(directory/'features.npz'),
                        sha256=manifest['files']['features.npz'])
            return Extraction(frame,read(directory/'metadata.json'),
                directory/manifest['token_cache'] if manifest['token_cache'] else None,handle)
    return extract


@contextmanager
def installed(*,consumer=False,producer_id=None,index=None):
    from omiclass.foundation import extraction
    original=extraction.extract
    extraction.extract=adapter(original,consumer=consumer,producer_id=producer_id,index=index)
    try:
        yield
    finally:
        extraction.extract=original


def normalization_request(counts,cfg,metadata=None,options=None):
    """Same conversion/correction identity, independent of extraction RNG.

    continuous_input and limma correct_input do not use the extraction seed or
    CellFM view RNG. All inputs, ordering, reference configuration, model assets
    and legacy view options remain bound. Fitted transforms never use this key.
    """
    spec=request(counts,cfg,metadata,options)
    spec.get('foundation',{}).pop('extraction_seed',None)
    spec.get('foundation',{}).pop('seed_policy',None)
    spec.get('encoder',{}).pop('random_state',None)
    return spec


def normalize(counts,cfg,metadata=None,**options):
    """CPU-only sample-local conversion and configured cohort correction.

    This never fits a supervised representation or a frozen training reference.
    CellFM extraction still receives original counts alongside this matrix.
    """
    from omiclass.foundation import extraction
    from omiclass.foundation.io import save_frame
    spec=normalization_request(counts,cfg,metadata,options);key=identity(spec)
    directory=root('artifacts')/'normalized-products-v2'/key
    from .metrics import track_paths
    track_paths(directory)
    with lock(directory.with_suffix('.lock')):
        reused=(directory/'product.json').is_file()
        if not (directory/'product.json').is_file():
            pending=directory.with_name('.pending-'+key+'-'+uuid4().hex)
            track_paths(pending)
            pending.mkdir(parents=True,exist_ok=False)
            started=time.monotonic()
            frame=extraction.continuous_input(counts,cfg,**options)
            if cfg.foundation.correction=='limma':
                frame=extraction.correct_input(frame,cfg,pending,metadata)
            save_frame(pending/'normalized.npz',frame)
            dependencies=[]
            for p in pending.rglob('*.shared_artifacts.json'):
                dependencies.extend(read(p)['dependencies'])
            files={str(p.relative_to(pending)):sha256(p) for p in pending.rglob('*') if p.is_file()}
            producer=runtime('normalization');producer['producer_id']=os.environ.get('OMICLASS_NORMALIZATION_PRODUCER_ID')
            atomic(pending/'product.json',dict(status='complete',request_id=key,files=files,
                dependencies=dependencies,producer=producer,elapsed_seconds=time.monotonic()-started))
            os.replace(pending,directory)
        document=read(directory/'product.json')
        verify(document,spec,directory,os.environ.get('OMICLASS_NORMALIZATION_PRODUCER_ID'))
        if not os.environ.get('OMICLASS_NORMALIZATION_PRODUCER_ID'):
            actual=runtime('normalization')
            if any(document['producer'].get(k)!=actual.get(k) for k in ('packages','python','r_packages')):
                raise ValueError('Normalization runtime changed; pin a producer ID or use a new run')
    return dict(manifest=str(directory/'product.json'),sha256=sha256(directory/'product.json'),reused=reused)


@contextmanager
def normalized_input(counts,cfg,metadata,options, *, adopted_manifest=None):
    """Use a certified CPU preparation when supplied; local direct fits still work."""
    from omiclass.foundation import extraction
    from omiclass.foundation.io import load_frame,write_json
    spec=normalization_request(counts,cfg,metadata,options)
    directory=root('artifacts')/'normalized-products-v2'/identity(spec)
    document=directory/'product.json'
    adopted=adopted_manifest
    if adopted is not None:
        document=adopted;directory=document.parent
    if not document.is_file():
        if os.environ.get('OMICLASS_REQUIRE_NORMALIZED'):
            raise ValueError('CPU normalization dependency is incomplete')
        yield
        return
    manifest=read(document)
    if adopted is not None:verify_files(manifest,directory,os.environ.get('OMICLASS_NORMALIZATION_PRODUCER_ID'))
    else:verify(manifest,spec,directory,os.environ.get('OMICLASS_NORMALIZATION_PRODUCER_ID'))
    frame=load_frame(directory/'normalized.npz')
    original_continuous,original_correct=extraction.continuous_input,extraction.correct_input
    deps=[dict(path=str(directory/k),sha256=v) for k,v in manifest['files'].items()]
    deps += [dict(path=str(document),sha256=sha256(document))]+manifest.get('dependencies',[])
    def corrected(values,config,out,meta):
        write_json(Path(out)/'normalization.shared_artifacts.json',dict(dependencies=deps))
        return frame.copy()
    extraction.continuous_input=lambda *args,**kwargs:frame.copy()
    extraction.correct_input=corrected
    try:
        yield
    finally:
        extraction.continuous_input,extraction.correct_input=original_continuous,original_correct


@contextmanager
def encoder_mode(cfg,backend):
    """Retain the existing article CUDA bootstrap and an explicit CPU path."""
    if backend!='bulkrnabert':
        yield
        return
    from full_runs.tools.bulkrnabert_cuda_python import configure_runtime,PYTHON
    previous=os.environ.get('OMICLASS_BULKRNABERT_PYTHON')
    if cfg.bulkrnabert.device=='cpu':
        os.environ['OMICLASS_BULKRNABERT_PYTHON']=str(PYTHON)
    elif cfg.bulkrnabert.device=='gpu':
        configure_runtime()
    try:
        yield
    finally:
        if previous is None:os.environ.pop('OMICLASS_BULKRNABERT_PYTHON',None)
        else:os.environ['OMICLASS_BULKRNABERT_PYTHON']=previous
