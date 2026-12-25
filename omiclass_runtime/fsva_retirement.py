"""Verified retirement of completed CV state, only under a global pause.

Receipts and scientific exports remain immutable. Content-addressed certificates
explain deliberately absent dependencies. Unknown/shared recovery owners veto
retirement; no model is unpickled and no fitted method is changed.
"""
from contextlib import contextmanager,ExitStack
from pathlib import Path
import fcntl
import os
import time

from .io import atomic,identity,read,sha256

FORMAT='omiclass-fsva-retirement-v1'
_indices={}
_documents={}


def _version(path):
    s=path.stat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def location(config=None):
    root=config['roots']['artifacts'] if config else os.environ.get('OMICLASS_ARTIFACT_ROOT')
    return Path(root)/'fsva-retirements-v1' if root else None


def _index(config=None):
    base=location(config)
    if base is None:return {'files':{},'attempts':{}}
    path=base/'index.json'
    try:stamp=_version(path)
    except FileNotFoundError:return {'files':{},'attempts':{}}
    prior=_indices.get(str(path))
    if prior and prior[0]==stamp:return prior[1]
    result=read(path)
    if _version(path)!=stamp:raise ValueError('fSVA retirement registry changed during read')
    if len(_indices)>=2:_indices.clear()
    _indices[str(path)]=(stamp,result)
    return result


def _certificate(base,key):
    from omiclass.utils.artifacts import cached_checksum
    if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):
        raise ValueError('Invalid fSVA retirement certificate identity')
    path=base/(key+'.json')
    if cached_checksum(path)!=key:raise ValueError('fSVA retirement certificate changed')
    stamp=_version(path);prior=_documents.get(str(path))
    if prior and prior[0]==stamp:return path,prior[1]
    doc=read(path)
    if _version(path)!=stamp:raise ValueError('fSVA retirement certificate changed during read')
    if doc.get('format')!=FORMAT:raise ValueError('Unknown fSVA retirement certificate')
    if len(_documents)>=2:_documents.clear()
    _documents[str(path)]=(stamp,doc)
    return path,doc


def _anchors(owner):
    from omiclass.utils.artifacts import cached_checksum
    for path,digest in owner['anchors'].items():
        if cached_checksum(path)!=digest:raise ValueError('Retired fSVA owner evidence changed: '+path)


def retired_dependency(attempt,handle):
    """Only absent, exact historical handles for this certified owner qualify."""
    if Path(handle['path']).exists():return False
    base=location()
    if base is None:return False
    index=_index();key=index['files'].get(str(Path(handle['path']).resolve()))
    if not key:return False
    _,doc=_certificate(base,key)
    owner=doc['owners'].get(str(Path(attempt).resolve()))
    path=str(Path(handle['path']).resolve())
    if not owner or owner['dependencies'].get(path)!=handle['sha256']:return False
    if doc['removed'].get(path,{}).get('sha256')!=handle['sha256']:return False
    _anchors(owner)
    return True


def retired_file(config,path,digest,*,verified=None):
    """Continuation still checks every retained witness and original receipt."""
    if Path(path).exists():return False
    base=location(config);key=_index(config)['files'].get(str(Path(path).resolve()))
    if not key:return False
    _,doc=_certificate(base,key)
    if doc['removed'].get(str(Path(path).resolve()),{}).get('sha256')!=digest:return False
    if verified is None or key not in verified:
        for owner in doc['owners'].values():_anchors(owner)
        if verified is not None:verified.add(key)
    return True


def witnesses(attempt):
    base=location()
    if base is None:return []
    index=_index();keys=index['attempts'].get(str(Path(attempt).resolve()),[])
    result=[]
    for key in keys:
        path,doc=_certificate(base,key)
        result.extend([path,*map(Path,doc['owners'][str(Path(attempt).resolve())]['anchors'])])
    return result


@contextmanager
def paused(graph):
    """Never infer liveness from a timestamp or steal a reader's lock."""
    from .pool_queue import directory,execution_identity
    from .pool_continuation import _terminal_reports
    import subprocess
    pool=directory(graph)
    with ExitStack() as stack:
        for path in (pool/('supervisor-'+execution_identity(graph)+'.lock'),
                     Path(graph['config']['roots']['results'])/'.lifecycle.lock',pool/'admission.lock'):
            if not path.exists():continue
            stream=stack.enter_context(path.open('rb'))
            try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise ValueError('Pause supervisor and all workers before fSVA retirement') from exc
        for path in (pool/'claims').glob('*.lock'):
            with path.open('rb') as stream:
                try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError as exc:raise ValueError('Live worker prevents fSVA retirement') from exc
        active=[p for p in (pool/'allocations').glob('*/status.json') if read(p).get('status') in {'running','draining','initializing'}]
        if active:_terminal_reports(graph,active,subprocess.run)
        yield


def _handles(path):
    if not path.is_file():return {}
    rows=read(path).get('dependencies',{})
    values=rows.values() if isinstance(rows,dict) else rows
    return {str(Path(v['path']).resolve()):v['sha256'] for v in values}


def _fitted_roots(path):
    for name in ('preprocessing','stacking-bases','final-fits'):
        root=path/name
        if root.is_symlink():raise ValueError('Disposable execution namespace is symlinked')
        yield root


def _payloads(path):
    # Keep diagnostics, optimizer trial history and stable lock inodes. Only
    # completed cache/checkpoint payloads and their commit markers are retired.
    # Do not walk scientific search/OOF trees just to exclude them afterwards.
    for root in _fitted_roots(path):
        for p in root.rglob('*.joblib'):
            if p.is_file() and not p.is_symlink():
                yield p
                marker=p.parent/'complete.json'
                if marker.is_file():yield marker


def publish(graph,owners,removed,report):
    """Commit existing retirement authority before any unlink; producer bytes stay put."""
    from .pool_queue import execution_identity
    doc=dict(format=FORMAT,created_at=time.time(),execution_identity=execution_identity(graph),
             graph_identity=graph['identity'],owners=owners,removed=removed,
             report={k:v for k,v in report.items() if k!='release'})
    base=location(graph['config']);temporary=base/'pending.json'
    atomic(temporary,doc);key=sha256(temporary);target=base/(key+'.json')
    os.replace(temporary,target)
    import copy
    registry=copy.deepcopy(_index(graph['config']))
    registry['files'].update({p:key for p in removed})
    for p in owners:registry['attempts'].setdefault(p,[]).append(key)
    atomic(base/'index.json',registry)
    return target


def retire(graph,*,execute=False):
    from .storage import validate_managed,verified_exports
    from .pool_index import scope
    from .config import activate
    from .stages import node_directory
    from .pool_queue import execution_identity
    from .provenance import source_inventory
    config=graph['config'];validate_managed(config)
    if source_inventory(config['source_root'])!=graph['source_manifest']:
        raise ValueError('Continue from the reviewed runtime before retiring fSVA state')
    if config.get('recovery'):raise ValueError('Adopted historical roots are read-only; retire only their original managed run')
    if config.get('continuation'):
        from .pool_continuation import guard
        guard(graph)
    with paused(graph),activate(config),scope(graph) as index:
        snapshot=index.snapshot.refresh(verify_all=True)
        digest=index.verification.checksum
        for key,state in snapshot.states.items():
            if state.get('status')=='complete' and key not in snapshot.done:
                raise ValueError('Completed stage failed verification: '+key)
        root=Path(config['roots']['results']);artifacts=Path(config['roots']['artifacts'])
        known={str(node_directory(config,n).resolve()):n for n in graph['nodes']}
        rows=[];protected=set();busy=set();eligible=[]
        for life in root.rglob('lifecycle.json'):
            row=read(life);node=known.get(str(life.parent.resolve()))
            done=bool(node and node['id'] in snapshot.done)
            cache=Path(row['cache']).resolve();checkpoint=Path(row['checkpoint']).resolve()
            for path,key in ((cache,'cache'),(checkpoint,'checkpoints')):
                if not path.is_relative_to(Path(config['roots'][key]).resolve()) or path==Path(config['roots'][key]).resolve():
                    raise ValueError('Recovery cache/checkpoint escapes managed roots')
            row=dict(row,node=node,done=done,cache=cache,checkpoint=checkpoint,life=life)
            if not done:busy.update((str(cache),str(checkpoint)))
            rows.append(row)
        # Every final pin is protected, including other selections and seeds.
        for pin in root.rglob('final_artifact_dependencies.json'):protected.update(_handles(pin))
        owner_pins={}
        for row in rows:
            directory=row['life'].parent
            state=read(directory/'state.json') if (directory/'state.json').is_file() else {}
            receipt_path=state.get('result',{}).get('receipt')
            attempt=Path(read(receipt_path)['attempt']) if receipt_path and row['node'] and row['node']['stage']=='classify' else None
            paths=list(directory.rglob('artifact_dependencies.json'))
            if attempt:paths+=list(attempt.rglob('artifact_dependencies.json'))
            dependencies={}
            for pin in paths:dependencies.update(_handles(pin))
            # Unknown/unfinished owners, or a still-shared recovery cache, veto
            # deletion. Existing shared cache entries may hold opaque handles.
            closed=row['done'] and not any(
                p==Path(b) or p.is_relative_to(Path(b)) or Path(b).is_relative_to(p)
                for p in (row['cache'],row['checkpoint']) for b in busy)
            if not closed:protected.update(dependencies);continue
            if not attempt:protected.update(dependencies);continue
            final=attempt/'final_artifact_dependencies.json'
            worker=read(attempt/'worker_result.json');run=Path(worker['out_dir'])
            if not final.is_file() or not verified_exports(run):
                protected.update(dependencies);continue
            anchors={str(p):digest(p) for p in (directory/'state.json',row['life'],Path(receipt_path),
                attempt/'worker_result.json',final,run/'export_verification.json',*paths)}
            owner_pins[str(attempt.resolve())]=dict(anchors=anchors,dependencies=dependencies)
            eligible.append(row)
        # Protect unregistered journals too; no single graph owns the whole store.
        owned_pins={p for owner in owner_pins.values() for p in owner['anchors']}
        for pin in root.rglob('artifact_dependencies.json'):
            if str(pin) not in owned_pins:protected.update(_handles(pin))
        candidates={p:d for owner in owner_pins.values() for p,d in owner['dependencies'].items()
                    if Path(p).parent==artifacts/'fsva-references' and p not in protected and Path(p).is_file()}
        removed={};owners={};payload_roots=set()
        for attempt,owner in owner_pins.items():
            if not set(owner['dependencies'])&set(candidates):continue
            owners[attempt]=owner
        for row in eligible:
            # A closed shared cache is released as a unit, so it cannot retain
            # a dangling serialized handle to an intentionally retired object.
            if any(str(row['life'].parent/'state.json') in o['anchors'] for o in owners.values()):
                payload_roots.update((row['cache'],row['checkpoint']))
        for path in sorted(payload_roots):
            for p in _payloads(path):
                if str(p) in protected:continue
                removed[str(p.resolve())]=dict(sha256=digest(p),kind='completed_recovery_payload')
        for p,d in candidates.items():removed[p]=dict(sha256=d,kind='cv_reference')
        # Fit-key indices and correction blocks retire together with a reference.
        reference_shas={Path(p).stem for p in candidates}
        block_candidates={};block_protected=set()
        for p in (artifacts/'fsva-correction-indices-v1').glob('*.json'):
            doc=read(p);handles=doc.get('blocks',{}).values()
            import hashlib,json
            content={k:v for k,v in doc.items() if k!='content_sha256'}
            expected=hashlib.sha256(json.dumps(content,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            if doc.get('content_sha256')!=expected:raise ValueError('fSVA correction index changed: '+str(p))
            if doc.get('reference_sha256') in reference_shas:
                removed[str(p.resolve())]=dict(sha256=digest(p),kind='correction_index')
                block_candidates.update({str(Path(h['path']).resolve()):h['sha256'] for h in handles})
            else:block_protected.update(str(Path(h['path']).resolve()) for h in handles)
        for p,d in block_candidates.items():
            if p in protected or p in block_protected:continue
            if Path(p).parent!=artifacts/'fsva-corrected-blocks':raise ValueError('Correction block escapes managed store')
            removed[p]=dict(sha256=d,kind='corrected_block')
        for p in (artifacts/'fsva-fit-keys').glob('*.json'):
            if str(Path(read(p)['path']).resolve()) in candidates:
                removed[str(p.resolve())]=dict(sha256=digest(p),kind='fit_key')
        # Final verification before publishing deletion authority. Never accept
        # corrupted objects merely because their consumer is complete.
        inodes={};logical=0
        for path,row in removed.items():
            p=Path(path)
            if p.is_symlink() or digest(p)!=row['sha256']:raise ValueError('Retirement payload changed: '+path)
            s=p.stat();logical+=s.st_size
            key=(s.st_dev,s.st_ino);entry=inodes.setdefault(key,[s.st_blocks*512,s.st_nlink,0]);entry[2]+=1
        report=dict(dry_run=not execute,completed_configurations=len(owners),
            references=sum(r['kind']=='cv_reference' for r in removed.values()),
            corrected_blocks=sum(r['kind']=='corrected_block' for r in removed.values()),files=len(removed),
            logical_bytes=logical,estimated_reclaimable_bytes=sum(b for b,n,c in inodes.values() if c>=n),
            accounting='NFS st_blocks estimate; actual physical reclamation must be measured with filesystem available capacity',
            retained_reason='Final inference pins, unfinished owners, unknown owners and still-shared caches are retained',
            release=removed)
        if not execute or not removed:return report
        target=publish(graph,owners,removed,report)
        # Commit markers disappear before their payloads; all lock files remain.
        for path in sorted(removed,key=lambda p:(Path(p).name!='complete.json',p)):
            Path(path).unlink(missing_ok=True)
        report['certificate']=str(target)
        return report
