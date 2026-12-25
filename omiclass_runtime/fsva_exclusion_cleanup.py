"""Paused, planned retirement of excluded fSVA execution state; never delete exports.

Opaque shared caches, scientific search/OOF evidence and receipt-bound results
are retained. Only explicitly owned references/blocks and exclusive disposable
fitted-state payloads qualify. No model or cache is unpickled to infer ownership.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from .io import atomic,identity,read,sha256
from .pool_verify import Verification,generation
from .fsva_retirement import paused,publish,retired_file,_handles,_payloads,_fitted_roots
from .shared_fs import walk_error,retry_read

FORMAT='omiclass-excluded-fsva-cleanup-v1'


@retry_read
def _directory_version(path):
    from .verification_cache import filesystem
    s=Path(path).stat()
    return [filesystem(Path(path),s.st_dev),s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def _history(graph,digest):
    from .cli import checked_graph
    nodes={n['id']:n for n in graph['nodes']};binding=graph['config']['continuation'];seen=set()
    while binding:
        if binding['manifest'] in seen:raise ValueError('Cyclic cleanup provenance')
        seen.add(binding['manifest'])
        if digest(binding['manifest'])!=binding['sha256']:raise ValueError('Cleanup producer certificate changed')
        doc=read(binding['manifest']);plan=doc['producer_plan']
        if digest(plan['path'])!=plan['sha256']:raise ValueError('Cleanup producer manifest changed')
        producer=checked_graph(plan['path'])
        if (producer['config']['roots']!=graph['config']['roots'] or
                producer['config']['run_tag']!=graph['config']['run_tag']):
            raise ValueError('Cleanup history uses different durable roots or run tag')
        for node in producer['nodes']:
            if node['id'] in nodes and nodes[node['id']]!=node:raise ValueError('Ambiguous cleanup owner identity')
            nodes[node['id']]=node
        binding=doc.get('parent')
    return nodes


def _discover(root):
    directories={};pins=[];lives=[];serialized=[]
    for base,dirs,files in os.walk(root,followlinks=False,onerror=walk_error):
        base=Path(base)
        if any((base/name).is_symlink() for name in dirs):
            raise ValueError('Unverifiable symlinked result directory during cleanup: '+str(base))
        directories[str(base)]=_directory_version(base)
        for name in files:
            p=base/name
            if name in {'artifact_dependencies.json','final_artifact_dependencies.json'} or name.endswith('.shared_artifacts.json'):
                if p.is_symlink():raise ValueError('Symlinked dependency journal')
                pins.append(p)
            elif name=='lifecycle.json':lives.append(p)
            elif name.endswith(('.joblib','.pkl','.pickle','.npz')):
                if p.is_symlink():raise ValueError('Unverifiable symlinked scientific export')
                serialized.append(p)
    return directories,pins,lives,serialized


@retry_read
def _plan(graph):
    from .benchmark_selection import is_fsva
    from .pool_continuation import guard,certificate
    from .pool_queue import execution_identity
    from .stages import node_directory
    cfg=graph['config'];guard(graph)
    doc=certificate(graph)
    if not doc.get('benchmark_selection',{}).get('exclude_fsva') or any(is_fsva(n) for n in graph['nodes']):
        raise ValueError('Cleanup requires verified exclusion of every non-CLL fSVA stage')
    verifier=Verification(graph);digest=verifier.checksum
    history=_history(graph,digest);current={n['id'] for n in graph['nodes']}
    root=Path(cfg['roots']['results']).resolve();art=Path(cfg['roots']['artifacts']).resolve()
    directories,pins,lives,serialized=_discover(root)
    known={str(node_directory(cfg,n).resolve()):n for n in history.values()}
    owners={};scopes={};rows=[];anchors={}
    retained_outputs=set()
    for node in history.values():
        if not is_fsva(node):
            retained_outputs.add(str(node_directory(cfg,node).resolve()))
            if node.get('seed_root') and node.get('lane'):
                retained_outputs.add(str((Path(node['seed_root'])/node['lane']/node['key']).resolve()))
    protected=set();other_protected=set();expected={}
    for pin in pins:
        anchors[str(pin)]=digest(pin)
        for path,value in _handles(pin).items():
            if path in expected and expected[path]!=value:raise ValueError('Conflicting fSVA dependency checksums')
            expected[path]=value
    for life in lives:
        row=read(life);node=known.get(str(life.parent.resolve()))
        paths={}
        for name,kind in (('cache','cache'),('checkpoint','checkpoints')):
            path=Path(row[name]);allowed=Path(cfg['roots'][kind]).resolve()
            if path.is_symlink() or not path.resolve().is_relative_to(allowed) or path.resolve()==allowed:
                raise ValueError('Cleanup lifecycle escapes managed execution roots')
            paths[name]=path.resolve()
        excluded=bool(node and is_fsva(node) and node['id'] not in current)
        rows.append(dict(paths,excluded=excluded))
        if not excluded:
            state=life.parent/'state.json'
            receipt=read(state).get('result',{}).get('receipt') if state.is_file() else None
            if node and not is_fsva(node) and receipt and Path(receipt).is_file():
                if Path(receipt).parent.resolve().is_relative_to(root):retained_outputs.add(str(Path(receipt).parent.resolve()))
                attempt=read(receipt).get('attempt')
                if attempt and Path(attempt).resolve().is_relative_to(root):retained_outputs.add(str(Path(attempt).resolve()))
            continue
        state=life.parent/'state.json';bound={str(life):digest(life)}
        if state.is_file():bound[str(state)]=digest(state)
        record=read(state) if state.is_file() else {};receipt=record.get('result',{}).get('receipt')
        if receipt:
            bound[receipt]=digest(receipt);attempt=read(receipt).get('attempt')
            if attempt:
                if not Path(attempt).resolve().is_relative_to(root):raise ValueError('Excluded receipt escapes result root')
                scopes[str(Path(attempt).resolve())]=dict(anchors=dict(bound),dependencies={})
        anchors.update(bound)
        scopes[str(life.parent.resolve())]=dict(anchors=dict(bound),dependencies={})
        if node.get('seed_root') and node.get('lane'):
            job=Path(node['seed_root'])/node['lane']/node['key']
            if not job.resolve().is_relative_to(root):raise ValueError('Excluded attempt escapes result root')
            for attempt in job.glob('attempt_*'):
                request=attempt/'request.json'
                if not request.is_file():continue
                request_doc=read(request)
                if (request_doc.get('job',{}).get('id')!=node['key'] or
                        not is_fsva(dict(task=node['task'],job=request_doc['job']))):
                    raise ValueError('Excluded fSVA attempt has a different scientific configuration')
                scopes[str(attempt.resolve())]=dict(anchors=dict(bound,**{str(request):digest(request)}),dependencies={})
    def owner_for(path):
        return next((str(p) for p in path.parents if str(p) in scopes),None)
    exported={owner_for(p) for p in serialized};finalized=set()
    opaque=any(owner_for(p) is None and not any(str(q) in retained_outputs for q in p.parents) for p in serialized)
    for pin in pins:
        owner=owner_for(pin)
        deps=_handles(pin)
        final=pin.name!='artifact_dependencies.json'
        if final or owner is None:
            protected.update(deps)
            if not final:other_protected.update(deps)
        if owner:
            scopes[owner]['dependencies'].update(deps)
            scopes[owner]['anchors'][str(pin)]=digest(pin)
            if final:finalized.add(owner)
    # If an older/incomplete export lacks the final-pin protocol, do not guess
    # which execution references it serialized. Preserve that owner's full set.
    for owner,row in scopes.items():
        if owner in exported and owner not in finalized:
            protected.update(row['dependencies']);other_protected.update(row['dependencies'])
        owners[owner]=row
    owned={p:d for row in owners.values() for p,d in row['dependencies'].items()
           if Path(p).parent==art/'fsva-references'}
    if opaque:
        # An unregistered pickle can hide arbitrary handles. Neither the absence
        # of a journal nor filename guessing proves its dependencies disposable.
        protected.update(owned);other_protected.update(owned)
    def handles(value):
        if isinstance(value,dict):
            if isinstance(value.get('path'),str) and isinstance(value.get('sha256'),str):yield value
            for child in value.values():yield from handles(child)
        elif isinstance(value,list):
            for child in value:yield from handles(child)
    pending=list(protected);seen=set()
    while pending:
        path=pending.pop();p=Path(path)
        if path in seen or p.suffix!='.json' or not p.is_relative_to(art):continue
        seen.add(path)
        if digest(path)!=expected[path]:raise ValueError('Protected dependency metadata changed: '+path)
        value=read(path)
        children=list(handles(value))
        if p.parent==art/'fsva-correction-indices-v1' and value.get('reference_sha256'):
            sha=value['reference_sha256'];children.append(dict(path=str(art/'fsva-references'/(sha+'.joblib')),sha256=sha))
        for handle in children:
            child=str(Path(handle['path']).resolve());sha=handle['sha256']
            if child in expected and expected[child]!=sha:raise ValueError('Conflicting transitive dependency checksum')
            expected[child]=sha
            if child not in protected:protected.add(child);pending.append(child)
            if path in other_protected:other_protected.add(child)
    # Final-model dependencies must exist. Legitimate previous CV retirements
    # remain accepted only through their checksum-bound retirement authority.
    retired=set()
    for path in protected:
        if Path(path).parent not in {art/'fsva-references',art/'fsva-corrected-blocks'}:continue
        if not Path(path).exists() and path in other_protected and retired_file(cfg,path,expected[path],verified=retired):continue
        if digest(path)!=expected[path]:raise ValueError('Protected fSVA dependency changed: '+path)
    removed={}
    def add(path,sha,kind):
        path=Path(path)
        if str(path.resolve()) in protected or not path.exists():return
        if path.is_symlink() or not path.is_file():raise ValueError('Cleanup candidate is not a regular file')
        if digest(path)!=sha:raise ValueError('Cleanup candidate checksum changed: '+str(path))
        removed[str(path.resolve())]=dict(sha256=sha,kind=kind,generation=generation(path))
    for path,sha in owned.items():add(path,sha,'excluded_cv_reference')
    owned_shas={Path(p).stem for p in owned if p not in other_protected}
    blocks={};blocked_blocks=set()
    for path in (art/'fsva-correction-indices-v1').glob('*.json'):
        value=read(path);body={k:v for k,v in value.items() if k!='content_sha256'}
        sealed=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if value.get('content_sha256')!=sealed:raise ValueError('Invalid fSVA correction index: '+str(path))
        handles={str(Path(h['path']).resolve()):h['sha256'] for h in value.get('blocks',{}).values()}
        if value.get('reference_sha256') in owned_shas:
            add(path,digest(path),'excluded_correction_index');blocks.update(handles)
        else:blocked_blocks.update(handles)
    for path,sha in blocks.items():
        if Path(path).parent!=art/'fsva-corrected-blocks':raise ValueError('Correction block escapes artifact store')
        if path not in blocked_blocks:add(path,sha,'excluded_corrected_block')
    for path in (art/'fsva-fit-keys').glob('*.json'):
        handle=read(path)
        if handle.get('sha256') in owned_shas and str(Path(handle['path']).resolve()) in owned:
            add(path,digest(path),'excluded_fit_key')
    # Protect future as well as current recovery roots of retained stages.
    busy=[p for row in rows if not row['excluded'] for p in (row['cache'],row['checkpoint'])]
    for node in graph['nodes']:
        base=Path(cfg['roots']['cache'])/cfg['run_tag']/node['task']/str(node['seed'])
        busy.append(base/node.get('lane','shared'))
        busy.append(Path(cfg['roots']['checkpoints'])/cfg['run_tag']/node['task']/str(node['seed'])/identity(node['key']))
    busy_set={str(p) for p in busy};busy_parents={str(q) for p in busy for q in p.parents}
    for row in rows:
        if not row['excluded'] or opaque:continue
        for path in (row['cache'],row['checkpoint']):
            if str(path) in busy_parents or str(path) in busy_set or any(str(p) in busy_set for p in path.parents):continue
            for payload in _payloads(path):
                if payload.name!='value.joblib':continue
                marker=payload.parent/'complete.json';sha=digest(payload)
                if str(payload.resolve()) in protected or str(marker.resolve()) in protected:continue
                if marker.is_file() and read(marker).get('sha256')!=sha:
                    raise ValueError('Excluded recovery payload checksum changed: '+str(payload))
                add(payload,sha,'excluded_fitted_state')
                if marker.is_file():add(marker,digest(marker),'excluded_commit_marker')
            for disposable in _fitted_roots(path):
                for temporary in disposable.rglob('value.*.tmp'):
                    add(temporary,digest(temporary),'excluded_uncommitted_payload')
    inodes={};logical=0
    for path in removed:
        stat=Path(path).stat();logical+=stat.st_size
        row=inodes.setdefault((stat.st_dev,stat.st_ino),[stat.st_blocks*512,stat.st_nlink,0]);row[2]+=1
    summary=dict(dry_run=True,files=len(removed),logical_bytes=logical,
        estimated_reclaimable_bytes=sum(b for b,n,c in inodes.values() if c>=n),
        accounting='Logical bytes and NFS st_blocks estimates; actual change is measured using filesystem available capacity',
        references=sum(r['kind']=='excluded_cv_reference' for r in removed.values()),
        corrected_blocks=sum(r['kind']=='excluded_corrected_block' for r in removed.values()),
        protected_references=len(set(owned)&protected),
        unowned_reference_objects=sum(str(p.resolve()) not in owned for p in (art/'fsva-references').glob('*.joblib')),
        unregistered_serialized_outputs=opaque,
        retained_reason='Final/export pins, retained/unknown owners, opaque shared caches, scientific search/OOF evidence and receipt-bound files are preserved')
    return dict(format=FORMAT,graph_identity=graph['identity'],execution_identity=execution_identity(graph),
        owners=owners,removed=removed,anchors=anchors,directories=directories,report=summary)


def cleanup(graph,plan_path,*,execute=False,settle_seconds=90):
    from .config import activate
    from .storage import validate_managed
    from .pool_continuation import guard
    from .provenance import source_inventory
    cfg=graph['config'];validate_managed(cfg,include_scratch=False);plan_path=Path(plan_path)
    if not any(plan_path.resolve().is_relative_to(Path(cfg['roots'][key]).resolve()) for key in ('logs','intermediates')):
        raise ValueError('Save cleanup plans under this run\'s logs or intermediates root')
    if source_inventory(cfg['source_root'])!=graph['source_manifest']:raise ValueError('Continue to the reviewed runtime before cleanup')
    if cfg.get('recovery'):raise ValueError('Adopted historical roots are read-only')
    with paused(graph),activate(cfg):
        if not plan_path.exists():
            if execute:raise ValueError('Preview and save the cleanup plan before execution')
            plan=_plan(graph);plan['identity']=identity(plan);atomic(plan_path,plan)
        plan=read(plan_path)
        if (plan.get('format')!=FORMAT or plan.get('graph_identity')!=graph['identity'] or
            plan.get('identity')!=identity({k:v for k,v in plan.items() if k!='identity'})):
            raise ValueError('Cleanup plan identity or scientific graph changed')
        report=dict(plan['report'],plan=str(plan_path),plan_sha256=sha256(plan_path))
        if not execute:return report
        guard(graph)
        audit=plan_path.with_name(plan_path.name+'.execution.json')
        if audit.exists() and read(audit).get('plan_sha256')!=report['plan_sha256']:
            raise ValueError('Cleanup execution receipt belongs to a different plan')
        if audit.exists() and read(audit).get('complete'):
            if any(Path(p).exists() for p in plan['removed']):raise ValueError('Completed cleanup has remaining payloads')
            return read(audit)['report']
        verifier=Verification(graph)
        anchors=dict(plan['anchors'])
        for owner in plan['owners'].values():anchors.update(owner['anchors'])
        for path,sha in anchors.items():
            if verifier.checksum(path)!=sha:raise ValueError('Cleanup dependency journal changed: '+path)
        for path,version in plan['directories'].items():
            if _directory_version(path)!=version:raise ValueError('Scientific result directory changed since cleanup preview: '+path)
        retired=set()
        for path,row in plan['removed'].items():
            p=Path(path)
            namespaces={'excluded_cv_reference':'fsva-references','excluded_corrected_block':'fsva-corrected-blocks',
                'excluded_correction_index':'fsva-correction-indices-v1','excluded_fit_key':'fsva-fit-keys'}
            kind=row.get('kind')
            if kind in namespaces:
                allowed=p.parent==Path(cfg['roots']['artifacts']).resolve()/namespaces[kind]
            elif kind in {'excluded_fitted_state','excluded_commit_marker','excluded_uncommitted_payload'}:
                allowed=any(p.is_relative_to(Path(cfg['roots'][key]).resolve()) for key in ('cache','checkpoints'))
            else:allowed=False
            if not allowed or str(p.resolve())!=path:raise ValueError('Cleanup plan escapes approved execution namespaces: '+path)
            if not p.exists():
                if retired_file(cfg,path,row['sha256'],verified=retired):continue
                raise ValueError('Cleanup candidate disappeared without retirement authority: '+path)
            if p.is_symlink() or verifier.checksum(path)!=row['sha256']:raise ValueError('Cleanup payload changed: '+path)
        root=cfg['roots']['artifacts']
        state=read(audit) if audit.exists() else dict(available_before=shutil.disk_usage(root).free,plan_sha256=report['plan_sha256'])
        report.update(dry_run=False,available_before=state['available_before'])
        if not plan['removed']:
            available=shutil.disk_usage(root).free
            report.update(available_after=available,filesystem_available_delta_bytes=available-state['available_before'],files_unlinked_this_execution=0)
            atomic(audit,dict(state,complete=True,report=report));return report
        from .fsva_retirement import _certificate,_index,location
        saved=state.get('certificate')
        key=Path(saved).stem if saved else _index(cfg)['files'].get(next(iter(plan['removed'])))
        certificate=None
        if key:
            path,authority=_certificate(location(cfg),key)
            matching=(authority.get('graph_identity')==graph['identity'] and authority['owners']==plan['owners'] and
                authority['removed']==plan['removed'] and authority['report'].get('plan_sha256')==report['plan_sha256'])
            if saved and (Path(saved)!=path or not matching):raise ValueError('Cleanup execution authority changed')
            if matching:certificate=path
        if certificate is None:
            certificate=publish(graph,plan['owners'],plan['removed'],dict(report,plan_sha256=report['plan_sha256']))
        state.update(certificate=str(certificate));atomic(audit,state)
        deleted=0
        for path in sorted(plan['removed'],key=lambda p:(Path(p).name!='complete.json',p)):
            p=Path(path)
            if p.exists():p.unlink();deleted+=1
        before=time.monotonic();last=None;stable=0
        while True:
            available=shutil.disk_usage(root).free
            stable=stable+1 if available==last else 0;last=available
            if (available>state['available_before'] and stable>=2) or time.monotonic()-before>=settle_seconds:break
            time.sleep(min(5,max(0,settle_seconds-(time.monotonic()-before))))
        report.update(certificate=str(certificate),files_unlinked_this_execution=deleted,
            available_after=available,filesystem_available_delta_bytes=available-state['available_before'],
            accounting='Observed filesystem available-capacity change; NFS may delay reclamation and concurrent external writes affect attribution')
        guard(graph)
        atomic(audit,dict(state,complete=True,report=report))
        return report
