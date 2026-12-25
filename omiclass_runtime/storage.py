"""Read-only accounting and conservative cleanup of explicitly managed NEW runs."""
import fcntl
import os
from pathlib import Path
import shutil
import time

from .io import atomic,read,sha256


def measure(path):
    logical=allocated=files=0;inodes=set();errors=[]
    root=Path(path)
    if not root.exists():return dict(logical_bytes=0,allocated_bytes=0,files=0,errors=[])
    for base,dirs,names in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if not Path(base,d).is_symlink()]
        for name in names:
            p=Path(base,name)
            try:
                if p.is_symlink():continue
                st=p.stat();files+=1;logical+=st.st_size
                key=(st.st_dev,st.st_ino)
                if key not in inodes:allocated+=st.st_blocks*512;inodes.add(key)
            except OSError as exc:errors.append(str(exc))
    return dict(logical_bytes=logical,allocated_bytes=allocated,files=files,errors=errors)


def report(config,graph=None):
    result=dict(version=1,measurement='current retained files; not historical peak',roots={})
    for key in ('results','intermediates','artifacts','cache','checkpoints','scratch','logs'):
        result['roots'][key]=measure(config['roots'][key])
    if graph:
        from .stages import node_directory
        result['jobs']=[]
        for node in graph['nodes']:
            directory=node_directory(config,node)
            if directory.exists():
                row=dict(task=node['task'],seed=node['seed'],stage=node['stage'],configuration=node['key'],
                         record=measure(directory))
                life=directory/'lifecycle.json'
                if life.is_file():
                    for kind in ('checkpoint','cache','logs'):
                        row[kind]=measure(read(life)[kind])
                result['jobs'].append(row)
        result['job_scope']='shared cache rows may overlap; root totals count hardlink inodes once per root'
    return result


def validate_managed(config,*,include_scratch=True):
    root=Path(config['roots']['results']).resolve()
    marker=root/'.omiclass-runtime-v1.json'
    if not marker.is_file() or read(marker)!=dict(version=1,roots=config['roots'],fresh_cluster_runs=True):
        raise ValueError('Cleanup refuses unregistered/historical result roots')
    for key in ('artifacts','cache','checkpoints','intermediates','logs')+(('scratch',) if include_scratch else ()):
        p=Path(config['roots'][key]).resolve()
        binding=p/'.omiclass-runtime-owner.json'
        if not binding.is_file() or read(binding)!=dict(results=str(root),version=1):
            raise ValueError('Cleanup root ownership mismatch: '+key)


def verified_exports(run):
    """All saved candidates must have been reloaded and used successfully."""
    run=Path(run);certificate=run/'export_verification.json'
    spec=run/('foundation.json' if (run/'foundation.json').is_file() else 'classification.json')
    if not certificate.is_file():return False
    cert=read(certificate)
    if spec.is_file():models=read(spec).get('models',{})
    else:
        # Ordinary native API runs predate classification.json. Their complete
        # export certificate and successful leaderboard rows bind every saved
        # candidate, including the selected stack and its inference references.
        import csv
        board=run/'leaderboard.csv'
        if not board.is_file():return False
        with board.open(newline='') as stream:
            names={r['model'] for r in csv.DictReader(stream) if r.get('status','ok')=='ok'}
        if set(cert)!=names:return False
        models={name:row.get('path','') for name,row in cert.items()}
    if not models or set(cert)!=set(models):return False
    for name,relative in models.items():
        row=cert[name];path=run/relative
        if not path.resolve().is_relative_to(run.resolve()) or path.resolve()==run.resolve():return False
        if not (row.get('loaded') and row.get('predicted') and row.get('sample_ids') and
                row.get('refitted') is False and row.get('max_probability_difference') is not None and
                row['max_probability_difference']<=1e-12 and path.is_file() and row.get('sha256')==sha256(path)):
            return False
    return True


def cleanup(config,graph,*,execute=False,policy=None):
    """Keep all scientific outputs and immutable dependencies; release only
    checkpoint/cache trees outside receipt inventories for certified consumers.

    Global immutable-object GC is deliberately fail-closed: it cannot be inferred
    from one seed's journals. No model, report, split, input or stable lock moves.
    """
    from .stages import node_directory
    validate_managed(config)
    policy=policy or config['retention']
    result=dict(policy=policy,dry_run=not execute,release=[],retained=[],reclaimable_bytes=0)
    if policy not in ('full','resume','prediction'):raise ValueError('Unknown retention policy')
    if policy!='prediction':return result
    root=Path(config['roots']['results'])
    # Must be exclusive even for planning: no producer may add a new dependency
    # between checking pins and deleting. Existing workers hold a shared lock.
    with (root/'.lifecycle.lock').open('a+b') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise ValueError('Workers still use this installation; cleanup deferred') from exc
        protected=set();candidates=set();owners={};abandoned=[]
        for node in graph['nodes']:
            directory=node_directory(config,node);life=directory/'lifecycle.json';state=directory/'state.json'
            if not life.is_file():continue
            record=read(life)
            complete=state.is_file() and read(state).get('status')=='complete'
            if complete and node['stage']=='classify':
                result_doc=read(state).get('result',{})
                receipt_path=result_doc.get('receipt')
                if not receipt_path or sha256(receipt_path)!=result_doc['sha256']:
                    complete=False
                else:
                    from .catalogue import bootstrap
                    bootstrap(config)
                    from _shared.verification import verify_receipt
                    receipt=read(receipt_path)
                    complete=verify_receipt(receipt,receipt.get('fingerprint'))[0]
                    if complete:
                        run=Path(read(Path(receipt['attempt'])/'worker_result.json')['out_dir'])
                        complete=verified_exports(run)
                    if complete:
                        current=Path(receipt['attempt'])
                        abandoned.extend((p,node['id']) for p in current.parent.glob('attempt_*')
                            if p.is_dir() and p!=current and not (p/'worker_result.json').exists())
            if complete and node['stage']=='core':
                result_doc=read(state).get('result',{});receipt_path=result_doc.get('receipt')
                complete=bool(receipt_path and Path(receipt_path).is_file() and sha256(receipt_path)==result_doc.get('sha256'))
                if complete:
                    receipt=read(receipt_path)
                    complete=all(Path(p).is_file() and sha256(p)==h for p,h in receipt['files'].items()) and verified_exports(receipt['out_dir'])
            if complete and node['stage']=='predict':
                doc=read(state).get('result',{});receipt_path=doc.get('receipt')
                complete=bool(receipt_path and Path(receipt_path).is_file() and sha256(receipt_path)==doc.get('sha256'))
                if complete:
                    output=Path(receipt_path).parent;receipt=read(receipt_path)
                    complete=all((output/p).is_file() and sha256(output/p)==h for p,h in receipt['artifacts'].items())
                    if complete:
                        abandoned.extend((p,node['id']) for p in output.parent.glob(output.name+'.interrupted-*') if p.is_dir())
            for key in ('checkpoint','cache'):
                path=Path(record[key]).resolve();allowed=Path(config['roots']['checkpoints' if key=='checkpoint' else 'cache']).resolve()
                if path==allowed or not path.is_relative_to(allowed) or path.is_symlink():
                    raise ValueError('Lifecycle record escapes managed root')
                owners.setdefault(str(path),[]).append(node['id'])
                if complete:candidates.add(str(path))
                else:protected.add(str(path))
        # Include ALL run records, including nodes absent from a filtered graph.
        selected_directories={node_directory(config,n).resolve() for n in graph['nodes']}
        for p in root.rglob('lifecycle.json'):
            state=p.parent/'state.json'
            if p.parent.resolve() not in selected_directories or not state.is_file() or read(state).get('status')!='complete':
                d=read(p);protected.update(d[k] for k in ('checkpoint','cache'))
        # Any serialized handle/journal pin to a proposed tree prevents release.
        # Journals are data, never unpickle an arbitrary model to infer reachability.
        pins=set()
        def walk(value):
            if isinstance(value,dict):
                if isinstance(value.get('path'),str):pins.add(value['path'])
                for v in value.values():walk(v)
            elif isinstance(value,list):
                for v in value:walk(v)
        for base in (root,Path(config['roots']['artifacts'])):
            for pattern in ('*artifact_dependencies.json','*.shared_artifacts.json','shared_cache.json'):
                for p in base.rglob(pattern):walk(read(p))
        for candidate in sorted(candidates):
            path=Path(candidate)
            pinned=any(Path(p).resolve().is_relative_to(path) for p in pins)
            if candidate in protected or pinned:
                result['retained'].append(dict(path=candidate,reason='recovery or dependency pin'));continue
            if not path.exists():continue
            # Lock files must retain their inodes. Delete payloads and their
            # completion marker together; leave all directories/locks in place.
            files=[p for p in path.rglob('*') if p.is_file() and not p.is_symlink() and
                   p.name not in ('lock',) and not p.name.endswith('.lock')]
            bytes=sum(p.stat().st_blocks*512 for p in files)
            result['release'].append(dict(path=candidate,bytes=bytes,files=len(files),owners=owners[candidate]))
            result['reclaimable_bytes']+=bytes
            if execute:
                # First invalidate entries so an unexpected interruption never
                # leaves a completion marker pointing to a deleted payload.
                files.sort(key=lambda p:(p.name!='complete.json',str(p)))
                for p in files:p.unlink()
        for path,owner in abandoned:
            resolved=path.resolve()
            if path.is_symlink() or not resolved.is_relative_to(root.resolve()):continue
            if any(Path(p).resolve().is_relative_to(resolved) for p in pins):continue
            data=measure(path)
            result['release'].append(dict(path=str(path),bytes=data['allocated_bytes'],files=data['files'],
                artifact_type='uncertified abandoned attempt after verified successor',owners=[owner]))
            result['reclaimable_bytes']+=data['allocated_bytes']
            if execute:shutil.rmtree(path)
        # Unpublished preparation/extraction directories are never scientific
        # dependencies. Only this installation's fresh roots are traversed and
        # the exclusive lifecycle lock proves no portable producer is using them.
        # Full policy returned above, preserving all debugging material.
        for base in (root,Path(config['roots']['artifacts'])):
            for pattern in ('.shared-pending-*','.pending-*'):
                for path in sorted(base.rglob(pattern)):
                    if not path.is_dir() or path.is_symlink():continue
                    if any(Path(p).resolve().is_relative_to(path.resolve()) for p in pins):continue
                    data=measure(path)
                    result['release'].append(dict(path=str(path),bytes=data['allocated_bytes'],files=data['files'],
                        artifact_type='unpublished temporary directory',owners=[]))
                    result['reclaimable_bytes']+=data['allocated_bytes']
                    if execute:shutil.rmtree(path)
        if execute:
            atomic(root/('.cleanup-'+str(time.time_ns())+'.json'),result)
    result['reclaimable_measurement']='estimated allocated bytes; shared hardlinks can reduce physical reclamation'
    return result
