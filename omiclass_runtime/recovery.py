"""Read-only legacy cache bridge with live scientific-payload witnesses.

An inventory is not a reuse certificate. Every hit requires the exact historical
key recomputed from the current actual data/labels/parameters, the old library
identity reconstructed in the current environment, and an unchanged payload.
Only a new-root provenance record is written. No old locks are acquired.
"""
import ast
import copy
import hashlib
import importlib.metadata
import io
import json
import os
import re
import subprocess
import types
from pathlib import Path

from .config import source_root as configured_source_root
from .io import atomic, identity, read, sha256

FORMAT='omiclass-recovery-v1'
_loaded={}


class GitSource:
    """Read immutable historical blobs without checkout, extraction or fetching."""
    def __init__(self, repository, commit, tree=None):
        self.root=Path(repository).resolve()
        if not re.fullmatch(r'[0-9a-fA-F]{7,64}',commit):
            raise ValueError('Historical source requires a Git commit hash')
        self.commit=self._git('rev-parse','--verify',commit+'^{commit}').decode().strip()
        self.tree=self._git('rev-parse','--verify',self.commit+'^{tree}').decode().strip()
        if tree is not None and self.tree!=tree:raise ValueError('Historical Git tree differs')
        self.entries={};self.contents={}
        for row in self._git('ls-tree','-r','-z','--full-tree',self.commit).split(b'\0'):
            if row:
                header,name=row.split(b'\t',1)
                self.entries[os.fsdecode(name)]=header.decode().split()
        names=[p for p in self.entries if
               (p.startswith(('omiclass/','omiclass_runtime/','full_runs/')) and p.endswith(('.py','.R')))
               or p=='api.py' or p.startswith(('full_runs/config/','installation/locks/linux-64/'))]
        self._load(names)

    def _git(self,*args,input=None):
        env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_NO_REPLACE_OBJECTS='1',GIT_NO_LAZY_FETCH='1')
        result=subprocess.run(['git','--no-replace-objects','-C',str(self.root),*args],
                              input=input,capture_output=True,env=env,timeout=60)
        if result.returncode:
            raise ValueError('Historical Git objects unavailable: '+result.stderr.decode(errors='replace').strip())
        return result.stdout

    def _load(self,names):
        for name in names:
            if name not in self.entries:raise ValueError('Historical Git source missing: '+name)
            mode,kind,_=self.entries[name]
            if mode not in {'100644','100755'} or kind!='blob':
                raise ValueError('Historical Git source is not a regular blob: '+name)
        data=io.BytesIO(self._git('cat-file','--batch',input=''.join(self.entries[n][2]+'\n' for n in names).encode()))
        for name in names:
            oid=self.entries[name][2];header=data.readline().decode().split()
            if len(header)!=3 or header[:2]!=[oid,'blob']:
                raise ValueError('Historical Git blob unavailable: '+name)
            size=int(header[2]);content=data.read(size)
            digest=hashlib.new('sha1' if len(oid)==40 else 'sha256')
            digest.update(b'blob '+str(size).encode()+b'\0'+content)
            if len(content)!=size or data.read(1)!=b'\n' or digest.hexdigest()!=oid:
                raise ValueError('Historical Git blob checksum differs: '+name)
            self.contents[name]=content

    def read(self,name):
        if name not in self.contents:self._load([name])
        return self.contents[name]

    def inventory(self):
        return {p:hashlib.sha256(self.read(p)).hexdigest() for p in sorted(self.entries) if
                p.startswith('omiclass/') and p.endswith(('.py','.R')) or
                p.startswith('omiclass_runtime/') and p.endswith('.py') or
                p in {'full_runs/tools/bulkrnabert_attention.py','full_runs/tools/bulkrnabert_cuda_python.py'} or
                p.startswith('installation/locks/linux-64/')}

    def verify(self,expected):
        for name,digest in expected.items():
            if hashlib.sha256(self.read(name)).hexdigest()!=digest:
                raise ValueError('Historical Git source checksum differs: '+name)

    def descriptor(self):
        return dict(repository=str(self.root),commit=self.commit,tree=self.tree)


class _GitPath:
    """Code-only Path view for the unmodified historical identity function.

    Scientific resource paths and installed-library paths still use real Path.
    No historical source is imported or written into the active filesystem.
    """
    def __init__(self,source,path):self.source=source;self.path=Path(path)
    def resolve(self):return self
    @property
    def parents(self):return [_GitPath(self.source,p) for p in self.path.parents]
    @property
    def parent(self):return _GitPath(self.source,self.path.parent)
    def rglob(self,pattern):
        return (_GitPath(self.source,self.source.root/p) for p in self.source.entries
                if (self.source.root/p).is_relative_to(self.path) and Path(p).match(pattern))
    def read_bytes(self):return self.source.read(self.path.relative_to(self.source.root).as_posix())
    def relative_to(self,other):return self.path.relative_to(other.path)
    def __lt__(self,other):return self.path<other.path
    def __str__(self):return str(self.path)


def source_inventory(root):
    if isinstance(root,GitSource):return root.inventory()
    root=Path(root)
    paths=[*(root/'omiclass').rglob('*.py'),*(root/'omiclass').rglob('*.R'),
           *(root/'omiclass_runtime').rglob('*.py')]
    paths += [root/'full_runs/tools'/name for name in
              ('bulkrnabert_attention.py','bulkrnabert_cuda_python.py')]
    paths += list((root/'installation/locks/linux-64').glob('*'))
    return {str(p.relative_to(root)):sha256(p) for p in sorted(paths) if p.is_file()}


def legacy_functions(source):
    """Load only the two frozen pure identity functions, never run old training."""
    historical=source if isinstance(source,GitSource) else None
    path=(historical.root if historical else Path(source))/'omiclass/train/execution.py'
    text=historical.read('omiclass/train/execution.py').decode() if historical else path.read_text()
    tree=ast.parse(text)
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and
               node.name in {'scientific','source_identity'}]
    if len(functions)!=2:raise ValueError('Unsupported historical cache implementation')
    import hashlib
    namespace=dict(Path=Path,os=os,json=json,hashlib=hashlib,__file__=str(path),
                   _identity=None,_identity_context=None,_resource_hashes={},digest=sha256)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec'),namespace)
    if historical:
        if os.environ.get('OMICLASS_EXECUTION_COMPATIBILITY'):
            raise ValueError('Do not combine Git recovery with source-identity overrides')
        # Give only source_identity a Git-backed code path. The scientific()
        # function keeps real filesystem hashing/stat for input/asset integrity.
        globals_=dict(namespace,Path=lambda p:_GitPath(historical,p) if str(p)==str(path) else Path(p))
        namespace['source_identity']=types.FunctionType(namespace['source_identity'].__code__,globals_)
    return namespace


def cache_inventory(archive,run,source,locations=None, historical=None):
    """Reuse a verified transfer inventory; check actual marker/payload on use.

    This avoids hundreds of thousands of NFS opens just to rediscover filenames
    whose source checksums have already been preserved. It grants no cache hit.
    """
    project=Path(source).parent
    locations=locations or {k:run/k for k in ('cache','checkpoints')}
    inventories=list((archive/'preservation').glob('*/source_sha256_inventory.json'))
    if len(inventories)==1:
        inventory=inventories[0]
        verification=inventory.with_name('destination_verification.json')
        if (verification.exists() and read(verification).get('ok') is True and
                all(Path(p).is_relative_to(project) for p in locations.values())):
            before=inventory.stat()
            checksum=sha256(inventory);doc=read(inventory)
            after=inventory.stat()
            if (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):
                raise ValueError('Transfer inventory changed while reading')
            prefixes=tuple(Path(p).relative_to(project).as_posix()+'/' for p in locations.values())
            files={r['relative']:r for r in doc['rows'] if r.get('type')=='file' and
                   r['relative'].startswith(prefixes)}
            del doc
            original_identity=legacy_functions(historical or source)['source_identity']()
            for relative,marker in files.items():
                if not relative.endswith('/complete.json'):continue
                rel=Path(relative)
                if rel.is_absolute() or '..' in rel.parts:raise ValueError('Invalid preserved inventory path')
                payload_relative=(rel.parent/'value.joblib').as_posix()
                payload=files.get(payload_relative)
                if payload is None:raise ValueError('Missing completed payload in transfer inventory')
                path=project/payload_relative
                yield rel.parent.parent.name+':'+rel.parent.name,dict(path=str(path),
                    sha256=payload['sha256'],source=original_identity,marker_sha256=marker['sha256'],
                    inventory_sha256=checksum)
            return
    for base in locations.values():
        for marker in Path(base).rglob('complete.json'):
            metadata=read(marker);payload=marker.parent/'value.joblib'
            if not payload.is_file():raise ValueError('Missing legacy payload: '+str(payload))
            yield marker.parent.parent.name+':'+marker.parent.name,dict(path=str(payload),
                sha256=metadata['sha256'],source=metadata['source'],marker_sha256=sha256(marker))


def prepare(archive, destination, *, bindings=None, approved_changes=(),
            source_root=None, run_root=None, graph_path=None, read_only_root=None, source_roots=None,
            historical_git=None):
    """Explicit local preparation; destination must be outside the archive.

    approved_changes is an audited file allowlist, recorded verbatim. Merely
    passing it cannot override old-key or library validation at use time.
    """
    from omiclass.train.execution import source_identity
    archive=Path(archive).resolve();destination=Path(destination).resolve()
    protected=Path(read_only_root).resolve() if read_only_root is not None else archive
    read_roots=[protected,*map(Path,(source_roots or {}).values())]
    if any(destination==p.resolve() or p.resolve() in destination.parents for p in read_roots):
        raise ValueError('Recovery provenance must be outside the preserved archive')
    old=Path(source_root) if source_root is not None else archive/'project/omiclass'
    current=configured_source_root()
    historical=GitSource(**historical_git) if historical_git else old
    before=source_inventory(historical);after=source_inventory(current)
    locks=('conda-explicit.txt','pip-requirements.txt','manifest.json')
    for name in locks:
        path=Path('installation/locks/linux-64')/name
        if path.as_posix() not in before or before[path.as_posix()]!=after.get(path.as_posix()):
            raise ValueError('Recovery requires unchanged historical dependency locks')
    locked=(historical.read('installation/locks/linux-64/conda-explicit.txt').decode()
            if historical_git else (old/'installation/locks/linux-64/conda-explicit.txt').read_text())
    extra_packages={name:re.search('/'+name+r'-([^-]+)-',locked)[1] for name in ('joblib','pydantic')}
    changed={p for p in before.keys()|after.keys() if before.get(p)!=after.get(p)}
    if changed-set(approved_changes):
        raise ValueError('Unreviewed source changes: '+', '.join(sorted(changed-set(approved_changes))))
    bindings=bindings or {}
    for old_path,row in bindings.items():
        if not Path(old_path).is_absolute() or sha256(row['path'])!=row['sha256']:
            raise ValueError('Recovery resource binding differs')
    index={};units=0
    run=Path(run_root) if run_root is not None else archive/'project/run-storage/cll-pool-v1'
    def relocated(path):
        path=Path(path)
        for before,after in sorted((source_roots or {}).items(),key=lambda r:len(r[0]),reverse=True):
            if path.is_relative_to(before):return Path(after)/path.relative_to(before)
        return path
    graph_document=read(graph_path) if graph_path is not None else None
    locations={k:relocated(graph_document['config']['roots'][k]) for k in ('cache','checkpoints')} if graph_document else None
    for key,row in cache_inventory(archive,run,old,locations,historical if historical_git else None):
        previous=index.get(key)
        if isinstance(previous,list):
            if not any((p['sha256'],p['source'])==(row['sha256'],row['source']) for p in previous):previous.append(row)
        elif previous and (previous['sha256'],previous['source'])!=(row['sha256'],row['source']):
            index[key]=[previous,row]  # quarantine; never choose by equal old scores
        else:index[key]=row
        units+=1
    artifacts=relocated(graph_document['config']['roots']['artifacts']) if graph_document else run/'artifacts'
    products=[dict(path=str(p),sha256=sha256(p)) for p in
              sorted((artifacts/'frozen-products-v1').glob('*/product.json'))]
    stages=[];raw_candidates=0;graph=None;path_roots={};native_candidates={}
    graphs=[Path(graph_path)] if graph_path is not None else sorted((run/'intermediates').glob('*/pool/submissions/*/graph.json'))
    for path in graphs:
        candidate=read(path)
        if candidate.get('identity')!=identity({k:v for k,v in candidate.items() if k!='identity'}):
            raise ValueError('Preserved execution graph identity differs')
        if graph is not None and candidate['identity']!=graph['identity']:
            raise ValueError('Select an archive containing one unambiguous experiment graph')
        graph=candidate
    if graph is not None:
        from .stages import node_directory
        original_base=Path(graph['config']['roots']['intermediates']).parent
        path_roots.update(source_roots or {str(original_base):str(run)})
        for node in graph['nodes']:
            directory=relocated(node_directory(graph['config'],node)) if source_roots else run/node_directory(graph['config'],node).relative_to(original_base)
            state=directory/'state.json'
            record=read(state) if state.exists() else {'status':'pending'}
            stages.append(dict(id=node['id'],status=record['status'],
                path=str(state) if state.exists() else None,sha256=sha256(state) if state.exists() else None,
                adoption='requires stage-result/dependency proof; inventory alone never marks complete'))
            if (node.get('classifier')=='omiclass' and (node.get('job') or {}).get('model')=='native'):
                lifecycle=directory/'lifecycle.json'
                if lifecycle.exists():
                    checkpoint=relocated(read(lifecycle)['checkpoint']) if source_roots else run/Path(read(lifecycle)['checkpoint']).relative_to(original_base)
                    count=sum(Path(row['path']).is_relative_to(checkpoint/'candidates')
                        for value in index.values() for row in (value if isinstance(value,list) else [value]))
                    raw_candidates+=count
                    native_candidates[node['key']]=native_candidates.get(node['key'],0)+count
    destination.mkdir(parents=True,exist_ok=False)
    atomic(destination/'cache-index.json',index)
    manifest=dict(format=FORMAT,archive=str(protected),source_root=str(old),
        original_source=before,current_source=after,approved_changes=sorted(approved_changes),
        new_source_identity=source_identity(),bindings=bindings,
        extra_packages=extra_packages,
        index=dict(path=str(destination/'cache-index.json'),sha256=sha256(destination/'cache-index.json')),
        completed_units=units,unique_keys=len(index),
        ambiguous_keys=sum(isinstance(v,list) for v in index.values()),
        extraction_products=products,stages=stages,raw_native_candidates=raw_candidates,
        native_candidates_by_representation=native_candidates,path_roots=path_roots,
        read_only_roots=list(map(str,read_roots)),
        validation='Metadata inventoried; payload SHA-256 and exact historical key checked lazily on every hit')
    if historical_git:manifest['historical_git']=historical.descriptor()
    atomic(destination/'recovery.json',manifest)
    return manifest


def session():
    location=os.environ.get('OMICLASS_RECOVERY_MANIFEST')
    if not location:return None
    expected=os.environ.get('OMICLASS_RECOVERY_SHA256')
    if not expected or sha256(location)!=expected:
        raise ValueError('Recovery manifest checksum differs or is missing')
    key=(location,expected)
    if key not in _loaded:
        from omiclass.train.execution import source_identity
        doc=read(location)
        if doc.get('format')!=FORMAT or doc['new_source_identity']!=source_identity():
            raise ValueError('Recovery implementation/library identity differs')
        for name,version in doc['extra_packages'].items():
            if importlib.metadata.version(name)!=version:raise ValueError('Recovery package version differs: '+name)
        historical=GitSource(**doc['historical_git']) if doc.get('historical_git') else doc['source_root']
        if source_inventory(historical)!=doc['original_source']:
            raise ValueError('Preserved implementation differs')
        current=source_inventory(configured_source_root())
        if current!=doc['current_source']:
            from .stage_adoption import session as stage_session
            continuation=(stage_session() or {}).get('continuation',{})
            if (continuation.get('cache')!={'manifest':location,'sha256':expected} or
                    continuation.get('cache_source_before')!=doc['current_source'] or
                    continuation.get('cache_source_after')!=current):
                raise ValueError('Reviewed implementation changed')
        if sha256(doc['index']['path'])!=doc['index']['sha256']:
            raise ValueError('Recovery index differs')
        if os.environ.get('OMICLASS_EXECUTION_COMPATIBILITY'):
            raise ValueError('Do not combine source-identity compatibility overrides with verified recovery')
        functions=legacy_functions(historical)
        doc['_old_identity']=functions['source_identity']()
        doc['_scientific']=functions['scientific'];doc['_index']=read(doc['index']['path'])
        for old,row in doc['bindings'].items():
            if sha256(row['path'])!=row['sha256']:raise ValueError('Recovery dependency changed: '+old)
        _loaded.clear();_loaded[key]=doc
    return _loaded[key]


class AmbiguousRecoveryAlias(ValueError):
    """An exact historical spelling cannot be proven; recompute this unit."""


def _historical_path(value,doc,expected=None):
    path=Path(value)
    if not path.is_absolute():return value
    physical=path.resolve()
    matches={old:row for old,row in doc['bindings'].items() if Path(row['path']).resolve()==physical}
    if matches:
        from omiclass.utils.artifacts import cached_checksum
        actual=cached_checksum(physical)
        if any(row['sha256']!=actual for row in matches.values()) or expected is not None and expected!=actual:
            raise ValueError('Recovery dependency checksum differs: '+str(value))
    # Preserve an explicitly supplied historical name. Equal bytes do not
    # authorize replacing that name with a different historical alias.
    if str(value) in matches:return value
    # The preserved project/run mapping is an exact naming witness, including
    # canonical matrix targets shared by multiple seeds' prepared symlinks.
    originals={str(Path(old)/path.relative_to(Path(new)))
               for old,new in doc.get('path_roots',{}).items() if path.is_relative_to(Path(new))}
    if str(value) in originals:return value
    if len(originals)==1:chosen=originals.pop()
    elif len(originals)>1 or len(matches)>1:
        raise AmbiguousRecoveryAlias('No unique historical path witness: '+str(value))
    elif matches:chosen=next(iter(matches))
    else:return value
    return Path(chosen) if isinstance(value,Path) else chosen


def plain(value, doc):
    """Restore historical dataframe types and only checksum-proven path aliases."""
    import pandas as pd
    if isinstance(value,pd.DataFrame):
        result=pd.DataFrame(value.copy(deep=False));result.attrs=copy.deepcopy(value.attrs);return result
    if isinstance(value,(str,Path)):
        return _historical_path(value,doc)
    if isinstance(value,dict):
        if set(value)=={'path','sha256'} and isinstance(value['path'],str):
            return dict(value,path=_historical_path(value['path'],doc,value['sha256']))
        result={k:plain(v,doc) for k,v in value.items()}
        if 'python_executable' in result:
            result['python_executable']=doc.get('operational_interpreters',{}).get(
                str(result['python_executable']),result['python_executable'])
        return result
    if isinstance(value,tuple):return tuple(plain(v,doc) for v in value)
    if isinstance(value,list):return [plain(v,doc) for v in value]
    return value


def scientific(value, ids=None):
    doc=session()
    if doc is None:raise ValueError('Recovery is not configured')
    return plain(doc['_scientific'](value,ids),doc)


def lookup(namespace, values, new_key, root):
    doc=session()
    if doc is None:return None
    assert_writable(root,doc)
    import joblib
    proof_path=Path(root)/new_key/'recovery.json'
    certificate=read(proof_path) if proof_path.exists() else None
    if certificate:
        checksum=certificate.pop('certificate_sha256',None)
        if (identity(certificate)!=checksum or certificate.get('format')!=FORMAT or
            certificate.get('manifest_sha256')!=os.environ['OMICLASS_RECOVERY_SHA256'] or
            certificate.get('new_key')!=new_key or certificate.get('namespace')!=namespace):
            raise ValueError('Recovery witness certificate differs')
        old_key=certificate['old_key']
    else:
        try:
            args=values() if callable(values) else values
            old_key=joblib.hash((doc['_old_identity'],plain(args,doc)),hash_name='sha1')
        except AmbiguousRecoveryAlias:
            from omiclass.train.execution import emit
            emit('recovery_alias_miss',cache=namespace,key=new_key)
            return None
    entry=doc['_index'].get(namespace+':'+old_key)
    if entry is None:return None
    if isinstance(entry,list):return None  # ambiguity is a cold miss, not an unsafe alias
    if certificate and certificate.get('payload')!=entry:raise ValueError('Recovery index/witness differs')
    if entry['source']!=doc['_old_identity']:
        raise ValueError('Historical library/source identity differs')
    path=Path(entry['path']);marker=path.parent/'complete.json'
    from omiclass.utils.memory_cache import memory_cache,file_generation
    generation=(file_generation(marker),file_generation(path))
    memory_key=('verified-recovery',os.environ['OMICLASS_RECOVERY_SHA256'],namespace,new_key)
    found,value=memory_cache.get(memory_key,generation)
    from omiclass.train.execution import emit,cap_cached_resources
    if found:
        emit('verified_legacy_cache_hit',cache=namespace,key=new_key,old_key=old_key,tier='memory')
        return cap_cached_resources(value)
    if sha256(marker)!=entry['marker_sha256'] or sha256(path)!=entry['sha256']:
        raise ValueError('Preserved checkpoint changed')
    metadata=read(marker)
    if metadata['source']!=entry['source'] or metadata['sha256']!=entry['sha256']:
        raise ValueError('Preserved checkpoint source/payload binding differs')
    root=Path(root).resolve()
    value=joblib.load(path)
    if generation!=(file_generation(marker),file_generation(path)):
        raise ValueError('Preserved checkpoint changed while loading')
    certificate=dict(format=FORMAT,new_key=new_key,old_key=old_key,
        namespace=namespace,payload=entry,manifest_sha256=os.environ['OMICLASS_RECOVERY_SHA256'],
        proof='exact actual historical scientific payload, old library identity, verified bytes')
    certificate['certificate_sha256']=identity(certificate)
    if not proof_path.exists():atomic(proof_path,certificate)
    memory_cache.put(memory_key,value,generation)
    emit('verified_legacy_cache_hit',cache=namespace,key=new_key,old_key=old_key)
    return cap_cached_resources(value)


def assert_writable(root,doc=None):
    doc=session() if doc is None else doc
    if doc is None:return
    root=Path(root).resolve();archive=Path(doc['archive'])
    if any(root==Path(p).resolve() or Path(p).resolve() in root.parents for p in doc.get('read_only_roots',[str(archive)])):
        raise ValueError('Recovery must write into a new writable root')


def resolve_artifact(path):
    """Relocate only immutable run dependencies; callers still verify SHA-256."""
    doc=session()
    if doc is None:return Path(path)
    path=Path(path)
    binding=doc['bindings'].get(str(path))
    if binding:return Path(binding['path'])
    for original,destination in doc.get('path_roots',{}).items():
        if path.is_relative_to(original):
            result=(Path(destination)/path.relative_to(original)).resolve()
            if not any(result.is_relative_to(Path(p).resolve()) for p in doc.get('read_only_roots',[doc['archive']])):
                raise ValueError('Recovered artifact escapes the preserved archive')
            return result
    return path


def extraction(spec):
    """Exact full extraction contract; only reviewed source bytes may differ."""
    doc=session()
    if doc is None:return None
    expected={k:v for k,v in spec.items() if k!='implementation'}
    for entry in doc.get('extraction_products',[]):
        if sha256(entry['path'])!=entry['sha256']:raise ValueError('Preserved product manifest changed')
        product=read(entry['path'])
        old={k:v for k,v in product['request'].items() if k!='implementation'}
        if old==expected:return Path(entry['path'])
    return None
