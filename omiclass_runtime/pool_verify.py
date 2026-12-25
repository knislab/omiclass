"""Process-local verification of versioned files; never rewrite producer records."""
import os
import hashlib
import time
import threading
from pathlib import Path

from .io import read,sha256
from .shared_fs import retry_read,stale,walk_error


@retry_read
def generation(path):
    path=Path(path);s=path.stat()
    return (str(path.resolve()),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


class Verification:
    def __init__(self,graph):
        self.graph=graph;self.entries={};self.versions={};self.digests={};self.memo={}
        self.hashes=0;self.bytes_hashed=0
        self.errors={}
        from .verification_cache import Shared
        self.shared=Shared(graph,cancelled=lambda:getattr(self,'cancelled',lambda:False)())
        self.shared_stage_hits=0

    def begin(self):
        self.versions.clear();self.memo.clear()

    def version(self,path):
        path=str(path)
        if path not in self.versions:
            try:self.versions[path]=generation(path)
            except FileNotFoundError:self.versions[path]=None
        return self.versions[path]

    @retry_read
    def checksum(self,path):
        path=str(path);before=self.version(path)
        if before is None:raise FileNotFoundError(path)
        key=before[1:]  # Identical hardlink versions share bytes, not identities.
        prior=self.digests.get(key)
        if prior is not None:return prior
        def calculate():
            digest=hashlib.sha256();serviced=time.monotonic()
            with Path(path).open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024**2),b''):
                    if getattr(self,'cancelled',lambda:False)():
                        from .signals import InterruptedRun
                        raise InterruptedRun('Verification stopped before scientific execution')
                    digest.update(block)
                    if getattr(self,'service',None) and threading.current_thread() is threading.main_thread() and time.monotonic()-serviced>=.05:
                        self.service();serviced=time.monotonic()
            if generation(path)!=before:raise ValueError('Dependency changed while checksumming: '+path)
            self.hashes+=1;self.bytes_hashed+=before[3]
            return digest.hexdigest()
        value=self.shared.digest(path,before,calculate)
        if generation(path)!=before:raise ValueError('Dependency changed while checksumming: '+path)
        if len(self.digests)>=4096:self.digests.clear()
        self.digests[key]=value
        return value

    @retry_read
    def witnesses(self,node,record):
        """Track all files and directory discoveries used by verify_result.

        Receipt inventories bind scientific files. Shared-artifact JSON adds
        transitive handles; directory versions detect new dependency journals.
        Changes trigger the original full verifier, never acceptance by stat.
        """
        paths=set();pending=[];visited=set()
        def add(path):
            path=str(path);paths.add(path)
            if Path(path).suffix=='.json' and path not in visited:pending.append(path)
        def handles(value):
            if isinstance(value,dict):
                if isinstance(value.get('path'),str) and value.get('sha256'):add(value['path'])
                for child in value.values():handles(child)
            elif isinstance(value,list):
                for child in value:handles(child)
        result=record.get('result',{})
        for name in node.get('inputs',{}):paths.add(str(name))
        if result.get('context'):
            add(result['context'])
            for name in read(result['context'])['prepared_hashes']:add(name)
        for product in result.get('products',[]):
            add(product['manifest']);document=read(product['manifest']);base=Path(product['manifest']).parent
            for name in document['files']:add(base/name)
            handles(document.get('dependencies',[]))
        if result.get('receipt'):
            add(result['receipt']);receipt=read(result['receipt'])
            if node['stage']=='core':
                for name in receipt['files']:add(name)
            elif node['stage']=='classify':
                base=Path(receipt['attempt'])
                from .fsva_retirement import witnesses as retirement_witnesses
                for name in retirement_witnesses(base):add(name)
                from .fsva_retirement import location
                registry=location(self.graph['config'])/'index.json'
                paths.add(str(registry))  # Mutable discovery hint, not immutable producer evidence.
                add(base/'worker_result.json')
                for name in receipt['artifacts']:add(base/name)
                worker=read(base/'worker_result.json');foundation=Path(worker['out_dir'])/'foundation.json'
                paths.add(str(foundation))  # Also watch appearance of an initially absent bundle.
                if foundation.is_file():add(foundation)
            else:
                base=Path(result['receipt']).parent
                for name in receipt['artifacts']:add(base/name)
            if node['stage'] in {'classify','predict'}:
                for directory,_,files in os.walk(base,onerror=walk_error):
                    paths.add(str(directory))
                    for name in files:
                        if name in {'shared_cache.json','artifact_dependencies.json','final_artifact_dependencies.json'} or name.endswith('.shared_artifacts.json'):
                            add(Path(directory)/name)
        while pending:
            name=pending.pop()
            if name in visited:continue
            visited.add(name);document=read(name);handles(document)
            # Canonical shared_cache v3 stores payload and extraction files
            # relative to the payload, rather than as ordinary path handles.
            if isinstance(document,dict) and isinstance(document.get('payload'),str) and document.get('payload_sha256'):
                add(document['payload'])
                for relative in document.get('files',{}):
                    add(Path(document['payload']).parent/'extraction'/relative)
        return {name:self.version(name) for name in paths}

    def check(self,node,runtime,*,fresh=False,shallow=False):
        from .stages import node_directory
        from .pool_queue import _complete
        from .verification_cache import VerificationBusy
        path=str(node_directory(self.graph['config'],node)/'state.json');key=node['id']
        if fresh:
            self.memo.pop(key,None);self.versions.pop(path,None)
            self.versions.clear()  # Refresh witnesses too at the rare completion recheck.
        stamp=self.version(path)
        if stamp is None:return False
        def reused():
            from .verification_cache import portable
            row=self.shared.load(node,runtime,stamp)
            if row is None:return False
            if shallow:return True  # Readiness hint only; consumption checks witnesses.
            versions={p:self.version(p) for p in row['witnesses']}
            if any(portable(v)!=row['witnesses'][p] for p,v in versions.items()):return False
            self.entries[key]=(stamp,runtime,versions);self.shared_stage_hits+=1
            self.errors.pop(key,None)
            return True
        if shallow and reused():return True
        if key in self.memo and self.memo[key][0]==stamp:return self.memo[key][1]
        previous=self.entries.get(key)
        if previous and not self.graph['config'].get('recovery') and previous[0]==stamp and previous[1]==runtime and all(self.version(p)==v for p,v in previous[2].items()):
            value=True
        else:
            value=False
            computed=[False]
            try:
                def verify():
                    record=read(path)
                    if record.get('status')!='complete':return False,{}
                    from .verification_cache import ownership
                    with ownership(self.shared.path(node).with_suffix('.lock'),self.shared.cancelled):
                        if reused():return True,self.entries[key][2]
                        record=read(path)
                        computed[0]=True
                        witnesses=self.witnesses(node,record) if record.get('status')=='complete' else {}
                        if any(self.checksum(p)!=d for p,d in node.get('inputs',{}).items()):return False,witnesses
                        return _complete(self.graph,node,runtime,checksum=self.checksum,
                            diagnostic=lambda message:self.errors.__setitem__(key,message)),witnesses
                # New large exports may require a slow full hash. The main
                # allocation thread continues to acknowledge safe CPU leases.
                if getattr(self,'service',None):
                    from concurrent.futures import ThreadPoolExecutor,TimeoutError
                    from contextvars import copy_context
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        future=executor.submit(copy_context().run,verify)
                        while True:
                            try:value,witnesses=future.result(timeout=.05);break
                            except TimeoutError:
                                if future.done():raise
                                self.service()
                else:value,witnesses=verify()
                if value:
                    if any(generation(p)!=v for p,v in witnesses.items() if v is not None):
                        raise ValueError('Dependency changed during verification')
                    self.entries[key]=(stamp,runtime,witnesses)
                    self.errors.pop(key,None)
                    if generation(path)!=stamp:raise ValueError('Completion changed during verification')
                    if computed[0]:self.shared.save(node,runtime,stamp,witnesses)
                else:self.entries.pop(key,None)
            except VerificationBusy:
                self.memo.pop(key,None);self.versions.clear()
                raise
            except (OSError,ValueError,KeyError,TypeError) as error:
                if stale(error):raise
                self.errors[key]=type(error).__name__+': '+str(error)
                value=False;self.entries.pop(key,None)
        self.memo[key]=(stamp,value)
        return value
