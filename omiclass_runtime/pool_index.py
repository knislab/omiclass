"""Allocation-scoped immutable graph compilation and incremental readiness."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import fcntl
from pathlib import Path

from .io import identity,read
from .pool_verify import Verification,generation
from .shared_fs import paths,exists

_active=ContextVar('omiclass_pool_index',default=None)


class Index:
    def __init__(self,graph):
        self.graph=graph;self.nodes={n['id']:n for n in graph['nodes']}
        self.execution_id=identity(dict(nodes=graph['nodes'],source=graph.get('source_manifest',{})))
        if graph['config'].get('continuation'):
            from .pool_continuation import certificate
            self.execution_id=certificate(graph)['execution_identity']
        self.children={key:[] for key in self.nodes};self.order=[]
        counts={key:len(set(n['dependencies'])) for key,n in self.nodes.items()}
        if len(self.nodes)!=len(graph['nodes']):raise ValueError('Duplicate DAG nodes')
        for key,node in self.nodes.items():
            for dep in set(node['dependencies']):
                if dep not in self.nodes:raise ValueError('Unknown DAG prerequisite')
                self.children[dep].append(key)
        ready=deque(k for k,v in counts.items() if not v)
        while ready:
            key=ready.popleft();self.order.append(key)
            for child in self.children[key]:
                counts[child]-=1
                if not counts[child]:ready.append(child)
        if len(self.order)!=len(self.nodes):raise ValueError('DAG contains a dependency cycle')
        self.profiles={};self.requests={};self.verification=Verification(graph)
        self.runtime=None;self._snapshot=None;self.submissions={}

    @property
    def snapshot(self):
        if self._snapshot is None:self._snapshot=Snapshot(self)
        return self._snapshot


def current(graph=None,config=None):
    index=_active.get()
    return index if index is not None and (graph is None or index.graph is graph) and (
        config is None or index.graph['config'] is config) else None


@contextmanager
def scope(graph,index=None):
    selected=index or current(graph) or Index(graph)
    token=_active.set(selected)
    try:yield selected
    finally:_active.reset(token)


def indexed(function):
    @wraps(function)
    def call(graph,*args,**kwargs):
        with scope(graph):return function(graph,*args,**kwargs)
    return call


def profile(config,node):
    from .profiles import profile as original
    index=current(config=config)
    if index is None or index.nodes.get(node['id']) is not node:return original(config,node)
    if node['id'] not in index.profiles:index.profiles[node['id']]=original(config,node)
    return index.profiles[node['id']]


def reservation(config,node):
    from .profiles import reservation as original
    index=current(config=config)
    if index is None or index.nodes.get(node['id']) is not node:return original(config,node)
    if node['id'] not in index.requests:index.requests[node['id']]=original(config,node)
    return index.requests[node['id']]


class Snapshot:
    def __init__(self,index):
        self.index=index;self.graph=index.graph;self.done=set();self.ready=set()
        self.missing={key:len(set(n['dependencies'])) for key,n in index.nodes.items()}
        self.ready={k for k,v in self.missing.items() if not v}
        self.states={};self.claims={};self.stamps={};self.claim_stamps={};self.changed_claims=[]
        self.inherited_loaded=False
        self.claimed=set()
        self.tokens={identity(key):key for key in index.nodes}

    def change(self,key,complete):
        if complete==(key in self.done):return
        if complete:self.done.add(key);self.ready.discard(key)
        else:
            self.done.discard(key)
            if not self.missing[key]:self.ready.add(key)
        for child in self.index.children[key]:
            self.missing[child]+= -1 if complete else 1
            if not self.missing[child] and child not in self.done:self.ready.add(child)
            else:self.ready.discard(child)

    def records(self):
        from .pool_queue import directory
        if self.graph['config'].get('recovery') and not self.inherited_loaded:
            from .stage_adoption import session
            for key,row in session(self.graph)['_data']['unfinished'].items():
                if key in self.index.nodes:self.claims.setdefault(key,row)
            self.inherited_loaded=True
        for path in paths(directory(self.graph)/'claims','*.json'):
            stamp=generation(path)
            if self.claim_stamps.get(str(path))==stamp:continue
            row=read(path)
            if row.get('node') in self.index.nodes:
                self.claims[row['node']]=row;self.changed_claims.append(row)
            self.claim_stamps[str(path)]=stamp
        return self.claims

    def refresh(self,*,verify_all=False):
        from .provenance import runtime_identity
        from .verification_cache import VerificationBusy
        if self.index.runtime is None:self.index.runtime=runtime_identity(self.graph['config'])
        check=self.index.verification;check.begin();self.changed_claims.clear()
        lazy=check.shared.available() and not verify_all
        root=Path(self.graph['config']['roots']['results'])/'.execution'/self.graph['config']['run_tag']
        present=set()
        for number,path in enumerate(paths(root,'*/state.json')):
            if number%32==0 and getattr(check,'service',None):check.service()
            key=self.tokens.get(path.parent.name)
            if key is None:continue
            present.add(key);stamp=check.version(path)
            if self.stamps.get(key)==stamp:continue
            self.states[key]=read(path);self.stamps[key]=stamp
            try:self.change(key,check.check(self.index.nodes[key],self.index.runtime,shallow=lazy))
            except VerificationBusy:
                if verify_all:raise
                self.stamps.pop(key,None);self.change(key,False)
        for key in set(self.stamps)-present:
            self.change(key,False);self.states.pop(key,None);self.stamps.pop(key,None)
        if self.graph['config'].get('recovery'):
            from .stage_adoption import session
            for key in session(self.graph)['_data']['adopted']:
                if key in self.index.nodes:self.change(key,check.check(self.index.nodes[key],self.index.runtime))
        # Validate the ancestry of ready consumers once per snapshot, including
        # payload versions. Unrelated completed models need no repeated reads.
        needed=set();todo=[] if lazy else list(self.ready)
        while todo:
            key=todo.pop()
            for dep in self.index.nodes[key]['dependencies']:
                if dep in self.done and dep not in needed:needed.add(dep);todo.append(dep)
        if verify_all or not lazy and len(self.done)==len(self.index.nodes):needed.update(self.done)
        for key in needed:
            try:self.change(key,check.check(self.index.nodes[key],self.index.runtime))
            except VerificationBusy:
                if verify_all:raise
                self.stamps.pop(key,None);self.change(key,False)
        self.records()
        from .pool_queue import directory
        live=directory(self.graph)/'live-index.json';self.claimed.clear()
        for key,stem in (read(live) if exists(live) else {}).items():
            if key not in self.index.nodes:continue
            if stem!=identity(key):raise ValueError('Live claim identity differs')
            path=directory(self.graph)/'claims'/(stem+'.lock')
            try:
                with path.open('rb') as stream:
                    try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:self.claimed.add(key)
            except FileNotFoundError:continue
        return self

    def blocked(self,max_attempts):
        from .pool_continuation import failures
        result={}
        for key in self.index.order:
            if key in self.done:continue
            node=self.index.nodes[key]
            if node.get('availability')=='blocked':result[key]='unavailable'
            elif failures(self.graph,self.claims.get(key,{}),key)>=max_attempts:result[key]='retry_limit'
            else:
                failed=[dep for dep in node['dependencies'] if dep in result]
                if failed:result[key]='blocked_by:'+','.join(failed)
        return result
