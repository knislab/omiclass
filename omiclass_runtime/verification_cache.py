"""Shared, version-bound verification evidence; never scientific state.

Atomic JSON and POSIX flock avoid database locking assumptions on NFS. Network
identities use server/export and file ID, never a client's local st_dev value.
Local filesystem versions remain host/device scoped. Metadata is evidence of an
unchanged previously hashed file, never a substitute for its first checksum.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import socket
import time

from .io import atomic,identity,read
from .pool_verify import generation
from .shared_fs import retry_read
from .signals import InterruptedRun


class VerificationBusy(InterruptedRun):
    """A bounded snapshot read could not stabilize; not a scientific failure."""


def _descriptor_version(path,info):
    return (str(path.resolve()),info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)

_mounts=None
_contexts={}


def filesystem(path,device):
    global _mounts
    if _mounts is None:
        _mounts=[]
        try:
            for line in Path('/proc/self/mountinfo').read_text().splitlines():
                left,right=line.split(' - ',1);fields=left.split();kind,source,*_=right.split()
                mount=fields[4].replace('\\040',' ').replace('\\134','\\')
                if kind in {'nfs','nfs4'}:_mounts.append((Path(mount),kind,source,fields[3]))
            _mounts.sort(key=lambda row:len(str(row[0])),reverse=True)
        except (OSError,ValueError):_mounts=[]
    for row in _mounts:
        mount,kind,source=row[:3];export_root=row[3] if len(row)>3 else '/'
        if path==mount or path.is_relative_to(mount):
            # NFS file IDs and change times originate on the server. Different
            # export mount roots never share a proof merely by inode number.
            return ['nfs',source,export_root]
    return ['local',socket.gethostname(),device]


def portable(version):
    if version is None:return None
    path,device,inode,size,mtime,ctime=version
    return [path,filesystem(Path(path),device),inode,size,mtime,ctime]


@retry_read
def checksum(path):
    """Receipt consumers in native worker processes share the digest evidence."""
    from .io import sha256
    root=os.environ.get('OMICLASS_INTERMEDIATES_ROOT');tag=os.environ.get('OMICLASS_RUN_TAG')
    if not root or not tag:return sha256(path)
    key=(root,tag)
    if key not in _contexts:
        if len(_contexts)>=2:_contexts.clear()
        _contexts[key]=Shared({'config':{'roots':{'intermediates':root},'run_tag':tag}})
    before=generation(path)
    def calculate():
        value=sha256(path)
        if generation(path)!=before:raise ValueError('Receipt dependency changed while hashing: '+str(path))
        return value
    value=_contexts[key].digest(path,before,calculate)
    if generation(path)!=before:raise ValueError('Receipt dependency changed during verification: '+str(path))
    return value


@contextmanager
def ownership(path,cancelled=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        while True:
            if cancelled and cancelled():
                from .signals import InterruptedRun
                raise InterruptedRun('Verification stopped before scientific execution')
            try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:time.sleep(.05)
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


class Shared:
    def __init__(self,graph,cancelled=None):
        from .pool_queue import directory
        self.root=directory(graph)/'verification-v1'
        self.source=identity(graph.get('source_manifest',{}))
        self.cancelled=cancelled;self.maps={};self.stages={}

    @retry_read
    def _read(self,path,cache):
        # Atomic publishers replace the pathname, not the opened object. Bind
        # the bytes and version to one descriptor; a concurrent valid replacement
        # is not corruption. Never pair an old body with a new pathname version.
        for delay in (0,.1,.25,.5):
            if delay:time.sleep(delay)
            if self.cancelled and self.cancelled():raise VerificationBusy('Verification snapshot cancelled: '+str(path))
            try:stamp=generation(path)
            except FileNotFoundError:return {}
            previous=cache.get(str(path))
            if previous and previous[0]==stamp:return previous[1]
            try:
                with path.open('rb') as stream:
                    before=os.fstat(stream.fileno())
                    envelope=json.load(stream)
                    after=os.fstat(stream.fileno())
            except FileNotFoundError:continue
            body=envelope['data']
            if identity(body)!=envelope['sha256']:raise ValueError('Shared verification evidence changed: '+str(path))
            # Unlink can change ctime/link count on an already-open immutable
            # snapshot. Size and mtime changes on that descriptor are unstable.
            if (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)!=(
                    after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns):continue
            if before.st_ctime_ns!=after.st_ctime_ns:
                try:current=generation(path)
                except FileNotFoundError:current=None
                if current is not None and current[1:3]==(after.st_dev,after.st_ino):continue
            version=_descriptor_version(path,after)
            if len(cache)>256:cache.clear()
            cache[str(path)]=(version,body)
            return body
        cache.pop(str(path),None)
        raise VerificationBusy('Verification snapshot remained unstable after four reads: '+str(path))

    def _write(self,path,body):atomic(path,dict(data=body,sha256=identity(body)))

    def _shard(self,path):return self.root/'digests'/(identity(str(path))[:2]+'.json')

    def digest(self,path,version,calculate):
        path=str(path);stamp=portable(version);shard=self._shard(path)
        rows=self._read(shard,self.maps);prior=rows.get(path)
        if prior and prior['generation']==stamp:return prior['sha256']
        with ownership(shard.with_suffix('.lock'),self.cancelled):
            rows=dict(self._read(shard,self.maps));prior=rows.get(path)
            if prior and prior['generation']==stamp:return prior['sha256']
            value=calculate()
            rows[path]=dict(generation=stamp,sha256=value)
            self._write(shard,rows)
            return value

    def seed(self,files):
        """Import previously certified digests only for exact local generations.

        Old certificates lack portable filesystem scope. A device mismatch here
        intentionally requires a first hash; new proofs are portable thereafter.
        """
        groups={}
        for path,row in files.items():
            try:stamp=generation(path)
            except FileNotFoundError:continue
            if stamp!=tuple(row['generation']):continue
            groups.setdefault(self._shard(path),{})[path]=dict(generation=portable(stamp),sha256=row['sha256'])
        for shard,extra in groups.items():
            with ownership(shard.with_suffix('.lock'),self.cancelled):
                rows=dict(self._read(shard,self.maps));rows.update(extra);self._write(shard,rows)

    def path(self,node):return self.root/'stages'/(identity(node['id'])+'.json')

    def load(self,node,runtime,stamp):
        row=self._read(self.path(node),self.stages)
        if (row.get('source')!=self.source or row.get('runtime')!=runtime or
                row.get('node')!=identity(node) or row.get('state')!=portable(stamp)):return None
        return row

    def save(self,node,runtime,stamp,witnesses):
        self._write(self.path(node),dict(source=self.source,runtime=runtime,node=identity(node),
            state=portable(stamp),witnesses={p:portable(v) for p,v in witnesses.items()}))

    def available(self):return (self.root/'stages').is_dir()
