"""Explicit small filesystem probes; never alter an existing lock or result."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from .io import atomic,read,sha256


def probe(root):
    import fcntl
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='omiclass-fs-probe-',dir=root) as temporary:
        p=Path(temporary);lock=p/'lock'
        with lock.open('a+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            code='import fcntl,sys\nf=open(sys.argv[1],"a+b")\ntry: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError: sys.exit(17)\n'
            child=subprocess.run([sys.executable,'-B','-c',code,str(lock)],timeout=15)
            locking=child.returncode==17
        (p/'original').write_bytes(b'validated hardlink')
        try:
            os.link(p/'original',p/'alias')
            hardlinks=(p/'original').stat().st_ino==(p/'alias').stat().st_ino
        except OSError:hardlinks=False
        document=p/'atomic.json';atomic(document,dict(version=0))
        errors=[];stop=threading.Event()
        def reader():
            while not stop.is_set():
                try:
                    if read(document)['version'] not in range(40):errors.append('invalid value')
                except Exception as exc:errors.append(str(exc))
        thread=threading.Thread(target=reader);thread.start()
        try:
            for i in range(40):atomic(document,dict(version=i))
        finally:stop.set();thread.join()
        return dict(locking=locking,atomic_replace=not errors,hardlinks=hardlinks,
                    same_node_only=True,cross_node_visibility='requires separate publish/observe check')


def publish(path):
    from uuid import uuid4
    atomic(path,dict(token=uuid4().hex,version=1))
    return dict(path=str(Path(path).resolve()),sha256=sha256(path))


def observe(path,expected):
    return dict(visible=Path(path).is_file(),checksum_matches=Path(path).is_file() and sha256(path)==expected)
