"""Atomic documents and stable POSIX locks for new execution records."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
from .shared_fs import retry_read


@retry_read
def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


@retry_read
def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '-' + uuid4().hex)
    try:
        with temp.open('x') as f:
            json.dump(value, f, sort_keys=True, allow_nan=False, indent=2)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(temp, path)
        from omiclass.utils.storage_events import notice
        notice(path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def lock(path, blocking=True):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as e:
            raise RuntimeError('Execution already owned: ' + str(path)) from e
        try:
            yield f
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
