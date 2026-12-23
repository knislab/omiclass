"""Bounded retries of read-only path lookups on shared storage.

Never wrap lock acquisition, a lock-protected transaction, rename publication
or scheduler submission. Every attempt must reopen/relookup its input by name.
"""
import errno
from functools import wraps
from pathlib import Path
import time
import warnings
import shutil

DELAYS=(.1,.25,.5)


def stale(error):
    return isinstance(error,OSError) and error.errno==errno.ESTALE


def retry_read(function):
    @wraps(function)
    def call(*args,**kwargs):
        for attempt in range(len(DELAYS)+1):
            try:return function(*args,**kwargs)
            except OSError as error:
                if not stale(error) or attempt==len(DELAYS):raise
                if attempt==0:warnings.warn('Shared-storage ESTALE: retrying read-only '+function.__qualname__,RuntimeWarning)
                time.sleep(DELAYS[attempt])
    return call


@retry_read
def paths(root,pattern):
    return list(Path(root).glob(pattern))


@retry_read
def is_file(path):
    return Path(path).is_file()


@retry_read
def exists(path):
    return Path(path).exists()


def walk_error(error):
    if isinstance(error,FileNotFoundError):return  # Concurrent temporary-directory promotion.
    raise error  # Other I/O failures are not evidence of absence.


@retry_read
def disk_usage(path):
    return shutil.disk_usage(path)
