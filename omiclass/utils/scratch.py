"""Owned fitting scratch with housekeeping failures separated from fitting."""
from contextlib import contextmanager
import errno
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time


def validate_root(root):
    """The explicit runner scratch setting must not resolve back onto NFS."""
    root = Path(root).resolve()
    matches = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        head, tail = line.split(' - ', 1)
        mount = Path(head.split()[4].replace('\\040', ' '))
        if root == mount or root.is_relative_to(mount):
            matches.append((len(str(mount)), tail.split()[0]))
    if matches and max(matches)[1] in {'nfs', 'nfs4', 'lustre', 'gpfs', 'beegfs', 'cifs'}:
        raise ValueError('Fitting scratch must be node-local, not a shared filesystem: ' + str(root))


def cleanup(directory):
    for attempt in range(3):
        try:
            shutil.rmtree(directory)
            return
        except FileNotFoundError:
            return
        except OSError as error:
            if error.errno not in {errno.EBUSY, errno.ENOTEMPTY}:
                logging.getLogger(__name__).warning('Scratch cleanup failed: %s: %s', directory, error)
                return
            if attempt < 2:
                time.sleep(.05 * (attempt + 1))
    logging.getLogger(__name__).warning('Scratch cleanup deferred for busy directory: %s', directory)
    from omiclass.train.execution import emit
    emit('cleanup_deferred', directory=str(directory))


@contextmanager
def fitting_directory(prefix='omiclass-fit-', fallback=None):
    root = os.environ.get('OMICLASS_SCRATCH_ROOT') or fallback
    if root is not None:
        Path(root).mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    try:
        yield directory
    finally:
        cleanup(directory)
