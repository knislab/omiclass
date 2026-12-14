"""Small filesystem/provenance helpers. No scientific computation."""
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

HOME = Path(__file__).resolve().parents[1]
REPO = HOME.parent


def read(path):
    return json.loads(Path(path).read_text())


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     allow_nan=False).encode()).hexdigest()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def owned(path):
    if os.environ.get('OMICLASS_PORTABLE'):
        from omiclass_runtime.config import owned as configured_owned
        return configured_owned(path)
    path = Path(path).resolve()
    if not path.is_relative_to(HOME) or path == HOME:
        raise ValueError(f'Output must be below {HOME}: {path}')
    return path


def atomic(path, value):
    path = owned(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid4().hex + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def now():
    return datetime.now(timezone.utc).isoformat()


@contextlib.contextmanager
def lock(path, blocking=True):
    path = owned(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError(f'Another runner owns {path}; no duplicate execution started') from exc
        try:
            yield stream
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def versions():
    result = {'python': platform.python_version()}
    for package in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'imbalanced-learn',
                    'scikit-optimize', 'xgboost', 'lightgbm', 'pydantic', 'torch', 'rpy2']:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def implementation_identity():
    config = HOME / 'config' if os.environ.get('OMICLASS_PORTABLE') or not (HOME/'registry.json').exists() else HOME
    paths = [REPO/'api.py', REPO/'setup.cfg', config/'registry.json', config/'profiles.json']
    paths += sorted((REPO/'omiclass').rglob('*.py')) + sorted((REPO/'omiclass').rglob('*.R'))
    paths += sorted((HOME/'_shared').glob('*.py'))
    return {str(p.relative_to(REPO)): sha256(p) for p in paths}
