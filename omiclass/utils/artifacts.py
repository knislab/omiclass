"""Immutable, checksummed artifacts. Handles are data, never live locks/workers.

An explicit durable root is required. Existing inline pickles remain readable;
no legacy artifact is migrated, unlinked, or rewritten by this module.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import joblib
from contextvars import ContextVar

_pin_destination = ContextVar('omiclass_artifact_pin_destination', default=None)
_recorded_handles = set()
_verified_files = {}


def verify_file(path, expected):
    """Hash once per immutable file version in a process, recheck stat on use."""
    path=resolved_path(path)
    actual=cached_checksum(path)
    if actual!=expected:
        raise ValueError('Immutable artifact checksum changed: '+str(path))
    return path


def resolved_path(path):
    if os.environ.get('OMICLASS_RECOVERY_MANIFEST'):
        from omiclass_runtime.recovery import resolve_artifact
        return resolve_artifact(path)
    return Path(path)


def cached_checksum(path):
    """Return a checksum, invalidating the memo on any file-version change."""
    path=Path(path);st=path.stat()
    signature=(str(path.resolve()),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
    actual=_verified_files.get(signature)
    if actual is None:
        actual=checksum(path)
        after=path.stat()
        if (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)!=signature[1:]:
            raise ValueError('Immutable artifact changed while checksumming: '+str(path))
        if len(_verified_files)>4096:_verified_files.clear()
        _verified_files[signature]=actual
    return actual


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def artifact_root():
    value = os.environ.get('OMICLASS_ARTIFACT_ROOT')
    return Path(value).expanduser().resolve() if value else None


def deduplicate_tree(directory):
    """Intern NEW producer files by checksum, retaining immutable hardlink paths.

    Only call before publishing a new cache entry. Never processes legacy trees.
    Both locations must be on the same durable filesystem; no silent fallback
    to another physical copy or an unverifiable external symlink.
    """
    root=artifact_root()
    if root is None or os.environ.get('OMICLASS_HARDLINKS')=='off':
        return
    destination=root/'foundation-files';destination.mkdir(parents=True,exist_ok=True)
    directory=Path(directory)
    if directory.stat().st_dev!=destination.stat().st_dev:
        if os.environ.get('OMICLASS_HARDLINKS','required')=='required':
            raise ValueError('Canonical extraction and artifact store must share a filesystem for immutable hardlinks')
        return  # Independent mounts retain their already verified producer file.
    for path in directory.rglob('*'):
        if not path.is_file() or path.stat().st_size<1024:
            continue
        sha=checksum(path);blob=destination/sha
        with locked(destination/(sha+'.lock')):
            if blob.exists():
                if checksum(blob)!=sha:
                    raise ValueError('Immutable foundation blob checksum changed')
                if path.stat().st_ino!=blob.stat().st_ino:
                    alias=path.with_name('.'+path.name+'.'+uuid4().hex)
                    os.link(blob,alias);os.replace(alias,path)
            else:
                os.link(path,blob)
            os.chmod(blob,0o444)


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid4().hex)
    try:
        with temporary.open('x') as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        from omiclass.utils.storage_events import notice
        notice(path)
    finally:
        temporary.unlink(missing_ok=True)


def put(value, namespace='objects', root=None, pin=True):
    root = Path(root or artifact_root()).resolve()
    directory = root / namespace
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / ('.' + uuid4().hex)
    try:
        joblib.dump(value, temporary, compress=0, protocol=5)
        sha = checksum(temporary)
        path = directory / (sha + '.joblib')
        with locked(directory / (sha + '.lock')):
            if path.exists():
                if checksum(path) != sha:
                    raise ValueError('Immutable artifact checksum mismatch: ' + str(path))
            else:
                os.chmod(temporary, 0o444)
                os.replace(temporary, path)
                from omiclass.utils.storage_events import notice
                notice(path)
        handle = dict(format='omiclass-artifact-v1', path=str(path), sha256=sha,
                      bytes=path.stat().st_size)
        if pin:
            record_handle(handle)
        return handle
    finally:
        temporary.unlink(missing_ok=True)


def get(handle, mmap=False, pin=True):
    if handle.get('format') != 'omiclass-artifact-v1':
        raise ValueError('Unsupported immutable artifact handle')
    path = resolved_path(handle['path'])
    if not path.is_file():
        raise ValueError('Immutable artifact missing or changed: ' + str(path))
    verify_file(path,handle['sha256'])
    if pin:
        record_handle(dict(handle,path=str(path)))
    return joblib.load(path, mmap_mode='r' if mmap else None)


def record_handle(handle):
    """Per-new-job reachability journal; no global inventory or legacy writes."""
    handle=dict(handle,path=str(resolved_path(handle['path'])))
    name = _pin_destination.get() or os.environ.get('OMICLASS_ARTIFACT_PIN_FILE')
    if name:
        signature=(name,handle['path'],handle['sha256'])
        if signature in _recorded_handles:
            return
        path = Path(name)
        with locked(path.with_suffix('.lock')):
            data = json.loads(path.read_text()) if path.is_file() else {'dependencies': {}}
            if handle['path'] not in data['dependencies']:
                data['dependencies'][handle['path']] = handle
                atomic_json(path, data)
        _recorded_handles.add(signature)


def dependencies(value):
    """Find handles in JSON/plain containers, without unpickling untrusted files."""
    if isinstance(value, dict):
        if value.get('format') == 'omiclass-artifact-v1':
            yield value
        else:
            for child in value.values():
                yield from dependencies(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from dependencies(child)


def compact_model(value, memo=None):
    """Copy only containers/wrappers; remove raw inputs from fitted cal prototypes.

    This is deliberately an export boundary. Unfitted CV tasks retain the raw
    data they need. Prediction children and all their learned state are intact.
    """
    import copy
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.base import clone
    memo = {} if memo is None else memo
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, dict):
        result = {}; memo[id(value)] = result
        result.update({k: compact_model(v, memo) for k, v in value.items()})
        return result
    if isinstance(value, (list, tuple)):
        result = [compact_model(v, memo) for v in value]
        memo[id(value)] = result
        return tuple(result) if isinstance(value, tuple) else result
    if not hasattr(value, '__dict__') or not type(value).__module__.startswith(('omiclass.', 'sklearn.', 'imblearn.')):
        return value
    result = copy.copy(value); memo[id(value)] = result
    if isinstance(value, CalibratedClassifierCV) and hasattr(value, 'calibrated_classifiers_'):
        prototype = clone(value.estimator)
        for key, item in prototype.get_params(deep=True).items():
            if key.split('__')[-1] in {'raw_expression', 'metadata'} and item is not None:
                prototype.set_params(**{key: None})
        result.estimator = prototype
        result._omiclass_inference_prototype = True
    for name, child in vars(value).items():
        if name == 'estimator' and isinstance(value, CalibratedClassifierCV) and hasattr(value, 'calibrated_classifiers_'):
            continue
        if isinstance(child, (dict, list, tuple)) or type(child).__module__.startswith(('omiclass.', 'sklearn.', 'imblearn.')):
            setattr(result, name, compact_model(child, memo))
    return result


def durable_dump(value, path, final=False):
    """New exports/checkpoints only; never mutate the live estimator graph."""
    destination = os.environ.get('OMICLASS_ARTIFACT_PIN_FILE')
    if final and destination:
        p=Path(destination)
        destination=str(p.with_name('final_artifact_dependencies.json'))
    token=_pin_destination.set(destination)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+uuid4().hex+'-'+path.name)
    try:
        joblib.dump(compact_model(value), temporary, protocol=5)
        with temporary.open('rb') as stream:os.fsync(stream.fileno())
        os.replace(temporary,path)
        from omiclass.utils.storage_events import notice
        notice(path)
        return [str(path)]
    finally:
        temporary.unlink(missing_ok=True)
        _pin_destination.reset(token)


def compact_provenance(value, threshold=256):
    """Losslessly intern large plain lists/dicts; readers use expand_provenance."""
    root = artifact_root()
    if root is None:
        return value
    if isinstance(value, (dict, list, tuple)):
        if len(json.dumps(value, default=str)) >= threshold and (
                not isinstance(value, dict) or all(isinstance(k, str) for k in value)):
            return {'$omiclass_provenance': put(value, 'provenance')}
    return value


def expand_provenance(value):
    if isinstance(value, dict):
        if set(value) == {'$omiclass_provenance'}:
            return expand_provenance(get(value['$omiclass_provenance']))
        return {k: expand_provenance(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_provenance(v) for v in value]
    return value


def pack_provenance(value):
    """Intern long identifier/feature lists; preserve all fields losslessly."""
    if isinstance(value, dict):
        return {k: pack_provenance(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) >= 64 and all(isinstance(v, (str, int)) for v in value):
            return compact_provenance(value)
        return [pack_provenance(v) for v in value]
    return value


def metric_frame(frame):
    """Large object columns become resolvable provenance references in CSV."""
    frame = frame.copy()
    if artifact_root() is not None:
        for column in frame:
            if frame[column].dtype == object:
                frame[column] = frame[column].map(lambda v: json.dumps(pack_provenance(v), default=str)
                    if isinstance(v, (dict, list, tuple)) else v)
    return frame
