"""Portable operational settings. Scientific settings remain in the catalogue."""
from contextlib import contextmanager
import copy
import json
import os
import sys
import shutil
from pathlib import Path

ROOTS = ('inputs', 'metadata', 'annotations', 'models', 'results', 'intermediates',
         'artifacts', 'cache', 'checkpoints', 'scratch', 'logs')
WRITABLE = ('results', 'intermediates', 'artifacts', 'cache', 'checkpoints', 'scratch', 'logs')
SEEDS = (11, 61, 73, 80, 89)


def source_root():
    from omiclass.utils.native import settings
    default = settings().get('source_root') or Path(__file__).resolve().parents[1]
    return Path(os.environ.get('OMICLASS_SOURCE_ROOT', default)).resolve()


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def load(path=None, overrides=None, environ=None):
    """Precedence: portable defaults < JSON file < environment < CLI overrides.

    Relative file paths are relative to the configuration file, never job cwd.
    Environment/CLI relative paths are rejected to prevent mount ambiguity.
    """
    env = os.environ if environ is None else environ
    location = path or env.get('OMICLASS_CONFIG')
    base = Path(location).expanduser().resolve().parent if location else Path.cwd()
    work = base / 'omiclass-work' if location else Path.home() / 'omiclass-work'
    data = dict(version=1, roots={name: str(work / name) for name in ROOTS},
                run_tag='biu_fresh_v1', retention='resume', source_root=str(source_root()),
                commands={}, producer_ids={}, resources={}, runtime='local', images={},
                rscript='Rscript', r_library=None, bert_python=None, hardlinks='auto', pool={}, recovery=None,continuation=None)
    from omiclass.utils.native import settings
    native = settings()
    if native:
        data.update(commands={'python': sys.executable},
                    rscript=str(Path(sys.prefix) / 'bin/Rscript'),
                    r_library=str(Path(sys.prefix) / 'lib/R/library'))
        if native.get('models_root'):
            data['roots']['models'] = native['models_root']
    if location:
        document = json.loads(Path(location).read_text())
        if set(document) - set(data):
            raise ValueError('Unknown operational configuration keys: ' + str(sorted(set(document)-set(data))))
        if set(document.get('roots', {}))-set(ROOTS):
            raise ValueError('Unknown directory roots')
        data = merge(data, document)
        for key, value in data['roots'].items():
            p = Path(value).expanduser()
            data['roots'][key] = str((base / p).resolve() if not p.is_absolute() else p.resolve())
    for name in ROOTS:
        key = 'OMICLASS_' + name.upper() + '_ROOT'
        if key in env:
            if not Path(env[key]).expanduser().is_absolute():
                raise ValueError(key + ' must be absolute')
            data['roots'][name] = env[key]
    for key in ('source_root', 'run_tag', 'retention', 'rscript', 'r_library', 'bert_python'):
        value = env.get('OMICLASS_' + key.upper())
        if value is not None:
            data[key] = value
    data = merge(data, overrides or {})
    for key, value in data['roots'].items():
        p = Path(value).expanduser()
        if not p.is_absolute():
            raise ValueError('Configured root must be absolute: ' + key)
        data['roots'][key] = str(p.resolve())
    data['source_root'] = str(Path(data['source_root']).expanduser().resolve())
    recovery=data.get('recovery')
    if recovery is not None:
        if (not isinstance(recovery,dict) or set(recovery)!={'manifest','sha256'} or
                not Path(recovery['manifest']).is_absolute() or not isinstance(recovery['sha256'],str) or
                len(recovery['sha256'])!=64 or any(c not in '0123456789abcdef' for c in recovery['sha256'])):
            raise ValueError('Recovery requires an absolute manifest and a SHA-256 digest')
    continuation=data.get('continuation')
    if continuation is not None:
        if (not isinstance(continuation,dict) or set(continuation)!={'manifest','sha256'} or
                not Path(continuation['manifest']).is_absolute() or not isinstance(continuation['sha256'],str) or
                len(continuation['sha256'])!=64 or any(c not in '0123456789abcdef' for c in continuation['sha256'])):
            raise ValueError('Continuation requires an absolute manifest and a SHA-256 digest')
    tag = data['run_tag']
    if not tag or not tag.replace('_', '').replace('-', '').isalnum():
        raise ValueError('run_tag must contain letters, numbers, hyphens or underscores')
    if data['retention'] not in ('full', 'resume', 'prediction'):
        raise ValueError('retention must be full, resume or prediction')
    if data['hardlinks'] not in ('auto','required','off'):
        raise ValueError('hardlinks must be auto, required or off')
    for key in WRITABLE:
        root = Path(data['roots'][key])
        source = Path(data['source_root'])
        if root == source or root.is_relative_to(source):
            raise ValueError('Portable writes must be outside the source checkout: ' + key)
        for other in ROOTS:
            if other == key:
                continue
            boundary = Path(data['roots'][other])
            if root == boundary or root.is_relative_to(boundary) or boundary.is_relative_to(root):
                raise ValueError('Directory roots must be disjoint: '+key+' / '+other)
    if location:
        data['_config_path'] = str(Path(location).resolve())
    from .profiles import validate as validate_resources
    validate_resources(data)
    if data['pool']:
        from .pool_config import validate as validate_pool
        validate_pool(data['pool'])
    return data


def expand(value, roots):
    if isinstance(value, dict):
        return {k: expand(v, roots) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, roots) for v in value]
    if isinstance(value, str):
        for key, path in roots.items():
            value = value.replace('${' + key + '}', path)
        if '${' in value:
            raise ValueError('Unresolved logical path: ' + value)
    return value


@contextmanager
def activate(config):
    """Per-process operational context inherited by subprocesses; no source writes."""
    values = {'OMICLASS_PORTABLE': '1', 'OMICLASS_SOURCE_ROOT': config['source_root'],
              'OMICLASS_RUN_TAG': config['run_tag'], 'OMICLASS_RETENTION': config['retention'],
              'OMICLASS_HARDLINKS': config.get('hardlinks','auto'),
              'PYTHONDONTWRITEBYTECODE': '1'}
    values.update({'OMICLASS_' + key.upper() + '_ROOT': val for key, val in config['roots'].items()})
    values.update(OMICLASS_ARTIFACT_ROOT=config['roots']['artifacts'],
                  OMICLASS_CACHE_ROOT=config['roots']['cache'],
                  OMICLASS_CHECKPOINT_ROOT=config['roots']['checkpoints'],
                  OMICLASS_SCRATCH_ROOT=config['roots']['scratch'])
    if config.get('continuation'):
        values.update(OMICLASS_CONTINUATION_MANIFEST=config['continuation']['manifest'],
                      OMICLASS_CONTINUATION_SHA256=config['continuation']['sha256'])
    recovery=config.get('recovery')
    if recovery:
        if set(recovery)!={'manifest','sha256'}:raise ValueError('Recovery requires manifest and sha256')
        from .io import sha256,read
        if sha256(recovery['manifest'])!=recovery['sha256']:raise ValueError('Stage adoption manifest checksum differs')
        certificate=read(recovery['manifest'])
        values.update(OMICLASS_STAGE_RECOVERY_MANIFEST=recovery['manifest'],
                      OMICLASS_STAGE_RECOVERY_SHA256=recovery['sha256'])
        if certificate.get('cache'):
            values.update(OMICLASS_RECOVERY_MANIFEST=certificate['cache']['manifest'],
                          OMICLASS_RECOVERY_SHA256=certificate['cache']['sha256'])
    if config.get('bert_python'):
        values['OMICLASS_BULKRNABERT_PYTHON'] = config['bert_python']
        values['OMICLASS_BULKRNABERT_BASE_PYTHON'] = config['bert_python']
    if config.get('rscript'):
        values['OMICLASS_RSCRIPT'] = shutil.which(config['rscript']) or config['rscript']
    if config.get('r_library'):
        values['OMICLASS_R_LIBRARY'] = config['r_library']
        values['R_LIBS_USER'] = config['r_library']
    r_home=Path(sys.base_prefix)/'lib/R'
    if r_home.is_dir() and 'R_HOME' not in os.environ:
        values['R_HOME']=str(r_home)
    for name in ('R_ENVIRON_USER','R_PROFILE_USER'):
        if name not in os.environ:values[name]='/dev/null'
    if config.get('producer_ids',{}).get('cpu'):
        values['OMICLASS_NORMALIZATION_PRODUCER_ID']=config['producer_ids']['cpu']
    legacy=('OMICLASS_EXECUTION_COMPATIBILITY','OMICLASS_VERIFIED_CACHE_ALIASES','OMICLASS_VERIFIED_CACHE_ALIASES_SHA256')
    old = {k: os.environ.get(k) for k in (*values,*legacy)}
    os.environ.update(values)
    for key in legacy:os.environ.pop(key,None)
    try:
        yield
    finally:
        for key, val in old.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val


def root(name, fallback=None):
    value = os.environ.get('OMICLASS_' + name.upper() + '_ROOT') if os.environ.get('OMICLASS_PORTABLE') else None
    return Path(value) if value else Path(fallback) if fallback is not None else None


def owned(path):
    p = Path(path).resolve()
    roots = [root(k) for k in WRITABLE]
    if not any(r is not None and p != r.resolve() and p.is_relative_to(r.resolve()) for r in roots):
        raise ValueError('Write escapes configured writable roots: ' + str(p))
    return p
