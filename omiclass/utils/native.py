"""Explicit, prefix-local installation settings; never discover laboratory envs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys


def settings():
    path = Path(os.environ.get('OMICLASS_NATIVE_CONFIG',
        str(Path(sys.prefix) / 'share/omiclass/native.json')))
    if not path.is_file():
        return {}
    value = json.loads(path.read_text())
    if value.get('format_version') != 1:
        raise ValueError(f'Unsupported native installation configuration: {path}')
    return value


def model_root(name):
    root = os.environ.get('OMICLASS_MODELS_ROOT') or settings().get('models_root')
    return Path(root).expanduser() / name if root else Path(name)


def bert_python():
    return Path(os.environ.get('OMICLASS_BULKRNABERT_BASE_PYTHON') or
                settings().get('bert_python') or sys.executable).expanduser().absolute()


def configure_r():
    """Select this managed prefix's R before importing the embedded interpreter."""
    if not settings():
        return
    home = Path(sys.prefix) / 'lib/R'
    if os.environ.get('R_HOME') and Path(os.environ['R_HOME']).resolve() != home.resolve():
        raise RuntimeError('R_HOME points outside the managed Omiclass environment; unset it or activate this environment')
    os.environ.setdefault('R_HOME', str(home))
    for name in ('R_LIBS', 'R_LIBS_USER', 'R_LIBS_SITE'):
        os.environ[name] = str(home / 'library')
    os.environ['R_ENVIRON_USER'] = os.devnull
    os.environ['R_PROFILE_USER'] = os.devnull
