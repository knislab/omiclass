"""Load the managed prefix's C++ runtime before binary wheels select the host's.

Called by the full native installer's explicit prefix-local .pth hook. No
environment variables, system libraries or existing installations are changed.
"""
import ctypes
from pathlib import Path
import sys


def initialize():
    prefix = Path(sys.prefix)
    if not (prefix / 'share/omiclass/native.json').is_file():
        return
    library = prefix / 'lib/libstdc++.so.6'
    if not library.is_file():
        raise RuntimeError(f'Managed C++ runtime is missing: {library}')
    ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
