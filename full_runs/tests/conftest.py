"""Legacy article fixtures own only pytest's isolated temporary output tree."""
import sys
import pytest

_active_root=None
_original_owned=None


def scoped_owned(path):
    from pathlib import Path
    if _active_root is None:return _original_owned(path)
    resolved=Path(path).resolve()
    if resolved==_active_root or resolved.is_relative_to(_active_root):return resolved
    raise ValueError('Test output must be below its isolated temporary root: '+str(resolved))


@pytest.fixture(autouse=True)
def isolated_article_writes(tmp_path,monkeypatch):
    global _active_root,_original_owned
    from _shared import common
    if _original_owned is None:_original_owned=common.owned
    _active_root=tmp_path
    # Existing modules import the same strict helper by value. Scope only those
    # aliases for this test; production containment and source constants stay intact.
    for module in list(sys.modules.values()):
        value=vars(module).get('owned') if module is not None else None
        if module is not None and (value is _original_owned or value is scoped_owned):
            monkeypatch.setattr(module,'owned',scoped_owned)
    try:yield
    finally:_active_root=None
