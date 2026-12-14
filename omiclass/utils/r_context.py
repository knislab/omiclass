"""Process-local protection for the shared embedded R interpreter."""
from contextlib import contextmanager
from threading import RLock

_lock = RLock()


@contextmanager
def r_context(ro):
    # joblib can use threads for nested calibration. ContextVar defaults are
    # not inherited by these threads, and embedded R itself is process-global.
    # Keep conversion and the complete R call together; Python preprocessing
    # and R interpreters in other processes remain independent and parallel.
    from rpy2.rinterface_lib import openrlib
    with _lock, openrlib.rlock, ro.conversion.localconverter(ro.default_converter):
        yield
