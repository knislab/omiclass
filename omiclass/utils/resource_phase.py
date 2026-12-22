"""Optional allocation-local CPU leases at quiescent framework boundaries.

Ordinary API execution is unchanged. Only the root worker can negotiate; joblib
children and nested phases inherit their parent's grant. The dispatcher changes
affinity before acknowledging a request, never during an active fit.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import inspect
import os
from pathlib import Path
import time
from uuid import uuid4

_depth=ContextVar('omiclass_resource_phase_depth',default=0)


def owner():
    return (os.environ.get('OMICLASS_PHASE_OWNER')==str(os.getpid()) and
            bool(os.environ.get('OMICLASS_PHASE_DIRECTORY')))


def negotiate(jobs, name):
    from omiclass_runtime.io import atomic
    root=Path(os.environ['OMICLASS_PHASE_DIRECTORY']);nonce=uuid4().hex
    atomic(root/'phase-request.json',dict(pid=os.getpid(),nonce=nonce,jobs=jobs,phase=name))
    deadline=time.monotonic()+float(os.environ.get('OMICLASS_PHASE_TIMEOUT','30'))
    while time.monotonic()<deadline:
        try:
            reply=json.loads((root/'phase-grant.json').read_text())
            if reply['nonce']==nonce:return reply['jobs']
        except (OSError,ValueError,KeyError):pass
        time.sleep(.02)
    # No uncoordinated fallback can steal another worker's CPUs.
    raise RuntimeError('Allocation CPU lease coordinator did not acknowledge a safe boundary')


@contextmanager
def phase(name, jobs=None):
    if not owner() or _depth.get() or os.environ.get('OMICLASS_PHASE_QUARANTINE'):
        yield;return
    token=_depth.set(1)
    normal=False
    try:
        maximum=int(os.environ['OMICLASS_POOL_MAX_CPUS'])
        negotiate(min(maximum,max(1,jobs)) if jobs is not None else maximum,name)
        yield
        normal=True
    finally:
        # An aborted native/joblib fit may still be cleaning up descendants.
        # Keep its lease until the dispatcher kills the worker session; never
        # hand those CPUs to another stage during exception unwinding.
        try:
            if normal:negotiate(1,'idle')
            else:os.environ['OMICLASS_PHASE_QUARANTINE']='1'
        finally:_depth.reset(token)


def phased(function):
    signature=inspect.signature(function)
    @wraps(function)
    def execute(*args,**kwargs):
        if not owner() or _depth.get():return function(*args,**kwargs)
        arguments=signature.bind_partial(*args,**kwargs).arguments
        count=arguments.get('outer_splits')
        if function.__name__=='calibrate_within_training':count=arguments.get('cv')
        if function.__name__=='stacking_oof':count=arguments.get('splits')
        if function.__name__=='_fit_search':
            cv=arguments['search'].cv
            if isinstance(cv,list):count=len(cv)
            elif hasattr(cv,'get_n_splits'):count=cv.get_n_splits(arguments['X'],arguments['y'])
        with phase(function.__qualname__,count if isinstance(count,int) else None):
            return function(*args,**kwargs)
    return execute
