"""Bounded telemetry for standalone and benchmark jobs, including descendants."""
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import warnings


@contextmanager
def bounded(logs,scratch,source):
    from . import telemetry
    from omiclass.train import execution
    old=(telemetry._writer,telemetry._installed_pid,execution.emit,warnings.showwarning,logging.Logger.handle)
    bootstrap=Path(scratch)/'bootstrap';bootstrap.mkdir()
    (bootstrap/'sitecustomize.py').write_text(
        'import os\nif os.environ.get("OMICLASS_CPU_LOG_DIR"):\n'
        '    from omiclass_runtime.telemetry import install\n    install()\n')
    values=dict(OMICLASS_CPU_LOG_DIR=str(logs),OMICLASS_CPU_LOG_LOCK=str(Path(scratch)/'log.lock'),
        PYTHONPATH=os.pathsep.join([str(bootstrap),str(source),str(Path(source)/'full_runs'),os.environ.get('PYTHONPATH','')]))
    saved={k:os.environ.get(k) for k in [*values,'OMICLASS_PROGRESS_FILE']}
    os.environ.update(values);os.environ.pop('OMICLASS_PROGRESS_FILE',None)
    telemetry._writer=None;telemetry._installed_pid=None
    telemetry.install()
    try:
        with telemetry.capture_output(telemetry._writer):
            yield
    finally:
        telemetry._writer.flush()
        telemetry._writer,telemetry._installed_pid,execution.emit,warnings.showwarning,logging.Logger.handle=old
        for key,val in saved.items():
            if val is None:os.environ.pop(key,None)
            else:os.environ[key]=val
