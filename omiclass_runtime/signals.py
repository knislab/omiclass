"""Cooperative wall-time warnings and immediate termination of the current unit."""
from contextlib import contextmanager
import signal
import threading

_warning = threading.Event()


class InterruptedRun(BaseException):
    """Not a failed scientific fit. Last completed checkpoint remains usable."""


def boundary():
    if _warning.is_set():
        raise InterruptedRun('Wall-time warning: stopped at a committed work boundary')


@contextmanager
def handling():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    old={}
    def handler(number, frame):
        if number == getattr(signal,'SIGUSR1',None):
            _warning.set()
        else:
            raise InterruptedRun('Terminated by signal ' + str(number))
    try:
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            old[number]=signal.signal(number,handler)
        yield
    finally:
        for number,previous in old.items():
            signal.signal(number,previous)
        _warning.clear()
