"""Coordinate HiGHS scheduler resets across PACT solves."""
from contextlib import contextmanager
from threading import Condition, local

try:
    from scipy.optimize._highspy._core import _Highs as Highs
except ImportError:  # The name is private to SciPy. Only a solve needs it.
    Highs = None


_idle, _worker, _active = Condition(), local(), 0


@contextmanager
def one_solver_thread(highs=Highs):
    """HiGHS 1.12 keeps the first solver width on each calling thread.

    Clear a previous caller's width once, while no other PACT solve runs.
    Workers can then solve together. All callers must keep the scheduler at one thread.
    """
    global _active
    if not hasattr(highs, "resetGlobalScheduler"):
        raise RuntimeError("this SciPy has no scipy.optimize._highspy._core._Highs.resetGlobalScheduler (SciPy 1.18.1 has it): "
                           "the release master cannot set HiGHS to one thread")
    with _idle:
        if not getattr(_worker, "ready", False):
            _idle.wait_for(lambda: not _active)
            highs.resetGlobalScheduler(True)
            _worker.ready = True
        _active += 1
    try:
        yield
    finally:
        with _idle:
            _active -= 1
            if not _active:
                _idle.notify_all()
