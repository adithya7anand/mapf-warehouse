"""Interruptible wall-clock limits for the main thread on macOS and Linux."""

import signal
import threading
from contextlib import contextmanager
from time import monotonic


class DeadlineExceeded(TimeoutError):
    def __init__(self, kind: str):
        self.kind = kind
        super().__init__(f"{kind} wall-clock limit reached")


@contextmanager
def deadline(seconds: float | None, kind: str):
    """Nested limits retain the earlier deadline and restore the outer timer."""
    if seconds is None:
        yield
        return
    if not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread():
        raise RuntimeError("wall-clock limits require the main thread on macOS/Linux")
    previous = signal.getsignal(signal.SIGALRM)
    remaining, interval = signal.getitimer(signal.ITIMER_REAL)
    started = monotonic()
    outer_first = remaining > 0 and remaining <= seconds

    def expired(signum, frame):
        if outer_first and callable(previous):
            previous(signum, frame)
        raise DeadlineExceeded(kind)

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, min(remaining, seconds) if outer_first else seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if remaining:
            signal.setitimer(signal.ITIMER_REAL, max(1e-6, remaining - (monotonic() - started)),
                             interval)
