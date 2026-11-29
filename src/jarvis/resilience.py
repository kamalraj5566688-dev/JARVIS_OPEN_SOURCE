"""
resilience.py
=============
Small reliability primitives: exponential-backoff retry and a circuit breaker.

These are intentionally dependency-free so they can wrap network, subprocess,
or model calls without pulling in extra packages.
"""

import time
from collections.abc import Callable
from functools import wraps
from typing import TypeVar

T = TypeVar('T')


def retry(
    times: int = 3,
    delay: float = 0.5,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator: retry a callable with exponential backoff."""

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @wraps(fn)
        def wrapper(*args, **kwargs) -> T:
            last: BaseException | None = None
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:
                    last = exc
                    if attempt < times - 1:
                        time.sleep(delay * (2**attempt))
            if last is not None:
                raise last
            raise RuntimeError('retry exhausted without capturing an exception')

        return wrapper

    return decorator


class CircuitBreaker:
    """Trips after `failures` consecutive failures and stays open for `reset` seconds."""

    def __init__(self, failures: int = 5, reset: float = 30.0):
        self.failures = failures
        self.reset = reset
        self._count = 0
        self._opened_at = 0.0

    @property
    def is_open(self) -> bool:
        if self._opened_at and (time.time() - self._opened_at) < self.reset:
            return True
        if self._opened_at:
            self._opened_at = 0.0
            self._count = 0
        return False

    def allow(self) -> bool:
        return not self.is_open

    def record(self, ok: bool) -> None:
        if ok:
            self._count = 0
            return
        self._count += 1
        if self._count >= self.failures:
            self._opened_at = time.time()
