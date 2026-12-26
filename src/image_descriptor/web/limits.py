"""Protects the small server and the free request limit from too many requests."""

import threading
import time
from collections import deque
from collections.abc import Callable


class RequestLimiter:
    """Allows each visitor a number of requests within a period of time."""

    def __init__(
        self, allowed: int, seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._allowed = allowed
        self._seconds = seconds
        self._clock = clock
        self._times: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allows(self, visitor: str) -> bool:
        """Count this request and tell whether it may continue."""
        now = self._clock()
        with self._lock:
            self._forget_before(now - self._seconds)
            times = self._times.setdefault(visitor, deque())
            if len(times) >= self._allowed:
                return False
            times.append(now)
            return True

    def _forget_before(self, limit: float) -> None:
        for visitor, times in list(self._times.items()):
            while times and times[0] <= limit:
                times.popleft()
            if not times:
                del self._times[visitor]
