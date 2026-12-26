"""Protects the small server and the free request limit from too many requests."""

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from image_descriptor.errors import ImageDescriptorError


class BusyError(ImageDescriptorError):
    """Too many photos at the same time, or from the same visitor."""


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


class PhotoQueue:
    """Lets one photo at a time reach the detector while only a few others wait."""

    def __init__(self, photos: int, seconds: float) -> None:
        """Accept this many photos, with the one being examined, for at most these seconds."""
        self._places = threading.Semaphore(photos)
        self._turn = threading.Lock()
        self._seconds = seconds

    @contextmanager
    def turn(self) -> Iterator[None]:
        """Wait for the detector, or raise BusyError if the queue is full or too slow."""
        if not self._places.acquire(blocking=False):
            raise _queue_is_full()
        try:
            if not self._turn.acquire(timeout=self._seconds):
                raise _queue_is_full()
            try:
                yield
            finally:
                self._turn.release()
        finally:
            self._places.release()


def _queue_is_full() -> BusyError:
    return BusyError("Many photos are waiting right now. Try again in a minute.")
