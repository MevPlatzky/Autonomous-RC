"""Runs a slow object detector beside the driving loop, so that steering never waits for it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
import threading

from autonomous_rc.behavior.types import Sighting
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception.types import LaneEstimate

_LOG = logging.getLogger(__name__)
Detect = Callable[[FramePacket, LaneEstimate], Sequence[Sighting]]


class AsyncSensor:
    """An ObjectSensor around a slow function. It always works on the newest picture and drops the ones in between."""

    def __init__(self, detect: Detect) -> None:
        self._detect = detect
        self._lock = threading.Condition()
        self._next: tuple[FramePacket, LaneEstimate] | None = None
        self._found: list[Sighting] = []
        self._stop = False
        self.failures = 0
        self.pictures = 0
        self._thread = threading.Thread(target=self._work, name="object-detector", daemon=True)
        self._thread.start()

    def look(self, packet: FramePacket, lane: LaneEstimate) -> Sequence[Sighting]:
        """Hand over the newest picture and return what was finished since the last call."""
        with self._lock:
            self._next = (packet, lane)
            found, self._found = self._found, []
            self._lock.notify()
        return found

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._lock.notify()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> AsyncSensor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _work(self) -> None:
        while True:
            with self._lock:
                self._lock.wait_for(lambda: self._stop or self._next is not None)
                if self._stop:
                    return
                job, self._next = self._next, None
            assert job is not None
            try:
                found = list(self._detect(*job))
            except Exception:  # a broken detector must not end the drive; the car keeps its lane without it
                self.failures += 1
                if self.failures in (1, 10, 100):
                    _LOG.exception("Object detector failed (%d times)", self.failures)
                continue
            with self._lock:
                self.pictures += 1
                self._found += found
