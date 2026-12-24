"""Shared offline test doubles and fixtures for pytest."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
import pytest


class FakeClock:
    """Thread-safe deterministic monotonic clock for offline unit tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    @property
    def now(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._now += float(seconds)
            return self._now


class MockUdpTransport:
    """In-memory UDP transport capturing all outgoing packets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.closed = False

    def send(self, payload: bytes, address: tuple[str, int]) -> None:
        with self._lock:
            self.sent.append((bytes(payload), address))

    def close(self) -> None:
        with self._lock:
            self.closed = True

    def snapshot(self) -> list[tuple[bytes, tuple[str, int]]]:
        with self._lock:
            return list(self.sent)

    def clear(self) -> None:
        with self._lock:
            self.sent.clear()


class FakeVideoCapture:
    """Configurable in-memory stand-in for cv2.VideoCapture."""

    def __init__(
        self,
        frames: list[np.ndarray] | None = None,
        *,
        opened: bool = True,
        width: int = 160,
        height: int = 120,
        fps: float = 25.0,
        loop: bool = False,
        frame_fn: Callable[[int], tuple[bool, np.ndarray | None]] | None = None,
        read_delay_s: float = 0.0,
    ) -> None:
        self._opened = opened
        self._frames = list(frames) if frames is not None else []
        self._width = width
        self._height = height
        self._fps = fps
        self._loop = loop
        self._frame_fn = frame_fn
        self._read_delay_s = read_delay_s
        self._idx = 0
        self.released = False
        self.set_calls: list[tuple[int, float]] = []
        self._lock = threading.Lock()

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._read_delay_s > 0:
            time.sleep(self._read_delay_s)
        with self._lock:
            if not self._opened or self.released:
                return False, None
            current_idx = self._idx
            self._idx += 1

        if self._frame_fn is not None:
            return self._frame_fn(current_idx)

        if not self._frames:
            return False, None

        if current_idx >= len(self._frames):
            if self._loop:
                return True, self._frames[current_idx % len(self._frames)].copy()
            return False, None

        return True, self._frames[current_idx].copy()

    def set(self, prop_id: int, value: float) -> bool:
        with self._lock:
            self.set_calls.append((prop_id, value))
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self._fps)
        if prop_id == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self._frames))
        return 0.0

    def release(self) -> None:
        with self._lock:
            self.released = True


def make_test_frame(
    value: int,
    width: int = 160,
    height: int = 120,
) -> np.ndarray:
    """Build a deterministic BGR uint8 test frame filled with a gradient/value."""
    frame = np.full((height, width, 3), value % 256, dtype=np.uint8)
    frame[0, 0] = (value % 256, (value * 2) % 256, (value * 3) % 256)
    return frame


def make_synthetic_mp4(
    path: Path,
    *,
    num_frames: int = 10,
    width: int = 160,
    height: int = 120,
    fps: float = 25.0,
) -> Path:
    """Write a small synthetic MP4 video file for offline playback tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for synthetic MP4: {path}")
    try:
        for idx in range(num_frames):
            writer.write(make_test_frame(idx * 20, width=width, height=height))
    finally:
        writer.release()
    return path


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def default_config(repo_root: Path) -> Any:
    from autonomous_rc.config import load_config

    return load_config(repo_root / "config.yaml")
