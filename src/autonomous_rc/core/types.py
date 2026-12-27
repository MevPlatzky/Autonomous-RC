"""Core domain types shared across all backends and pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np


@dataclass(frozen=True)
class FramePacket:
    """Single captured video frame from any FrameSource."""

    timestamp: float
    frame_idx: int
    image: np.ndarray
    # Live camera only, milliseconds: wait + decode, colour conversion, time spent waiting for the control thread.
    grab_ms: float | None = None
    convert_ms: float | None = None
    queue_ms: float | None = None


@dataclass(frozen=True)
class ControlCommand:
    """Canonical normalized driving command.

    wheel: [0.0, 100.0] where 50.0 = straight, < 50.0 = left, > 50.0 = right.
    speed: [0.0, 100.0] where 0.0 = stop, 100.0 = max configured speed.
    reverse: the speed is meant backwards. Lane keeping never sets it; only manoeuvres such as parking do.
    """

    wheel: float = 50.0
    speed: float = 0.0
    reverse: bool = False

    @property
    def signed_speed(self) -> float:
        """Speed percent, negative when driving backwards."""
        return -self.speed if self.reverse else self.speed

    def clamped(self) -> ControlCommand:
        """Return a copy bounded to [0.0, 100.0], rejecting non-finite numbers."""
        wheel_f = float(self.wheel)
        speed_f = float(self.speed)
        if not math.isfinite(wheel_f) or not math.isfinite(speed_f):
            raise ValueError(
                f"ControlCommand values must be finite (got wheel={self.wheel!r}, speed={self.speed!r})"
            )
        return ControlCommand(
            wheel=max(0.0, min(100.0, wheel_f)),
            speed=max(0.0, min(100.0, speed_f)),
            reverse=self.reverse,
        )

    @classmethod
    def stop(cls) -> ControlCommand:
        """Neutral-steering full-stop command."""
        return cls(wheel=50.0, speed=0.0)


class BatteryLevel(str, Enum):
    """Discrete battery status levels."""

    FULL = "Full"
    MEDIUM = "Medium"
    EMPTY = "Empty"


@dataclass(frozen=True)
class VideoMetadata:
    """Native stream or video-file metadata."""

    width: int
    height: int
    fps: float
    frame_count: int | None


@dataclass(frozen=True)
class CameraProfileReport:
    """Profiling summary generated from a captured sample clip."""

    clip_path: str
    width: int
    height: int
    frame_count: int
    duration_s: float
    effective_fps: float
