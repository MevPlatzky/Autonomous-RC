"""Backend-agnostic domain contracts (Hexagonal Ports)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from autonomous_rc.core.types import (
    BatteryLevel,
    ControlCommand,
    FramePacket,
    VideoMetadata,
)


class FrameSource(ABC):
    """Read-only source of canonical FramePacket records."""

    @abstractmethod
    def open(self) -> None:
        """Initialize the underlying video stream or file."""

    @abstractmethod
    def read_frame(self) -> FramePacket | None:
        """Return the next available FramePacket, or None on EOF/closed stream."""

    @abstractmethod
    def get_metadata(self) -> VideoMetadata:
        """Return native frame dimensions, FPS, and frame count if known."""

    @abstractmethod
    def close(self) -> None:
        """Idempotently release video resources."""


class Actuator(ABC):
    """Command sink accepting canonical ControlCommand outputs."""

    @abstractmethod
    def send_command(self, command: ControlCommand) -> None:
        """Clamp and apply/record a canonical ControlCommand."""

    @abstractmethod
    def emergency_stop(self) -> None:
        """Immediately halt motion and center steering (wheel=50.0, speed=0.0)."""


class CarBackend(FrameSource, Actuator, ABC):
    """Composite interface implemented by all vehicle/video/simulator backends."""

    @abstractmethod
    def get_battery_status(self) -> BatteryLevel:
        """Return current discrete battery status (Full / Medium / Empty)."""

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
