"""Core domain types and backend-agnostic contracts."""

from autonomous_rc.core.interfaces import Actuator, CarBackend, FrameSource
from autonomous_rc.core.types import (
    BatteryLevel,
    CameraProfileReport,
    ControlCommand,
    FramePacket,
    VideoMetadata,
)

__all__ = [
    "Actuator",
    "BatteryLevel",
    "CameraProfileReport",
    "CarBackend",
    "ControlCommand",
    "FramePacket",
    "FrameSource",
    "VideoMetadata",
]
