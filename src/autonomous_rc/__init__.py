"""Autonomous FPV RC Car framework (I2SE Ex4)."""

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control import (
    ControllerDebug,
    PidSpeedController,
    SteeringControllerState,
)
from autonomous_rc.core import (
    Actuator,
    BatteryLevel,
    CameraProfileReport,
    CarBackend,
    ControlCommand,
    FramePacket,
    FrameSource,
    VideoMetadata,
)
from autonomous_rc.perception import (
    ColorSample,
    LaneDetector,
    LaneEstimate,
    OverlayRenderer,
    TrackingStatus,
    profile_from_color_sample,
    sample_track_colors,
)
from autonomous_rc.pipeline import AutonomousPipeline, PipelineRunSummary, StepResult
from autonomous_rc.recording import (
    CSV_HEADER,
    RaceRecorder,
    RaceRecordingBundle,
    TelemetryRecord,
)

__all__ = [
    "Actuator",
    "AppConfig",
    "AutonomousPipeline",
    "BatteryLevel",
    "CSV_HEADER",
    "CameraProfileReport",
    "CarBackend",
    "ColorSample",
    "ControlCommand",
    "ControllerDebug",
    "FramePacket",
    "FrameSource",
    "LaneDetector",
    "LaneEstimate",
    "OverlayRenderer",
    "PidSpeedController",
    "PipelineRunSummary",
    "RaceRecorder",
    "RaceRecordingBundle",
    "SteeringControllerState",
    "StepResult",
    "TelemetryRecord",
    "TrackingStatus",
    "VideoMetadata",
    "load_config",
    "profile_from_color_sample",
    "sample_track_colors",
]
