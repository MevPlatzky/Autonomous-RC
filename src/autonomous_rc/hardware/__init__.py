"""Isolated hardware protocol, RTSP capture, and battery monitoring."""

from autonomous_rc.hardware.battery import BatteryMonitor
from autonomous_rc.hardware.protocol import (
    RawDriveCommand,
    SocketUdpTransport,
    UdpCommandClient,
    UdpTransport,
)
from autonomous_rc.hardware.rtsp_reader import (
    DEFAULT_FFMPEG_EXTRA_OPTIONS,
    LatestFrameGrabber,
    StreamProbeResult,
    build_ffmpeg_capture_options,
    probe_rtsp_streams,
)

__all__ = [
    "BatteryMonitor",
    "DEFAULT_FFMPEG_EXTRA_OPTIONS",
    "LatestFrameGrabber",
    "RawDriveCommand",
    "SocketUdpTransport",
    "StreamProbeResult",
    "UdpCommandClient",
    "UdpTransport",
    "build_ffmpeg_capture_options",
    "probe_rtsp_streams",
]
