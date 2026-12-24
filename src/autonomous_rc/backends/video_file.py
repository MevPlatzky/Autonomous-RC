"""Offline MP4 video playback backend implementing CarBackend."""

from __future__ import annotations

import math
from pathlib import Path

import cv2

from autonomous_rc.core.interfaces import CarBackend
from autonomous_rc.core.types import (
    BatteryLevel,
    ControlCommand,
    FramePacket,
    VideoMetadata,
)


class VideoFileBackend(CarBackend):
    """Reads recorded MP4 FPV files sequentially and absorbs ControlCommands safely."""

    def __init__(self, video_path: str | Path, fallback_fps: float = 25.0) -> None:
        if fallback_fps <= 0.0:
            raise ValueError("fallback_fps must be > 0")
        self._video_path = Path(video_path)
        self._fallback_fps = float(fallback_fps)

        self._cap: cv2.VideoCapture | None = None
        self._frame_idx = 0
        self._metadata = VideoMetadata(
            width=0,
            height=0,
            fps=self._fallback_fps,
            frame_count=None,
        )
        self._last_command = ControlCommand.stop()

    @property
    def last_command(self) -> ControlCommand:
        return self._last_command

    def open(self) -> None:
        """Validate path and open the MP4 container."""
        if not self._video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self._video_path}")

        cap = cv2.VideoCapture(str(self._video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open video file: {self._video_path}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else self._fallback_fps
        raw_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = raw_count if raw_count > 0 else None

        self._cap = cap
        self._frame_idx = 0
        self._metadata = VideoMetadata(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=fps,
            frame_count=frame_count,
        )

    def read_frame(self) -> FramePacket | None:
        """Return the next sequential FramePacket, or None cleanly on EOF/closed."""
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        idx = self._frame_idx
        self._frame_idx += 1
        return FramePacket(
            timestamp=idx / self._metadata.fps,
            frame_idx=idx,
            image=frame,
        )

    def get_metadata(self) -> VideoMetadata:
        return self._metadata

    def send_command(self, command: ControlCommand) -> None:
        """Clamp and store the command with zero hardware side effects."""
        self._last_command = command.clamped()

    def emergency_stop(self) -> None:
        """Store neutral-stop command."""
        self._last_command = ControlCommand.stop()

    def get_battery_status(self) -> BatteryLevel:
        """Offline replay is not battery-constrained."""
        return BatteryLevel.FULL

    def close(self) -> None:
        """Idempotently release the underlying VideoCapture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
