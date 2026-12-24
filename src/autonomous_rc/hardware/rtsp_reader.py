"""Ultra-low-latency RTSP reader with FFmpeg options, sub-stream probing, and Latest-Frame-Only thread."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import os
import threading
import time
from typing import Any

import cv2

from autonomous_rc.core.types import FramePacket, VideoMetadata

DEFAULT_FFMPEG_EXTRA_OPTIONS = "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0"


@dataclass(frozen=True)
class StreamProbeResult:
    """Result from probing one candidate RTSP stream URL."""

    url: str
    opened: bool
    width: int
    height: int
    measured_fps: float
    error: str | None


def build_ffmpeg_capture_options(transport: str, extra_options: str = DEFAULT_FFMPEG_EXTRA_OPTIONS) -> str:
    """Build a valid OPENCV_FFMPEG_CAPTURE_OPTIONS string preferring low latency."""
    transport_norm = transport.strip().lower()
    if transport_norm not in {"udp", "tcp"}:
        raise ValueError(f"rtsp_transport must be 'udp' or 'tcp' (got {transport!r})")

    parts = [f"rtsp_transport;{transport_norm}"]
    for token in extra_options.split("|"):
        cleaned = token.strip()
        if not cleaned:
            continue
        if cleaned.lower().startswith("rtsp_transport;"):
            continue
        parts.append(cleaned)
    return "|".join(parts)


def _open_ffmpeg_capture(url: str, ffmpeg_options: str, buffer_size: int) -> Any:
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = ffmpeg_options
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
    return cap


def probe_rtsp_streams(
    urls: list[str] | tuple[str, ...],
    *,
    rtsp_transport: str = "udp",
    ffmpeg_options: str = DEFAULT_FFMPEG_EXTRA_OPTIONS,
    buffer_size: int = 1,
    probe_seconds: float = 1.5,
    capture_factory: Callable[[str], Any] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> list[StreamProbeResult]:
    """Probe candidate RTSP URLs with low-latency flags to discover sub-streams."""
    combined_opts = build_ffmpeg_capture_options(rtsp_transport, ffmpeg_options)
    results: list[StreamProbeResult] = []

    for url in urls:
        cap = None
        try:
            if capture_factory is not None:
                cap = capture_factory(url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
            else:
                cap = _open_ffmpeg_capture(url, combined_opts, buffer_size)

            if not cap.isOpened():
                results.append(
                    StreamProbeResult(
                        url=url,
                        opened=False,
                        width=0,
                        height=0,
                        measured_fps=0.0,
                        error="could not open stream",
                    )
                )
                continue

            start_t = clock()
            frame_count = 0
            width = 0
            height = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frame_count += 1
                if width == 0 or height == 0:
                    height, width = frame.shape[:2]
                if clock() - start_t >= probe_seconds:
                    break

            if frame_count == 0:
                results.append(
                    StreamProbeResult(
                        url=url,
                        opened=False,
                        width=0,
                        height=0,
                        measured_fps=0.0,
                        error="stream opened but delivered no frames",
                    )
                )
                continue

            elapsed = clock() - start_t
            if elapsed > 0.0:
                measured_fps = frame_count / elapsed
            else:
                raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
                measured_fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else 0.0

            results.append(
                StreamProbeResult(
                    url=url,
                    opened=True,
                    width=width,
                    height=height,
                    measured_fps=measured_fps,
                    error=None,
                )
            )
        except Exception as exc:
            results.append(
                StreamProbeResult(
                    url=url,
                    opened=False,
                    width=0,
                    height=0,
                    measured_fps=0.0,
                    error=str(exc),
                )
            )
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    return results


class LatestFrameGrabber:
    """Dedicated background capture thread keeping only the single newest frame."""

    def __init__(
        self,
        source: str,
        capture_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        connect_timeout_s: float = 5.0,
        rtsp_transport: str = "udp",
        ffmpeg_options: str = DEFAULT_FFMPEG_EXTRA_OPTIONS,
        buffer_size: int = 1,
    ) -> None:
        self._source = source
        self._capture_factory = capture_factory
        self._clock = clock
        self._connect_timeout_s = connect_timeout_s
        self._ffmpeg_options = build_ffmpeg_capture_options(rtsp_transport, ffmpeg_options)
        self._buffer_size = buffer_size

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: Any = None

        self._latest: FramePacket | None = None
        self._last_frame_time: float | None = None
        self._frame_idx = 0
        self._connected = False
        self._last_error: str | None = None
        self._width = 0
        self._height = 0
        self._fps = 0.0

    @property
    def ffmpeg_options(self) -> str:
        return self._ffmpeg_options

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def start(self) -> None:
        """Open the RTSP stream with low-latency flags and wait for the first frame."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        with self._lock:
            self._latest = None
            self._last_frame_time = None
            self._frame_idx = 0
            self._connected = False
            self._last_error = None

        if self._capture_factory is not None:
            cap = self._capture_factory(self._source)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, self._buffer_size)
        else:
            cap = _open_ffmpeg_capture(self._source, self._ffmpeg_options, self._buffer_size)

        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            msg = f"Could not open video stream: {self._source}"
            with self._lock:
                self._last_error = msg
            raise ConnectionError(msg)

        self._cap = cap
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        self._fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else 0.0
        self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._thread = threading.Thread(
            target=self._reader_loop,
            name="LatestFrameGrabber",
            daemon=True,
        )
        self._thread.start()

        # Use real monotonic time for the Condition wait deadline so a FakeClock never deadlocks.
        deadline = time.monotonic() + self._connect_timeout_s
        with self._cond:
            while self._latest is None and self._last_error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)

            if self._latest is None:
                err = self._last_error or (
                    f"Timed out after {self._connect_timeout_s:.1f}s waiting for first frame from {self._source}"
                )
                self._last_error = err
                self._connected = False
                should_abort = True
            else:
                should_abort = False

        if should_abort:
            self.stop()
            raise ConnectionError(err)

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break
            try:
                ok, frame = cap.read()
            except Exception as exc:
                with self._cond:
                    self._connected = False
                    self._last_error = f"Video read error: {exc}"
                    self._cond.notify_all()
                break

            if not ok or frame is None:
                with self._cond:
                    self._connected = False
                    if not self._stop_event.is_set():
                        self._last_error = "Video stream disconnected"
                    self._cond.notify_all()
                break

            now = self._clock()
            h, w = frame.shape[:2]
            with self._cond:
                packet = FramePacket(timestamp=now, frame_idx=self._frame_idx, image=frame)
                self._frame_idx += 1
                self._latest = packet
                self._last_frame_time = now
                self._width = w
                self._height = h
                self._connected = True
                self._last_error = None
                self._cond.notify_all()

    def get_latest(self) -> FramePacket | None:
        """Return the single freshest FramePacket without queueing older frames."""
        with self._lock:
            return self._latest

    def wait_for_new_frame(
        self,
        last_frame_idx: int,
        timeout_s: float = 0.1,
    ) -> FramePacket | None:
        """Wait briefly for a frame strictly newer than last_frame_idx."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            while True:
                if self._latest is not None and self._latest.frame_idx > last_frame_idx:
                    return self._latest
                if self._stop_event.is_set() or (not self._connected and self._last_error is not None):
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._cond.wait(timeout=remaining)

    def frame_age_ms(self) -> float:
        """Milliseconds elapsed since the most recent frame arrived."""
        with self._lock:
            if self._last_frame_time is None:
                return float("inf")
            age_s = self._clock() - self._last_frame_time
        return max(0.0, age_s * 1000.0)

    def get_metadata(self) -> VideoMetadata:
        with self._lock:
            return VideoMetadata(
                width=self._width,
                height=self._height,
                fps=self._fps if self._fps > 0.0 else 25.0,
                frame_count=None,
            )

    def stop(self) -> None:
        """Idempotently stop the capture thread and release the video handle."""
        self._stop_event.set()
        with self._cond:
            self._connected = False
            self._cond.notify_all()

        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
