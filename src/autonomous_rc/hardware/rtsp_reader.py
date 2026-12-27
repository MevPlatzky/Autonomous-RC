"""Ultra-low-latency RTSP reader with FFmpeg options, sub-stream probing, and Latest-Frame-Only thread."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import ctypes
from dataclasses import dataclass, replace
import math
import os
import sys
import threading
import time
from typing import Any

import cv2

from autonomous_rc.core.types import FramePacket, VideoMetadata

DEFAULT_FFMPEG_EXTRA_OPTIONS = "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0"
OPTIONS_VAR = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
# FFmpeg studies a new stream for about 1.2 s before the first picture; a reopened one is already known.
FAST_OPEN_OPTIONS = "analyzeduration;200000"
REOPEN_PAUSE_S = 0.1
REOPEN_OPEN_TIMEOUT_S = 1.5
# A reopened stream shows nothing until its next key frame, so its first picture may take longer.
REOPENED_READ_FACTOR = 2.0
# After a silence the network delivers what it held back, up to seconds old: 7-21 ms apart on the real car, live
# pictures come every 40 ms. Until FRESH_PICTURES live ones came in a row, a picture is dropped if the reader hardly
# had to wait for it, or if its own time stamp lags behind by LATE_S compared to the pictures before the silence.
SILENCE_S = 0.25
MIN_LIVE_WAIT_S = 0.025
FRESH_PICTURES = 2
LATE_S = 0.2
MAX_LATE_CHECK_S = 2.5  # then the stamps are not believed any more: a camera may restart its clock
# The real frame rate is measured over the newest RATE_PICTURES pictures, once RATE_MIN_PICTURES came (2 s).
RATE_PICTURES = 100
RATE_MIN_PICTURES = 50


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


def _set_plugin_options(options: str) -> None:
    """Hand options to OpenCV's FFmpeg plugin on Windows, where it does not see os.environ.

    The plugin reads the environment of msvcrt.dll. So on Windows the configured options never apply
    and OpenCV uses its default, RTSP over TCP. That is kept on purpose: it is what the car has been
    driven with, and on a clean link the configured options gained nothing.
    """
    if sys.platform == "win32":
        ctypes.CDLL("msvcrt")._putenv(f"{OPTIONS_VAR}={options}".encode())


def _open_ffmpeg_capture(
    url: str,
    ffmpeg_options: str,
    buffer_size: int,
    *,
    decoder_threads: int = 1,
    open_timeout_s: float = 5.0,
    read_timeout_s: float = 5.0,
    fast: bool = False,
) -> Any:
    os.environ[OPTIONS_VAR] = f"{ffmpeg_options}|{FAST_OPEN_OPTIONS}" if fast else ffmpeg_options
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, round(open_timeout_s * 1000),
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, round(read_timeout_s * 1000),
        cv2.CAP_PROP_N_THREADS, decoder_threads,
    ]
    if fast:
        _set_plugin_options(f"rtsp_flags;prefer_tcp|{FAST_OPEN_OPTIONS}")
    try:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
    finally:
        if fast:
            _set_plugin_options("")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
    return cap


def _release(cap: Any) -> None:
    try:
        cap.release()
    except Exception:
        pass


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
    """Dedicated background capture thread keeping only the single newest frame.

    The thread owns the capture. When reading fails, or no picture comes for reopen_s, it reopens the
    stream again and again until pictures return or give_up_s has passed since the last one.
    frame_idx keeps growing across a reopen.
    """

    def __init__(
        self,
        source: str,
        capture_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        connect_timeout_s: float = 5.0,
        rtsp_transport: str = "udp",
        ffmpeg_options: str = DEFAULT_FFMPEG_EXTRA_OPTIONS,
        buffer_size: int = 1,
        decoder_threads: int = 1,
        reopen_s: float = 1.2,
        give_up_s: float = 3.5,
    ) -> None:
        self._source = source
        self._decoder_threads = decoder_threads
        self._reopen_s = reopen_s
        self._read_timeout_s = reopen_s  # of the current capture
        self._give_up_s = give_up_s
        self._reopen_attempts = 0
        self._capture_factory = capture_factory
        self._clock = clock
        self._connect_timeout_s = connect_timeout_s
        self._ffmpeg_options = build_ffmpeg_capture_options(rtsp_transport, ffmpeg_options)
        self._buffer_size = buffer_size

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest: FramePacket | None = None
        self._last_frame_time: float | None = None
        self._prev_frame_time: float | None = None
        self._fresh = FRESH_PICTURES  # live pictures in a row since the last silence, see SILENCE_S
        self._last_live_time: float | None = None
        self._late_check_until = float("-inf")
        self._stamp_offsets: deque[float] = deque(maxlen=50)  # arrival time - stamp, of recent live pictures
        self._live_times: deque[float] = deque(maxlen=RATE_PICTURES)  # arrivals without a silence between them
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

    @property
    def reopen_attempts(self) -> int:
        """How often the stream has been reopened, or tried to, since start()."""
        with self._lock:
            return self._reopen_attempts

    def _open(self, *, reopening: bool = False) -> Any:
        self._read_timeout_s = self._reopen_s * (REOPENED_READ_FACTOR if reopening else 1.0)
        if self._capture_factory is not None:
            cap = self._capture_factory(self._source)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, self._buffer_size)
            return cap
        return _open_ffmpeg_capture(
            self._source,
            self._ffmpeg_options,
            self._buffer_size,
            decoder_threads=self._decoder_threads,
            open_timeout_s=REOPEN_OPEN_TIMEOUT_S if reopening else self._connect_timeout_s,
            read_timeout_s=self._read_timeout_s,
            fast=reopening and self._reopen_attempts % 2 == 1,  # every other try is a plain one
        )

    def start(self) -> None:
        """Open the RTSP stream with low-latency flags and wait for the first frame."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event = threading.Event()  # a new one: a blocked old thread must stay stopped
        with self._lock:
            self._latest = None
            self._last_frame_time = None
            self._prev_frame_time = None
            self._fresh = FRESH_PICTURES
            self._last_live_time = None
            self._stamp_offsets.clear()
            self._live_times.clear()
            self._reopen_attempts = 0
            self._frame_idx = 0
            self._connected = False
            self._last_error = None

        cap = self._open()
        if not cap.isOpened():
            _release(cap)
            msg = f"Could not open video stream: {self._source}"
            with self._lock:
                self._last_error = msg
            raise ConnectionError(msg)

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        self._fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else 0.0
        self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._thread = threading.Thread(
            target=self._reader_loop,
            args=(cap, self._stop_event),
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

    def _reader_loop(self, cap: Any, stop: threading.Event) -> None:
        while not stop.is_set():
            error = "Video stream disconnected"
            try:
                got = self._read_picture(cap)
            except Exception as exc:
                got, error = False, f"Video read error: {exc}"
            if got:
                continue
            with self._cond:
                self._connected = False
                self._fresh = 0
                self._stamp_offsets.clear()  # a reopened stream has a new clock
                if not stop.is_set():
                    self._last_error = error
                self._cond.notify_all()
                never_worked = self._latest is None
            if never_worked:  # start() is still waiting and reports the error
                break
            _release(cap)
            cap = self._reopen(stop)
            if cap is None:
                return
        _release(cap)

    def _read_picture(self, cap: Any) -> bool:
        """Read one picture into the single slot. False: the capture is dead (also after a read timeout)."""
        started = self._clock()
        convert_ms: float | None = None
        if hasattr(cap, "grab"):
            if not cap.grab():
                return False
            now = self._clock()  # the picture has arrived; copying it out still takes a few ms
            if now - started >= self._read_timeout_s:
                return False  # interrupted by the timeout: only a leftover of the decoder, no new picture
            if self._is_backlog(now, now - started, float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0):
                return True
            ok, frame = cap.retrieve()
            convert_ms = (self._clock() - now) * 1000.0
        else:
            ok, frame = cap.read()
            now = self._clock()
            if ok and self._is_backlog(now, now - started):
                return True
        if not ok or frame is None:
            return False
        h, w = frame.shape[:2]
        with self._cond:
            self._latest = FramePacket(
                timestamp=now,
                frame_idx=self._frame_idx,
                image=frame,
                grab_ms=(now - started) * 1000.0,
                convert_ms=convert_ms,
            )
            self._frame_idx += 1
            self._prev_frame_time, self._last_frame_time = self._last_frame_time, now
            self._width = w
            self._height = h
            self._connected = True
            self._last_error = None
            self._cond.notify_all()
        return True

    def _is_backlog(self, now: float, waited_s: float, stamp_s: float = 0.0) -> bool:
        """Count live pictures after a silence. True: this one is old and is dropped. stamp_s 0: unknown."""
        offset = now - stamp_s if stamp_s > 0.0 else None
        with self._lock:
            if waited_s >= SILENCE_S:
                self._fresh = 0
                self._live_times.clear()
                silent_s = now - self._last_live_time if self._last_live_time is not None else 0.0
                self._late_check_until = now + min(silent_s, MAX_LATE_CHECK_S)
                return False  # shown, but it may be as old as the silence
            if self._fresh < FRESH_PICTURES:
                late = (
                    offset is not None
                    and now < self._late_check_until
                    and len(self._stamp_offsets) > 0
                    and offset - min(self._stamp_offsets) > LATE_S
                )
                if late or waited_s < MIN_LIVE_WAIT_S:
                    self._fresh = 0
                    return True
                self._fresh += 1
            else:
                self._last_live_time = now
                self._live_times.append(now)
                if offset is not None:
                    self._stamp_offsets.append(offset)
            return False

    def _reopen(self, stop: threading.Event) -> Any:
        """Open the stream again, repeatedly. None: stopped, or silent for longer than give_up_s."""
        while not stop.wait(REOPEN_PAUSE_S):
            if self.frame_age_ms() > self._give_up_s * 1000.0:
                return None
            with self._lock:
                self._reopen_attempts += 1
            try:
                cap = self._open(reopening=True)
            except Exception:
                continue
            if cap.isOpened():
                return cap
            _release(cap)
        return None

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
                    packet = self._latest
                    queue_s = self._clock() - packet.timestamp - (packet.convert_ms or 0.0) / 1000.0
                    return replace(packet, queue_ms=max(0.0, queue_s * 1000.0))
                if self._stop_event.is_set():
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

    def is_live(self, window_s: float) -> bool:
        """True if two pictures in a row came within window_s and both are live ones, not backlog."""
        with self._lock:
            if self._prev_frame_time is None or self._last_frame_time is None:
                return False
            return self._fresh >= FRESH_PICTURES and self._clock() - self._prev_frame_time <= window_s

    def get_metadata(self) -> VideoMetadata:
        """Size and frame rate. The rate is measured once enough pictures came: the car announces 30 but sends 25."""
        with self._lock:
            fps = self._fps if self._fps > 0.0 else 25.0
            times = self._live_times
            if len(times) >= RATE_MIN_PICTURES and times[-1] > times[0]:
                fps = (len(times) - 1) / (times[-1] - times[0])
            return VideoMetadata(
                width=self._width,
                height=self._height,
                fps=fps,
                frame_count=None,
            )

    def stop(self) -> None:
        """Idempotently stop the capture thread, which releases the video handle itself.

        A thread that is blocked inside OpenCV (no video, or reopening) is not waited for: it ends on
        its own after the read or open timeout. Releasing its capture from here could crash.
        """
        self._stop_event.set()
        with self._cond:
            self._connected = False
            self._cond.notify_all()

        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.5)
