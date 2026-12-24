"""Offline unit tests for ultra-low-latency RTSP reader and sub-stream probing."""

from __future__ import annotations

import threading
import time

import cv2
import pytest

from autonomous_rc.hardware.rtsp_reader import (
    LatestFrameGrabber,
    build_ffmpeg_capture_options,
    probe_rtsp_streams,
)
from conftest import FakeClock, FakeVideoCapture, make_test_frame


def test_build_ffmpeg_capture_options() -> None:
    opts = build_ffmpeg_capture_options(
        "udp",
        "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0",
    )
    assert opts == "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0"

    # Deduplicates any pre-existing rtsp_transport key
    tcp_opts = build_ffmpeg_capture_options("TCP", "rtsp_transport;udp|fflags;nobuffer")
    assert tcp_opts == "rtsp_transport;tcp|fflags;nobuffer"

    with pytest.raises(ValueError):
        build_ffmpeg_capture_options("http", "fflags;nobuffer")


def test_probe_rtsp_streams_reports_open_and_fail() -> None:
    clock = FakeClock()

    def factory(url: str) -> FakeVideoCapture:
        if "ch00_1" in url:
            def frame_fn(idx: int):
                clock.advance(0.04)  # 25 FPS
                return True, make_test_frame(idx, width=640, height=360)

            return FakeVideoCapture(frame_fn=frame_fn, width=640, height=360, fps=25.0)
        return FakeVideoCapture(opened=False)

    results = probe_rtsp_streams(
        ["rtsp://car/live/ch00_1", "rtsp://car/live/ch01_1"],
        probe_seconds=0.12,
        capture_factory=factory,
        clock=clock,
    )
    assert len(results) == 2
    assert results[0].opened is True
    assert (results[0].width, results[0].height) == (640, 360)
    assert results[0].measured_fps == pytest.approx(25.0, rel=0.05)
    assert results[0].error is None

    assert results[1].opened is False
    assert results[1].error is not None


def test_latest_frame_grabber_overwrites_stale_frames_and_sets_buffer_size() -> None:
    clock = FakeClock(start=10.0)
    stall = threading.Event()

    def frame_fn(idx: int):
        if idx >= 6:
            stall.wait(timeout=2.0)
            return False, None
        return True, make_test_frame(idx % 200, width=160, height=120)

    cap = FakeVideoCapture(frame_fn=frame_fn, width=160, height=120, fps=25.0)
    grabber = LatestFrameGrabber(
        "rtsp://fake/stream",
        capture_factory=lambda _: cap,
        clock=clock,
        connect_timeout_s=2.0,
        buffer_size=1,
    )
    grabber.start()
    try:
        assert (cv2.CAP_PROP_BUFFERSIZE, 1) in cap.set_calls
        latest = grabber.wait_for_new_frame(4, timeout_s=2.0)
        assert latest is not None
        assert latest.frame_idx >= 5  # Older buffered frames discarded
        assert grabber.is_connected is True
        assert grabber.frame_age_ms() == pytest.approx(0.0)

        clock.advance(0.6)
        assert grabber.frame_age_ms() == pytest.approx(600.0)
    finally:
        stall.set()
        grabber.stop()
        assert cap.released is True


def test_latest_frame_grabber_disconnect_marks_unconnected() -> None:
    clock = FakeClock()
    cap = FakeVideoCapture(frames=[make_test_frame(1)], loop=False)
    grabber = LatestFrameGrabber(
        "rtsp://fake/stream",
        capture_factory=lambda _: cap,
        clock=clock,
        connect_timeout_s=2.0,
    )
    grabber.start()
    try:
        deadline = time.monotonic() + 1.0
        while grabber.is_connected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert grabber.is_connected is False
        assert grabber.last_error is not None
    finally:
        grabber.stop()
