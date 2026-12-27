"""Offline unit tests for ultra-low-latency RTSP reader and sub-stream probing."""

from __future__ import annotations

import threading
import time

import cv2
import pytest

from autonomous_rc.hardware import rtsp_reader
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


@pytest.mark.parametrize(("pictures", "expected_fps"), [(80, 25.0), (20, 30.0)])
def test_frame_rate_is_measured_not_taken_from_the_stream(pictures: int, expected_fps: float) -> None:
    """The car's stream announces 30 FPS but sends 25, which made recordings play 20 % too fast."""
    clock = FakeClock(start=10.0)
    done, hold = threading.Event(), threading.Event()

    def frame_fn(idx: int):
        if idx >= pictures:
            done.set()
            hold.wait(timeout=5.0)
            return False, None
        clock.advance(0.04)
        return True, make_test_frame(idx)

    cap = FakeVideoCapture(frame_fn=frame_fn, fps=30.0)
    grabber = LatestFrameGrabber("rtsp://fake/stream", capture_factory=lambda _: cap, clock=clock)
    grabber.start()
    try:
        assert done.wait(timeout=5.0)
        assert grabber.get_metadata().fps == pytest.approx(expected_fps, abs=0.1)
    finally:
        hold.set()
        grabber.stop()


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


def test_reader_reopens_a_dead_stream_and_frame_idx_keeps_growing() -> None:
    opened: list[FakeVideoCapture] = []

    def factory(url: str) -> FakeVideoCapture:
        attempt = len(opened)  # 0: dies after 3 pictures; 1: cannot be opened; 2: works
        frames = [make_test_frame(attempt)] * (3 if attempt == 0 else 500)
        opened.append(FakeVideoCapture(frames, opened=attempt != 1, read_delay_s=0.03))
        return opened[-1]

    grabber = LatestFrameGrabber("fake", capture_factory=factory)
    grabber.start()
    try:
        seen, sources = [-1], []
        deadline = time.monotonic() + 3.0
        while len(seen) < 8 and time.monotonic() < deadline:
            packet = grabber.wait_for_new_frame(seen[-1], timeout_s=0.1)
            if packet is not None:
                seen.append(packet.frame_idx)
                sources.append(int(packet.image[1, 1, 0]))
        assert seen == sorted(set(seen)) and len(seen) == 8
        assert sources[0] == 0 and sources[-1] == 2
        assert grabber.reopen_attempts == 2 and opened[0].released and opened[1].released
        assert grabber.is_connected and grabber.last_error is None and grabber.is_live(0.3)
    finally:
        grabber.stop()
    assert opened[2].released


def test_reader_gives_up_reopening_after_the_limit() -> None:
    cap = FakeVideoCapture([make_test_frame(1)], read_delay_s=0.01)
    grabber = LatestFrameGrabber("fake", capture_factory=lambda _: cap, give_up_s=0.3)
    grabber.start()
    thread = grabber._thread
    assert thread is not None
    thread.join(timeout=2.0)
    assert not thread.is_alive() and 1 <= grabber.reopen_attempts <= 4
    grabber.stop()


def test_stop_does_not_wait_for_a_blocked_reopen() -> None:
    release = threading.Event()
    caps = [FakeVideoCapture([make_test_frame(1)], read_delay_s=0.01)]

    def factory(url: str) -> FakeVideoCapture:
        if caps:
            return caps.pop()
        release.wait(5.0)
        raise OSError("no route")

    grabber = LatestFrameGrabber("fake", capture_factory=factory)
    grabber.start()
    deadline = time.monotonic() + 2.0
    while grabber.reopen_attempts == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    started = time.monotonic()
    grabber.stop()
    assert time.monotonic() - started < 0.8
    release.set()


def test_backlog_after_a_silence_is_dropped_until_pictures_are_live() -> None:
    """1 s of Wi-Fi silence, then 20 old pictures at once, then live ones again."""
    clock = FakeClock()
    done = threading.Event()
    grabbed: list[int] = []

    class Camera(FakeVideoCapture):
        def grab(self) -> bool:
            idx = len(grabbed)
            if idx == 32:
                done.wait(5.0)
                return False
            clock.advance(1.0 if idx == 5 else 0.005 if 6 <= idx < 26 else 0.035)
            grabbed.append(idx)
            return True

        def retrieve(self) -> tuple[bool, object]:
            shown.append((grabbed[-1], grabber.is_live(0.3)))
            clock.advance(0.004)
            return True, make_test_frame(1)

    shown: list[tuple[int, bool]] = []
    camera = Camera()
    grabber = LatestFrameGrabber("fake", capture_factory=lambda _: camera, clock=clock)
    grabber.start()
    try:
        deadline = time.monotonic() + 2.0
        while len(grabbed) < 32 and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.02)
        assert [idx for idx, _ in shown] == [0, 1, 2, 3, 4, 5, 26, 27, 28, 29, 30, 31]
        live = dict(shown)  # as seen while that picture was copied
        assert live[4] and not live[26] and live[28]  # two live pictures in a row are needed
        packet = grabber.wait_for_new_frame(-1, timeout_s=0.1)
        assert packet is not None and packet.frame_idx == 11
        assert packet.grab_ms == pytest.approx(35.0) and packet.convert_ms == pytest.approx(4.0)
        assert packet.queue_ms == pytest.approx(0.0, abs=1e-6)
    finally:
        done.set()
        grabber.stop()


class ScriptedCamera(FakeVideoCapture):
    """Each grab waits `wait` seconds; `lag` is how old its picture is, as seen in the stream's time stamps."""

    def __init__(self, clock: FakeClock, script: list[tuple[float, float]]) -> None:
        super().__init__([make_test_frame(1)])
        self.clock, self.script, self.grabbed, self.stamp_ms = clock, script, 0, 0.0
        self.shown: list[int] = []

    def grab(self) -> bool:
        if self.grabbed == len(self.script):
            time.sleep(0.05)
            return False
        wait, lag = self.script[self.grabbed]
        self.clock.advance(wait)
        self.stamp_ms = (self.clock() - lag) * 1000.0 if lag >= 0.0 else 0.0
        self.grabbed += 1
        return True

    def retrieve(self) -> tuple[bool, object]:
        self.shown.append(self.grabbed - 1)
        return True, make_test_frame(1)

    def get(self, prop_id: int) -> float:
        return self.stamp_ms if prop_id == cv2.CAP_PROP_POS_MSEC else super().get(prop_id)


def _shown(script: list[tuple[float, float]]) -> tuple[list[int], int, float]:
    """Which pictures reach the control loop, how many were grabbed, and the age of the newest one (ms)."""
    clock = FakeClock(100.0)
    camera = ScriptedCamera(clock, script)
    grabber = LatestFrameGrabber("fake", capture_factory=lambda _: camera, clock=clock, give_up_s=0.0)
    grabber.start()
    try:
        deadline = time.monotonic() + 2.0
        while grabber.is_connected and time.monotonic() < deadline:
            time.sleep(0.005)
        return camera.shown, camera.grabbed, grabber.frame_age_ms()
    finally:
        grabber.stop()


LIVE = [(0.04, 0.05)] * 5


def test_slow_backlog_of_the_real_car_is_not_taken_for_live_video() -> None:
    # Milliseconds between the pictures after a gap in runs/live_20261225_081902; no time stamps here.
    waits = [0.007, 0.019, 0.001, 0.015, 0.012, 0.015, 0.014, 0.021, 0.013, 0.006]
    script = [(0.04, -1.0)] * 5 + [(1.0, -1.0)] + [(w, -1.0) for w in waits] + [(0.04, -1.0)] * 3
    assert _shown(script)[0] == [0, 1, 2, 3, 4, 5, 16, 17, 18]


def test_time_stamps_reveal_a_backlog_that_arrives_slowly() -> None:
    backlog = [(0.03, 0.9 - 0.05 * i) for i in range(12)]  # waited for, but 0.9 ... 0.35 s old
    assert _shown(LIVE + [(1.0, 1.0)] + backlog + LIVE)[0] == [0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22]


def test_wrong_time_stamps_cannot_block_the_resume_for_longer_than_the_silence() -> None:
    script = LIVE + [(1.0, 1.0)] + [(0.04, 5.0)] * 40  # the camera restarted its clock
    shown = _shown(script)[0]
    assert shown[:6] == [0, 1, 2, 3, 4, 5] and shown[6] == pytest.approx(31, abs=2)


def test_leftover_of_an_interrupted_read_does_not_end_the_silence_and_the_stream_is_reopened() -> None:
    shown, grabbed, age_ms = _shown(LIVE + [(1.25, 1.25)] + LIVE)
    assert shown == [0, 1, 2, 3, 4] and age_ms == pytest.approx(1250.0)
    assert grabbed == 6  # this capture is given up at once, not after another timeout


def test_capture_is_opened_with_one_decoder_thread_and_short_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[int]] = []

    def capture(url: str, api: int, params: list[int]) -> FakeVideoCapture:
        assert api == cv2.CAP_FFMPEG
        calls.append(params)
        return FakeVideoCapture([make_test_frame(1)] * (1 if len(calls) == 1 else 500), read_delay_s=0.035)

    monkeypatch.setattr(rtsp_reader.cv2, "VideoCapture", capture)
    grabber = LatestFrameGrabber("rtsp://fake", connect_timeout_s=4.0)
    grabber.start()
    try:
        assert grabber.wait_for_new_frame(0, timeout_s=2.0) is not None  # from the reopened stream
    finally:
        grabber.stop()
    first, again = (dict(zip(c[::2], c[1::2])) for c in calls)
    assert first[cv2.CAP_PROP_N_THREADS] == again[cv2.CAP_PROP_N_THREADS] == 1
    assert first[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC] == 4000 and first[cv2.CAP_PROP_READ_TIMEOUT_MSEC] == 1200
    assert again[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC] == 1500
