"""Unit tests for VideoFileBackend and backend-agnostic CarBackend swappability."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from autonomous_rc.backends.physical import PhysicalCarBackend
from autonomous_rc.backends.video_file import VideoFileBackend
from autonomous_rc.config import AppConfig
from autonomous_rc.core.interfaces import CarBackend
from autonomous_rc.core.types import BatteryLevel, ControlCommand
from autonomous_rc.hardware.battery import BatteryMonitor
from autonomous_rc.hardware.protocol import UdpCommandClient
from autonomous_rc.hardware.rtsp_reader import LatestFrameGrabber
from conftest import FakeClock, FakeVideoCapture, MockUdpTransport, make_synthetic_mp4, make_test_frame


def _run_shared_consumer(backend: CarBackend) -> tuple[int, BatteryLevel]:
    """Backend-agnostic consumer loop verifying identical CarBackend usage."""
    with backend:
        pkt = backend.read_frame()
        assert pkt is not None
        assert pkt.image.ndim == 3
        backend.send_command(ControlCommand(wheel=60.0, speed=40.0))
        backend.emergency_stop()
        return pkt.frame_idx, backend.get_battery_status()


def test_video_file_backend_reads_sequentially_and_handles_eof(tmp_path: Path) -> None:
    mp4 = make_synthetic_mp4(tmp_path / "sample.mp4", num_frames=8, width=160, height=120, fps=20.0)
    backend = VideoFileBackend(mp4, fallback_fps=25.0)

    with backend:
        meta = backend.get_metadata()
        assert (meta.width, meta.height) == (160, 120)
        assert meta.fps == pytest.approx(20.0)
        assert meta.frame_count == 8

        indices: list[int] = []
        while (pkt := backend.read_frame()) is not None:
            assert pkt.timestamp == pytest.approx(pkt.frame_idx / meta.fps)
            indices.append(pkt.frame_idx)

        assert indices == list(range(8))
        assert backend.read_frame() is None  # clean EOF

        backend.send_command(ControlCommand(wheel=120.0, speed=-10.0))
        assert backend.last_command == ControlCommand(wheel=100.0, speed=0.0)
        assert backend.get_battery_status() == BatteryLevel.FULL


def test_video_file_backend_missing_file_raises(tmp_path: Path) -> None:
    backend = VideoFileBackend(tmp_path / "missing.mp4")
    with pytest.raises(FileNotFoundError):
        backend.open()


def test_video_file_backend_fallback_fps_on_zero_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mp4 = tmp_path / "zero_fps.mp4"
    mp4.write_bytes(b"placeholder")
    fake_cap = FakeVideoCapture(frames=[make_test_frame(1)], width=160, height=120, fps=0.0)
    monkeypatch.setattr("autonomous_rc.backends.video_file.cv2.VideoCapture", lambda _: fake_cap)

    backend = VideoFileBackend(mp4, fallback_fps=30.0)
    with backend:
        assert backend.get_metadata().fps == 30.0
        pkt = backend.read_frame()
        assert pkt is not None
        assert pkt.timestamp == 0.0


def test_swappable_consumer_across_video_and_mocked_physical_backend(
    tmp_path: Path,
    default_config: AppConfig,
) -> None:
    mp4 = make_synthetic_mp4(tmp_path / "swap.mp4", num_frames=3)
    vid_idx, vid_batt = _run_shared_consumer(VideoFileBackend(mp4))
    assert vid_idx == 0
    assert vid_batt == BatteryLevel.FULL

    cfg = replace(
        default_config,
        safety=replace(
            default_config.safety,
            heartbeat_interval_s=0.02,
            stop_burst_count=2,
            stop_burst_interval_s=0.0,
        ),
    )
    clock = FakeClock()
    cap = FakeVideoCapture(frames=[make_test_frame(1)], loop=True, read_delay_s=0.005)
    phys = PhysicalCarBackend(
        cfg,
        udp_client=UdpCommandClient(cfg, transport=MockUdpTransport(), sleep_fn=lambda _: None),
        grabber=LatestFrameGrabber(cfg.car.rtsp_url, capture_factory=lambda _: cap, clock=clock),
        battery_monitor=BatteryMonitor(cfg.battery, clock=clock),
        clock=clock,
        sleep_fn=lambda _: None,
    )
    phys_idx, phys_batt = _run_shared_consumer(phys)
    assert phys_idx >= 0
    assert phys_batt == BatteryLevel.FULL
