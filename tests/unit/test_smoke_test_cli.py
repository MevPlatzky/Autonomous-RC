"""Offline unit tests for scripts/hardware_smoke_test.py CLI and ClipRecorder."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2

from autonomous_rc.hardware.rtsp_reader import StreamProbeResult
from conftest import FakeClock, make_test_frame


def _load_smoke_test_module(repo_root: Path):
    script_path = repo_root / "scripts" / "hardware_smoke_test.py"
    spec = importlib.util.spec_from_file_location("hardware_smoke_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_args_and_probe_table(repo_root: Path) -> None:
    mod = _load_smoke_test_module(repo_root)
    args = mod.parse_args(["--config", "custom.yaml", "--clip-duration", "3.5", "--no-display", "--probe-streams"])
    assert args.config == "custom.yaml"
    assert args.clip_duration == 3.5
    assert args.no_display is True
    assert args.probe_streams is True

    table = mod.format_probe_table(
        [
            StreamProbeResult("rtsp://172.16.11.1/live/ch00_1", True, 1280, 720, 24.8, None),
            StreamProbeResult("rtsp://172.16.11.1/live/ch01_1", False, 0, 0, 0.0, "could not open stream"),
        ]
    )
    assert "OPEN" in table
    assert "1280 x 720" in table
    assert "24.8" in table
    assert "FAIL" in table
    assert "could not open stream" in table


def test_clip_recorder_writes_raw_mp4_and_profile_report(repo_root: Path, tmp_path: Path) -> None:
    mod = _load_smoke_test_module(repo_root)
    clock = FakeClock(start=100.0)
    recorder = mod.ClipRecorder(tmp_path, duration_s=0.12, fps_hint=25.0, clock=clock)

    clip_path = recorder.start(make_test_frame(0, width=160, height=120))
    assert clip_path.is_file()
    assert recorder.active is True

    report = None
    for idx in range(1, 5):
        clock.advance(0.04)
        report = recorder.write(make_test_frame(idx * 20, width=160, height=120))
        if report is not None:
            break

    assert report is not None
    assert recorder.active is False
    assert report.width == 160
    assert report.height == 120
    assert report.frame_count == 4
    assert report.duration_s > 0.0
    assert report.effective_fps == report.frame_count / report.duration_s

    cap = cv2.VideoCapture(report.clip_path)
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok and frame.shape[:2] == (120, 160)
    finally:
        cap.release()
