"""Integration tests running AutonomousPipeline on local reference tracks & sample.mp4."""

from __future__ import annotations

import csv
from dataclasses import replace
import math
from pathlib import Path

import cv2
import pytest

from autonomous_rc.backends.video_file import VideoFileBackend
from autonomous_rc.config import AppConfig
from autonomous_rc.control import PidSpeedController
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception import LaneDetector, OverlayRenderer
from autonomous_rc.pipeline import AutonomousPipeline
from autonomous_rc.recording import CSV_HEADER, RaceRecorder

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TRACK_A_VIDEO = REPO_ROOT / "reference" / "videos" / "2026110811243200.mp4"
TRACK_B_VIDEO = REPO_ROOT / "reference" / "videos" / "4.mp4"
TRACK_C_IMAGE = REPO_ROOT / "reference" / "images" / "1.jpeg"
SAMPLE_VIDEO = REPO_ROOT / "runs" / "smoke_test_20261224_172830" / "sample.mp4"


def _assert_bundle_synced(bundle_dir: Path, expected_frames: int) -> None:
    orig = bundle_dir / "original.mp4"
    ov = bundle_dir / "overlay.mp4"
    csv_path = bundle_dir / "telemetry.csv"
    assert orig.is_file() and ov.is_file() and csv_path.is_file()

    for p in (orig, ov):
        cap = cv2.VideoCapture(str(p))
        assert cap.isOpened()
        count = 0
        while cap.read()[0]:
            count += 1
        cap.release()
        assert count == expected_frames

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == CSV_HEADER
    assert len(rows) - 1 == expected_frames
    for r in rows[1:]:
        vals = (float(r[0]), int(r[1]), float(r[2]), float(r[3]))
        assert all(math.isfinite(v) for v in vals)
        assert 0.0 <= vals[2] <= 100.0
        assert 0.0 <= vals[3] <= 100.0


@pytest.mark.skipif(not TRACK_A_VIDEO.is_file(), reason="Track A reference video absent")
def test_track_a_pipeline_runs_realtime_and_syncs(default_config: AppConfig, tmp_path: Path) -> None:
    rec_cfg = replace(default_config.recorder, output_dir=str(tmp_path), mode="offline_lossless")
    pipeline = AutonomousPipeline(
        LaneDetector(default_config.perception, profile_name="dark_mat_white_dash"),
        PidSpeedController(default_config.control),
        OverlayRenderer(default_config.overlay),
    )
    with VideoFileBackend(TRACK_A_VIDEO) as backend:
        meta = backend.get_metadata()
        recorder = RaceRecorder(rec_cfg, meta.width, meta.height, meta.fps, run_name="track_a")
        summary = pipeline.run(backend, recorder=recorder, source_path=str(TRACK_A_VIDEO))

    assert summary.total_frames > 100
    assert (1000.0 / max(summary.avg_latency_ms, 1e-6)) >= 25.0  # Real-time compute throughput
    assert summary.avg_fps >= 18.0  # Full dual-1080p lossless MP4 decode+encode floor
    assert summary.detection_rate_pct >= 50.0
    assert summary.bundle is not None
    _assert_bundle_synced(summary.bundle.run_dir, summary.total_frames)


@pytest.mark.skipif(not TRACK_B_VIDEO.is_file(), reason="Track B reference video absent")
def test_track_b_pipeline_runs_realtime_and_syncs(default_config: AppConfig, tmp_path: Path) -> None:
    rec_cfg = replace(default_config.recorder, output_dir=str(tmp_path), mode="offline_lossless")
    pipeline = AutonomousPipeline(
        LaneDetector(default_config.perception, profile_name="white_board_black_dash"),
        PidSpeedController(default_config.control),
        OverlayRenderer(default_config.overlay),
    )
    with VideoFileBackend(TRACK_B_VIDEO) as backend:
        meta = backend.get_metadata()
        recorder = RaceRecorder(rec_cfg, meta.width, meta.height, meta.fps, run_name="track_b")
        summary = pipeline.run(backend, recorder=recorder, source_path=str(TRACK_B_VIDEO))

    assert summary.total_frames > 100
    assert (1000.0 / max(summary.avg_latency_ms, 1e-6)) >= 25.0  # Real-time compute throughput
    assert summary.avg_fps >= 18.0  # Full dual-1080p lossless MP4 decode+encode floor
    assert summary.detection_rate_pct >= 50.0
    assert summary.bundle is not None
    _assert_bundle_synced(summary.bundle.run_dir, summary.total_frames)


@pytest.mark.skipif(not TRACK_C_IMAGE.is_file(), reason="Track C reference image absent")
def test_track_c_image_runs_cleanly(default_config: AppConfig, tmp_path: Path) -> None:
    img = cv2.imread(str(TRACK_C_IMAGE))
    assert img is not None
    pipeline = AutonomousPipeline(
        LaneDetector(default_config.perception, profile_name="pink_board_black_dash"),
        PidSpeedController(default_config.control),
        OverlayRenderer(default_config.overlay),
    )
    res = pipeline.step(FramePacket(0.0, 0, img), fps=0.0)
    out_path = tmp_path / "track_c_overlay.png"
    assert cv2.imwrite(str(out_path), res.overlay_image)
    assert math.isfinite(res.command.wheel) and 0.0 <= res.command.wheel <= 100.0
    assert math.isfinite(res.command.speed) and 0.0 <= res.command.speed <= 100.0


@pytest.mark.skipif(not SAMPLE_VIDEO.is_file(), reason="Smoke test sample.mp4 absent")
def test_non_track_sample_video_graceful(default_config: AppConfig, tmp_path: Path) -> None:
    rec_cfg = replace(default_config.recorder, output_dir=str(tmp_path), mode="offline_lossless")
    pipeline = AutonomousPipeline(
        LaneDetector(default_config.perception, profile_name="dark_mat_white_dash"),
        PidSpeedController(default_config.control),
        OverlayRenderer(default_config.overlay),
    )
    with VideoFileBackend(SAMPLE_VIDEO) as backend:
        meta = backend.get_metadata()
        recorder = RaceRecorder(rec_cfg, meta.width, meta.height, meta.fps, run_name="sample")
        summary = pipeline.run(backend, recorder=recorder, source_path=str(SAMPLE_VIDEO))

    assert summary.total_frames > 0
    assert summary.bundle is not None
    _assert_bundle_synced(summary.bundle.run_dir, summary.total_frames)


@pytest.mark.parametrize(("video", "expected"), [(TRACK_A_VIDEO, "auto:dark"), (TRACK_B_VIDEO, "auto:light")])
def test_auto_surface_never_flips_on_real_video(default_config: AppConfig, video: Path, expected: str) -> None:
    if not video.is_file():
        pytest.skip(f"Reference video absent: {video.name}")
    detector = LaneDetector(default_config.perception, profile_name="auto")
    with VideoFileBackend(video) as backend:
        packets = (backend.read_frame() for _ in range(150))
        names = {detector.detect(packet).profile_name for packet in packets if packet is not None}
    assert names == {expected}
