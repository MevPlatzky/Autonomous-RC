"""Offline unit tests for asynchronous dual-mode RaceRecorder."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import cv2
import pytest

from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import ControlCommand, FramePacket
from autonomous_rc.recording import CSV_HEADER, RaceRecorder
from conftest import make_test_frame


def _count_mp4_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    return count


def test_offline_lossless_three_artifact_parity(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    rec_cfg = replace(default_config.recorder, output_dir=str(tmp_path), mode="offline_lossless", queue_size=4)
    n_frames = 15

    with RaceRecorder(rec_cfg, width=160, height=120, fps=25.0, run_name="test_run") as rec:
        for i in range(n_frames):
            raw = make_test_frame(i * 10, width=160, height=120)
            ov = raw.copy()
            cv2.putText(ov, str(i), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            assert rec.record(
                FramePacket(timestamp=i / 25.0, frame_idx=i, image=raw),
                ov,
                ControlCommand(wheel=45.0 + i * 0.5, speed=60.0),
            )

    bundle = rec.close()
    assert bundle.frames_written == n_frames
    assert bundle.dropped_frames == 0
    assert bundle.original_video_path.name == "original.mp4"
    assert bundle.overlay_video_path.name == "overlay.mp4"
    assert bundle.telemetry_csv_path.name == "telemetry.csv"

    assert _count_mp4_frames(bundle.original_video_path) == n_frames
    assert _count_mp4_frames(bundle.overlay_video_path) == n_frames

    with bundle.telemetry_csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == CSV_HEADER
    assert len(rows) == n_frames + 1
    assert [int(r[1]) for r in rows[1:]] == list(range(n_frames))
    for r in rows[1:]:
        wheel = float(r[2])
        speed = float(r[3])
        assert 0.0 <= wheel <= 100.0
        assert 0.0 <= speed <= 100.0


def test_live_drop_oldest_stays_synchronized(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    rec_cfg = replace(default_config.recorder, output_dir=str(tmp_path), mode="live_drop_oldest", queue_size=2)
    rec = RaceRecorder(rec_cfg, width=320, height=240, fps=25.0, run_name="live_test")
    rec.start()
    for i in range(20):
        img = make_test_frame(i * 5, width=320, height=240)
        rec.record(FramePacket(timestamp=i * 0.04, frame_idx=i, image=img), img, ControlCommand(50.0, 50.0))
    bundle = rec.close()

    # Even if drops occurred, all 3 artifacts stay 1:1 synchronized
    assert _count_mp4_frames(bundle.original_video_path) == bundle.frames_written
    assert _count_mp4_frames(bundle.overlay_video_path) == bundle.frames_written
    with bundle.telemetry_csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == CSV_HEADER
    assert len(rows) - 1 == bundle.frames_written


def test_recorder_finalizes_cleanly_on_exception(
    default_config: AppConfig,
    tmp_path: Path,
) -> None:
    rec_cfg = replace(default_config.recorder, output_dir=str(tmp_path), mode="offline_lossless")
    rec = RaceRecorder(rec_cfg, width=160, height=120, fps=25.0, run_name="err_run")
    with pytest.raises(RuntimeError, match="boom"):
        with rec:
            for i in range(4):
                img = make_test_frame(i * 15, width=160, height=120)
                rec.record(FramePacket(i * 0.04, i, img), img, ControlCommand(52.0, 40.0))
            raise RuntimeError("boom")

    bundle = rec.close()
    assert bundle.frames_written == 4
    assert _count_mp4_frames(bundle.original_video_path) == 4
    assert _count_mp4_frames(bundle.overlay_video_path) == 4
