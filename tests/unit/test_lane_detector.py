"""Offline unit tests for Track-Color-Agnostic LaneDetector."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception import (
    LaneDetector,
    TrackingStatus,
    profile_from_color_sample,
    sample_track_colors,
)
from conftest import (
    make_dark_mat_frame,
    make_pink_board_frame,
    make_white_board_frame,
)


def test_dark_mat_center_and_polarity(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="dark_mat_white_dash")
    centered = detector.detect(FramePacket(0.0, 0, make_dark_mat_frame(center_offset_px=0)))
    assert centered.status == TrackingStatus.TRACKING
    assert centered.valid is True
    assert abs(centered.lateral_error) < 0.08
    assert centered.lookahead_point is not None
    assert len(centered.centerline_points) >= 4

    detector.reset()
    right = detector.detect(FramePacket(0.0, 0, make_dark_mat_frame(center_offset_px=80)))
    assert right.status == TrackingStatus.TRACKING
    assert right.lateral_error > 0.15  # Native unflipped polarity: right -> +error

    detector.reset()
    left = detector.detect(FramePacket(0.0, 0, make_dark_mat_frame(center_offset_px=-80)))
    assert left.status == TrackingStatus.TRACKING
    assert left.lateral_error < -0.15


def test_dark_mat_checkered_row_rejected(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="dark_mat_white_dash")
    frame = make_dark_mat_frame(center_offset_px=30, include_checkered=True)
    est = detector.detect(FramePacket(0.0, 0, frame))
    assert est.status == TrackingStatus.TRACKING
    assert est.lateral_error > 0.0


def test_white_board_rejects_solid_borders_and_dark_floor(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="white_board_black_dash")
    frame = make_white_board_frame(center_offset_px=45, include_dashes=True, include_dark_floor=True)
    est = detector.detect(FramePacket(0.0, 0, frame))
    assert est.status == TrackingStatus.TRACKING
    # Centerline should sit right of center (around +45/320 = +0.14), not on left/right solid rails
    assert 0.05 < est.lateral_error < 0.30
    assert est.used_border_fallback is False


def test_white_board_border_midpoint_fallback_on_gap(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="white_board_black_dash")
    frame = make_white_board_frame(center_offset_px=20, include_dashes=False, include_dark_floor=True)
    est = detector.detect(FramePacket(0.0, 0, frame))
    assert est.status == TrackingStatus.TRACKING
    assert est.used_border_fallback is True
    assert abs(est.lateral_error - (20.0 / 320.0)) < 0.12


def test_pink_board_tracking_and_color_sampling(default_config: AppConfig) -> None:
    frame = make_pink_board_frame(center_offset_px=-40, include_dashes=True)
    sample = sample_track_colors(
        frame,
        road_patch=(200, 260, 40, 40),
        marking_patch=(278, 212, 6, 8),
    )
    assert sample.suggested_polarity == "dark_on_light"

    detector = LaneDetector(default_config.perception, profile_name="pink_board_black_dash")
    est = detector.detect(FramePacket(0.0, 0, frame))
    assert est.status == TrackingStatus.TRACKING
    assert est.lateral_error < -0.04

    custom_prof = profile_from_color_sample(sample, default_config.perception.profiles["dark_on_light"])
    detector.set_custom_profile(custom_prof, name="sampled_pink")
    est2 = detector.detect(FramePacket(0.04, 1, frame))
    assert est2.profile_name == "sampled_pink"
    assert est2.status == TrackingStatus.TRACKING


def test_gap_coasting_then_lost_fallback(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="dark_mat_white_dash")
    first = detector.detect(FramePacket(0.0, 0, make_dark_mat_frame(center_offset_px=60)))
    assert first.status == TrackingStatus.TRACKING

    blank_road = make_dark_mat_frame(center_offset_px=0, include_dashes=False)
    coast_frames = default_config.perception.max_coast_frames
    for idx in range(1, coast_frames + 1):
        est = detector.detect(FramePacket(idx * 0.04, idx, blank_road))
        assert est.status == TrackingStatus.COASTING
        assert est.valid is True
        assert est.lookahead_point is not None

    lost = detector.detect(FramePacket((coast_frames + 1) * 0.04, coast_frames + 1, blank_road))
    assert lost.status == TrackingStatus.LOST
    assert lost.valid is False
    assert lost.lookahead_point is None
    assert lost.centerline_points == ()


def test_input_frame_immutability_and_cpu_throughput(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="dark_mat_white_dash")
    frame = make_dark_mat_frame(width=1280, height=720, center_offset_px=25)
    snapshot = frame.copy()

    t0 = time.perf_counter()
    for i in range(40):
        detector.detect(FramePacket(i * 0.04, i, frame))
    elapsed = time.perf_counter() - t0
    fps = 40.0 / max(elapsed, 1e-6)

    assert np.array_equal(frame, snapshot)
    assert fps >= 25.0


def test_unknown_profile_raises(default_config: AppConfig) -> None:
    with pytest.raises(ValueError):
        LaneDetector(default_config.perception, profile_name="does_not_exist")


def test_light_on_dark_uses_inverted_grayscale_blackhat_equivalence(
    default_config: AppConfig,
) -> None:
    dark_frame = make_dark_mat_frame(center_offset_px=55, include_dashes=True)
    inverted_frame = 255 - dark_frame

    det_light = LaneDetector(default_config.perception, profile_name="light_on_dark")
    base_prof = default_config.perception.profiles["light_on_dark"]
    from dataclasses import replace

    det_dark = LaneDetector(default_config.perception, profile_name="light_on_dark")
    det_dark.set_custom_profile(replace(base_prof, polarity="dark_on_light"), name="dark_equiv")

    est_light = det_light.detect(FramePacket(0.0, 0, dark_frame))
    est_dark = det_dark.detect(FramePacket(0.0, 0, inverted_frame))
    assert est_light.status == TrackingStatus.TRACKING
    assert est_dark.status == TrackingStatus.TRACKING
    assert abs(est_light.lateral_error - est_dark.lateral_error) < 0.02


def test_single_frame_jump_rejected_to_coasting_then_confirmed(
    default_config: AppConfig,
) -> None:
    from dataclasses import replace

    cfg = replace(
        default_config.perception,
        gating_width_ratio=0.70,  # allow candidate detection far away so jump guard is exercised
        max_err_jump=0.30,
        reacquire_confirm_frames=3,
    )
    detector = LaneDetector(cfg, profile_name="white_board_black_dash")
    centered = make_white_board_frame(center_offset_px=0, include_dashes=True)
    shifted = make_white_board_frame(center_offset_px=150, include_dashes=True)

    lock = detector.detect(FramePacket(0.0, 0, centered))
    assert lock.status == TrackingStatus.TRACKING
    assert abs(lock.lateral_error) < 0.08

    # A single sudden jump frame MUST be rejected to COASTING (no single-frame snap!)
    glitch = detector.detect(FramePacket(0.04, 1, shifted))
    assert glitch.status == TrackingStatus.COASTING
    assert abs(glitch.lateral_error) < 0.15

    # Two consecutive agreeing frames still unconfirmed
    still_wait = detector.detect(FramePacket(0.08, 2, shifted))
    assert still_wait.status == TrackingStatus.COASTING

    # Third consecutive agreeing frame confirms and blends smoothly via EMA
    confirmed = detector.detect(FramePacket(0.12, 3, shifted))
    assert confirmed.status == TrackingStatus.TRACKING
    assert confirmed.lateral_error > still_wait.lateral_error
    assert abs(confirmed.lateral_error - still_wait.lateral_error) < 0.35
