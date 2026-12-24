"""Offline unit tests for OverlayRenderer."""

from __future__ import annotations

import numpy as np

from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.perception import LaneEstimate, OverlayRenderer, TrackingStatus


def test_overlay_draws_yellow_centerline_and_preserves_input(default_config: AppConfig) -> None:
    renderer = OverlayRenderer(default_config.overlay)
    raw = np.full((360, 640, 3), 40, dtype=np.uint8)
    snapshot = raw.copy()

    lane = LaneEstimate(
        status=TrackingStatus.TRACKING,
        valid=True,
        lateral_error=0.15,
        curvature=0.05,
        confidence=0.88,
        lookahead_point=(360, 260),
        centerline_points=((320, 350), (340, 300), (360, 260), (380, 210)),
        roi_box=(0, 200, 640, 352),
        matched_scanlines=7,
        total_scanlines=8,
        profile_name="dark_mat_white_dash",
    )
    out = renderer.render(raw, lane, ControlCommand(wheel=58.0, speed=62.0), fps=28.4, profile_name=lane.profile_name)

    assert out.shape == raw.shape
    assert np.array_equal(raw, snapshot)
    # Check prominent yellow centerline pixels (BGR: B<30, G>230, R>230)
    yellow = (out[:, :, 0] < 30) & (out[:, :, 1] > 230) & (out[:, :, 2] > 230)
    assert int(np.count_nonzero(yellow)) > 150


def test_overlay_handles_lost_lane_without_error(default_config: AppConfig) -> None:
    renderer = OverlayRenderer(default_config.overlay)
    raw = np.full((720, 1280, 3), 80, dtype=np.uint8)
    lane = LaneEstimate(
        status=TrackingStatus.LOST,
        valid=False,
        lateral_error=0.0,
        curvature=0.0,
        confidence=0.0,
        lookahead_point=None,
        centerline_points=(),
        roi_box=(0, 403, 1280, 706),
        matched_scanlines=0,
        total_scanlines=8,
        profile_name="white_board_black_dash",
    )
    out = renderer.render(raw, lane, ControlCommand(wheel=50.0, speed=15.0), fps=30.0, profile_name=lane.profile_name)
    assert out.shape == raw.shape
    assert not np.array_equal(out[:60, :], raw[:60, :])


def test_overlay_draws_lane_borders_in_configured_color(default_config: AppConfig) -> None:
    renderer = OverlayRenderer(default_config.overlay)
    raw = np.full((360, 640, 3), 40, dtype=np.uint8)
    lane = LaneEstimate(
        status=TrackingStatus.TRACKING,
        valid=True,
        lateral_error=0.0,
        curvature=0.0,
        confidence=1.0,
        lookahead_point=(320, 280),
        centerline_points=((320, 350), (320, 210)),
        roi_box=(0, 200, 640, 352),
        matched_scanlines=8,
        total_scanlines=8,
        profile_name="white_board_black_dash",
        left_border_points=((100, 350), (200, 220)),
        right_border_points=((540, 350), (440, 220)),
    )
    out = renderer.render(raw, lane, ControlCommand(), fps=25.0, profile_name=lane.profile_name)
    cyan = (out[:, :, 0] > 230) & (out[:, :, 1] > 230) & (out[:, :, 2] < 60)
    assert np.count_nonzero(cyan[:, :320]) > 50
    assert np.count_nonzero(cyan[:, 320:]) > 50
