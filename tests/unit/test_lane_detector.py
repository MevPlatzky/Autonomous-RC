"""Offline unit tests for Track-Color-Agnostic LaneDetector."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception.lane_detector import _flatten_glare
from autonomous_rc.perception import (
    AUTO_PROFILE,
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

REPO_ROOT = Path(__file__).resolve().parents[2]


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


_PINK = (150, 121, 195)
_INK_ON_PINK = (36, 22, 55)  # measured on the real pink board: dark, yet highly saturated
_SIGN_BLUE = (117, 21, 30)


def _turn_frame(*, sign_bgr: tuple[int, int, int] | None = None, with_dashes: bool = True) -> np.ndarray:
    """Pink board, right turn: the left border rises and then crosses the whole view."""
    frame = np.full((360, 640, 3), _PINK, dtype=np.uint8)
    frame[:200] = (110, 120, 130)
    rail = np.array([[90, 356], [220, 285], [300, 262], [400, 256], [639, 262]], dtype=np.int32)
    cv2.polylines(frame, [rail.reshape(-1, 1, 2)], False, _INK_ON_PINK, 5, cv2.LINE_AA)
    if with_dashes:
        cv2.line(frame, (300, 350), (312, 335), _INK_ON_PINK, 9, cv2.LINE_AA)
        cv2.line(frame, (326, 318), (340, 306), _INK_ON_PINK, 7, cv2.LINE_AA)
    if sign_bgr is not None:
        for x in (352, 366, 380):
            cv2.rectangle(frame, (x, 212), (x + 7, 240), sign_bgr, -1)
    return frame


@pytest.mark.parametrize("sign_bgr", [_SIGN_BLUE, (20, 20, 20)])
def test_nothing_beyond_a_crossing_border_is_selected(
    default_config: AppConfig, sign_bgr: tuple[int, int, int]
) -> None:
    """Regression for the reported bug: the centerline jumped over the border onto a sign."""
    detector = LaneDetector(default_config.perception, profile_name="pink_board_black_dash")
    frame = _turn_frame(sign_bgr=sign_bgr)
    for i in range(6):
        est = detector.detect(FramePacket(i * 0.04, i, frame))
    assert est.status == TrackingStatus.TRACKING
    assert min(y for _, y in est.centerline_points) > 256
    assert len(est.left_border_points) + len(est.right_border_points) > 20


def test_off_hue_sign_rejected_but_saturated_ink_kept(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="pink_board_black_dash")
    masks = {}
    for name, color in (("ink", _INK_ON_PINK), ("sign", _SIGN_BLUE), ("black", (20, 20, 20))):
        frame = np.full((85, 360, 3), _PINK, dtype=np.uint8)
        cv2.rectangle(frame, (176, 40), (183, 60), color, -1)
        detector.reset()
        detector._road_bgr = np.array(_PINK, dtype=np.float64)
        trap, rows = detector._get_trapezoid_mask(85, 360)
        masks[name] = np.count_nonzero(detector._segment_markings(frame, trap, rows)[0])
    assert masks["ink"] > 50 and masks["black"] > 50
    assert masks["sign"] == 0


def test_white_dashes_on_dark_mat_are_not_off_hue(default_config: AppConfig) -> None:
    """Rescaling a dark tinted road up to white must not make neutral white paint look colored."""
    detector = LaneDetector(default_config.perception, profile_name="dark_mat_white_dash")
    frame = np.full((85, 360, 3), (48, 36, 30), dtype=np.uint8)
    cv2.rectangle(frame, (176, 40), (183, 60), (235, 238, 240), -1)
    detector._road_bgr = np.array((48, 36, 30), dtype=np.float64)
    trap, rows = detector._get_trapezoid_mask(85, 360)
    assert np.count_nonzero(detector._segment_markings(frame, trap, rows)[0]) > 50


def test_single_border_steers_into_the_turn_when_dashes_vanish(default_config: AppConfig) -> None:
    for flip in (False, True):
        detector = LaneDetector(default_config.perception, profile_name="pink_board_black_dash")
        first, blind = _turn_frame(), _turn_frame(with_dashes=False)
        if flip:
            first, blind = first[:, ::-1].copy(), blind[:, ::-1].copy()
        detector.detect(FramePacket(0.0, 0, first))
        for i in range(1, 12):
            est = detector.detect(FramePacket(i * 0.04, i, blind))
        assert est.status == TrackingStatus.TRACKING
        assert est.used_border_fallback is True
        assert (est.lateral_error < -0.2) if flip else (est.lateral_error > 0.2)


def test_preview_and_edge_push(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="pink_board_black_dash")
    for i in range(12):
        turn = detector.detect(FramePacket(i * 0.04, i, _turn_frame()))
    assert turn.preview_turn > 0.5
    assert 0.0 < turn.edge_bias <= default_config.perception.edge_bias_max  # pushes into the right turn

    detector = LaneDetector(default_config.perception, profile_name="white_board_black_dash")
    straight = detector.detect(FramePacket(0.0, 0, make_white_board_frame()))
    assert straight.preview_turn < 0.3
    assert abs(straight.edge_bias) < 0.03


def test_road_color_reference_freezes_when_leaving_the_board(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="pink_board_black_dash")
    for i in range(5):
        detector.detect(FramePacket(i * 0.04, i, make_pink_board_frame()))
    learned = detector._road_bgr.copy()
    assert np.allclose(learned, (175, 130, 195), atol=12)
    floor = np.full((360, 640, 3), (60, 62, 65), dtype=np.uint8)
    for i in range(5, 11):
        detector.detect(FramePacket(i * 0.04, i, floor))
    assert np.allclose(detector._road_bgr, learned)


def test_detection_is_independent_of_camera_resolution(default_config: AppConfig) -> None:
    """Kernels and area limits run on a fixed working width, so 720p must match 360p."""
    frame = _turn_frame()
    results = []
    for size in ((640, 360), (1280, 720), (1920, 1080)):
        detector = LaneDetector(default_config.perception, profile_name="pink_board_black_dash")
        image = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        results.append(detector.detect(FramePacket(0.0, 0, image)))
    assert all(r.status == TrackingStatus.TRACKING for r in results)
    for r in results[1:]:
        assert abs(r.lateral_error - results[0].lateral_error) < 0.05
        assert abs(r.preview_turn - results[0].preview_turn) < 0.1
        assert bool(r.left_border_points) == bool(results[0].left_border_points)


def test_early_turn_in_is_signed_and_off_by_default(default_config: AppConfig) -> None:
    base = default_config.perception
    early = replace(base, turn_in_bias=0.4, turn_in_start_z=6.0, turn_in_full_z=4.0)
    for flip, side in ((False, 1.0), (True, -1.0)):  # the frame shows a right turn
        frame = _turn_frame()
        frame = frame[:, ::-1].copy() if flip else frame
        bias = {}
        for name, cfg in (("base", base), ("early", early)):
            detector = LaneDetector(cfg, profile_name="pink_board_black_dash")
            for i in range(12):
                est = detector.detect(FramePacket(i * 0.04, i, frame))
            bias[name] = side * est.edge_bias
            assert side * est.preview_heading > 0.3
        assert bias["early"] > bias["base"] + 0.2


def _hairpin_frame() -> np.ndarray:
    """Right turn as filmed at 1:30 of the live run: near dash left of center, the rest bending right."""
    frame = np.full((360, 640, 3), _PINK, dtype=np.uint8)
    frame[:225] = (110, 120, 130)
    rail = np.array([[0, 305], [200, 262], [420, 246], [639, 241]], dtype=np.int32)
    cv2.polylines(frame, [rail.reshape(-1, 1, 2)], False, _INK_ON_PINK, 4, cv2.LINE_AA)
    cv2.line(frame, (245, 356), (278, 326), _INK_ON_PINK, 10, cv2.LINE_AA)
    cv2.line(frame, (304, 310), (386, 286), _INK_ON_PINK, 7, cv2.LINE_AA)
    cv2.line(frame, (424, 277), (500, 270), _INK_ON_PINK, 5, cv2.LINE_AA)
    cv2.line(frame, (540, 266), (636, 263), _INK_ON_PINK, 4, cv2.LINE_AA)
    return frame


def test_dash_chain_sees_the_turn_the_near_dash_hides(default_config: AppConfig) -> None:
    """Regression: following only the near dash steered the live car left into a right turn."""
    cfg = replace(default_config.perception, dash_chain_z=4.0)
    for flip, side in ((False, 1.0), (True, -1.0)):
        frame = _hairpin_frame()
        frame = frame[:, ::-1].copy() if flip else frame
        detector = LaneDetector(cfg, profile_name="pink_board_black_dash")
        for i in range(8):
            est = detector.detect(FramePacket(i * 0.04, i, frame))
        assert side * est.preview_heading > 0.5


def _vanishing_dash_frame(t: float) -> np.ndarray:
    """Geometry measured in live_20261225_110400 at 7.8-8.2 s; t = 0..1 slides the near dash out."""
    k = 640 / 360  # measured in a 360 px wide picture
    frame = np.full((360, 640, 3), _PINK, dtype=np.uint8)
    frame[: int(122 * k)] = (110, 120, 130)

    def line(points: list[tuple[float, float]], width: float) -> None:
        pts = np.rint(np.array(points) * k).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], False, _INK_ON_PINK, max(1, round(width * k)), cv2.LINE_AA)

    line([(16 - 24 * t, 197), (112 - 24 * t, 151), (150, 142), (240, 139), (359, 130)], 2)
    line([(172 + 8 * t, 200 + 5 * t), (195 - 8 * t, 179 + 24 * t)], 5)  # the near dash
    line([(210 + 62 * t, 168 - 6 * t), (256 + 54 * t, 159 - 4 * t)], 4)
    line([(274 + 48 * t, 153 - 3 * t), (308 + 34 * t, 149 - 3 * t)], 3)
    line([(131 - 14 * t, 115), (147 - 14 * t, 115)], 3)  # clutter at the base of the far wall
    line([(153 - 13 * t, 115), (158 - 13 * t, 115)], 3)
    return frame


def test_path_survives_the_near_dash_leaving_the_view() -> None:
    """Regression (live run, 8.33 s): the wheel was thrown from full right to full left.

    The near dash slid out of the picture in a right turn, the row bands missed the dashes beside
    it, and the path was guessed from wall clutter and then from the left border alone.
    """
    cfg = load_config(REPO_ROOT / "config.live_v1.yaml").perception
    for flip, side in ((False, 1.0), (True, -1.0)):
        detector = LaneDetector(cfg, profile_name="pink_board_black_dash")
        errors = []
        for i in range(24):
            frame = _vanishing_dash_frame(min(1.0, max(0.0, (i - 6) / 8)))
            est = detector.detect(FramePacket(i * 0.04, i, frame[:, ::-1].copy() if flip else frame))
            errors.append(side * est.lateral_error)
            if i >= 6:
                assert est.status == TrackingStatus.TRACKING
                assert not est.used_border_fallback
        assert min(errors[6:]) > errors[5] - 0.1
        assert errors[-1] > errors[5]


def _outer_border_frame(t: float) -> np.ndarray:
    """Geometry measured in live_20261225_134643 at 39.4-41.3 s, as (x, z) in camera heights.

    A right turn taken too wide: the outer (left) border slides across the view; t = 0..4.
    """
    border = np.array(
        [
            [(-2.05, 1.62), (-1.01, 1.76), (-0.41, 1.81), (0.23, 1.86), (0.91, 1.94), (1.76, 2.15), (2.97, 2.54)],
            [(-1.76, 1.32), (-0.84, 1.38), (-0.37, 1.43), (0.13, 1.53), (0.74, 1.70), (1.61, 2.05), (3.24, 2.86)],
            [(0.08, 1.27), (0.25, 1.33), (0.42, 1.43), (0.63, 1.56), (0.91, 1.74), (1.25, 1.96), (1.70, 2.25)],
            [(0.23, 1.25), (0.35, 1.33), (0.49, 1.42), (0.67, 1.53), (0.89, 1.70), (1.15, 1.88), (1.96, 2.50)],
            [(0.45, 1.20), (0.60, 1.30), (0.82, 1.46), (0.97, 1.58), (1.16, 1.72), (1.38, 1.88), (1.67, 2.11)],
        ]
    )
    beyond = np.array(  # dashes of another part of the track, on the far side of the border
        [
            [(-0.60, 4.27), (0.10, 4.27)],
            [(-1.90, 3.94), (-1.10, 3.94)],
            [(-3.22, 3.53), (-2.52, 3.68)],
            [(-3.60, 3.41), (-2.92, 3.56)],
            [(-3.64, 3.35), (-3.03, 3.45)],
        ]
    )
    k = min(int(t), 3)
    frame = np.full((360, 640, 3), _PINK, dtype=np.uint8)
    frame[:200] = (110, 120, 130)
    for shape, width in ((border, 7), (beyond, 4)):
        ground = shape[k] + (t - k) * (shape[k + 1] - shape[k])
        focal = 0.383 * 640
        pts = np.column_stack([320 + focal * ground[:, 0] / ground[:, 1], 0.47 * 360 + focal / ground[:, 1]])
        cv2.polylines(frame, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)], False, _INK_ON_PINK, width)
    return frame


def test_outer_border_sliding_across_the_view_does_not_undo_the_turn() -> None:
    """Regression (live run, 40.6 s): the wheel left full lock and the car drove over the outer border.

    Past the picture centre the outer border was taken for the inner one, so it pushed the car
    toward itself, and the lane heading was read from dashes on its far side.
    """
    cfg = load_config(REPO_ROOT / "config.live_v2.yaml").perception
    for flip, side in ((False, 1.0), (True, -1.0)):
        detector = LaneDetector(cfg, profile_name="pink_board_black_dash")
        frames = [_hairpin_frame()] * 10 + [_outer_border_frame(4.0 * i / 45) for i in range(46)]
        for i, frame in enumerate(frames):
            est = detector.detect(FramePacket(i * 0.04, i, frame[:, ::-1].copy() if flip else frame))
            if i > 14:
                assert side * est.lateral_error > 0.5, i
                assert side * est.preview_heading > 0.5, i
        assert side * est.edge_bias > 0.0


def test_wall_guard_ignores_the_inner_corner(default_config: AppConfig) -> None:
    """The inner border of the turn passes the centre too; it must not steer the car over the corner."""
    detector = LaneDetector(default_config.perception, profile_name="pink_board_black_dash")
    v = np.arange(84.0, 30.0, -1.0)
    inner_left = np.column_stack([185.0 - 0.02 * (84.0 - v) ** 2, v])  # starts at the centre, bends left
    detector._smoothed_error = 0.9  # the dashes are to the right
    assert detector._wall_side([inner_left], 360, 85) == 0.0
    detector._smoothed_error = 0.1
    assert detector._wall_side([inner_left], 360, 85) == 0.0


def test_error_rate_limit_only_slows_the_output(default_config: AppConfig) -> None:
    cfg = replace(
        default_config.perception, gating_width_ratio=0.7, max_err_jump=1.0, reacquire_confirm_frames=1, ema_alpha=0.9
    )
    centered = make_white_board_frame(center_offset_px=0, include_dashes=True)
    shifted = make_white_board_frame(center_offset_px=150, include_dashes=True)
    runs = {}
    for rate in (0.0, 1.0):
        detector = LaneDetector(replace(cfg, max_err_rate=rate), profile_name="white_board_black_dash")
        runs[rate] = [
            detector.detect(FramePacket(i * 0.04, i, centered if i < 3 else shifted)).lateral_error
            for i in range(20)
        ]
    assert max(np.abs(np.diff(runs[0.0]))) > 1.0 * 0.04
    assert max(np.abs(np.diff(runs[1.0]))) <= 1.0 * 0.04 + 1e-9
    assert runs[1.0][-1] == pytest.approx(runs[0.0][-1], abs=1e-6)
    # A new run starts at its own first measurement instead of creeping toward it.
    detector.reset()
    assert detector.detect(FramePacket(9.0, 0, shifted)).lateral_error == pytest.approx(runs[0.0][-1], abs=0.05)


def test_dash_chain_never_links_across_a_solid_border(default_config: AppConfig) -> None:
    cfg = replace(default_config.perception, dash_chain_z=6.0)
    detector = LaneDetector(cfg, profile_name="pink_board_black_dash")
    rails = np.zeros((151, 360), dtype=np.int32)
    detector._dash_centroids = np.array([[180.0, 130.0], [180.0, 70.0], [230.0, 45.0]])
    assert detector._dash_chain_heading(rails, (180.0, 130.0), 360, 151)[0] > 0.1
    rails[100, :] = 1
    assert detector._dash_chain_heading(rails, (180.0, 130.0), 360, 151) is None


def test_left_turns_are_previewed_farther_than_right_turns(default_config: AppConfig) -> None:
    """The car's left circle is wider, so turn_in_left_extra_z extends the reach for left bends only."""
    rails = np.zeros((151, 360), dtype=np.int32)
    for side in (1.0, -1.0):
        dashes = np.array([[180.0, 130.0], [180.0 + side * 8, 60.0], [180.0 + side * 60, 20.0]])
        out = []
        for extra in (0.0, 2.0):
            cfg = replace(default_config.perception, dash_chain_z=2.0, turn_in_left_extra_z=extra)
            detector = LaneDetector(cfg, profile_name="pink_board_black_dash")
            detector._dash_centroids = dashes
            out.append(side * detector._dash_chain_heading(rails, (180.0, 130.0), 360, 151)[0])
        assert out[0] > 0.0
        assert out[1] == out[0] if side > 0 else out[1] > out[0] + 0.05


def test_wide_entry_moves_outward_only_while_the_turn_is_still_far(default_config: AppConfig) -> None:
    base = replace(default_config.perception, dash_chain_z=1.5, wide_entry_z=4.0)
    for flip, side in ((False, 1.0), (True, -1.0)):  # the frame shows a right turn
        frame = _hairpin_frame()
        frame = frame[:, ::-1].copy() if flip else frame
        bias = []
        for weight in (0.0, 0.3):
            detector = LaneDetector(replace(base, wide_entry_bias=weight), profile_name="pink_board_black_dash")
            for i in range(12):
                est = detector.detect(FramePacket(i * 0.04, i, frame))
            bias.append(side * est.edge_bias)
        assert bias[1] < bias[0] - 0.05  # away from the turn side
        # Once the near preview sees the same bend, both bearings agree and nothing is shifted.
        near = replace(base, dash_chain_z=4.0, wide_entry_bias=0.3)
        for cfg in (near, replace(near, wide_entry_bias=0.0)):
            detector = LaneDetector(cfg, profile_name="pink_board_black_dash")
            for i in range(12):
                est = detector.detect(FramePacket(i * 0.04, i, frame))
            bias.append(side * est.edge_bias)
        assert abs(bias[2] - bias[3]) < 1e-6


@pytest.mark.parametrize("size", [(1280, 720), (848, 478), (640, 360), (1920, 1080), (360, 202), (500, 300)])
def test_roi_resize_equals_the_rows_of_a_full_resize(size: tuple[int, int]) -> None:
    from autonomous_rc.perception.lane_detector import _resize_roi

    w, h = size
    noise = np.random.default_rng(0).integers(0, 255, (h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    frame = cv2.resize(noise, size, interpolation=cv2.INTER_LINEAR)
    cv2.line(frame, (w // 3, h), (w // 2, h // 3), (0, 0, 0), 3)
    work_h = round(h * 360 / w)
    for y1, y2 in ((round(0.56 * work_h), round(0.98 * work_h)), (0, work_h)):
        full = cv2.resize(frame, (360, work_h), interpolation=cv2.INTER_AREA)[y1:y2]
        diff = cv2.absdiff(_resize_roi(frame, 360, work_h, y1, y2, cv2.INTER_AREA), full)
        assert diff.shape == full.shape and diff.mean() < 1.5


# --- Automatic surface detection ----------------------------------------------------------------


def _board(road_bgr: tuple[int, int, int], ink_bgr: tuple[int, int, int] = (22, 22, 24)) -> np.ndarray:
    """Dashed board of any color, with dark or light paint and a gray floor beside it."""
    frame = np.full((360, 640, 3), road_bgr, dtype=np.uint8)
    frame[:187] = (110, 120, 130)
    frame[187:, :60] = frame[187:, 580:] = (95, 100, 105)
    for x in (166, 474):
        cv2.line(frame, (x, 187), (x, 360), ink_bgr, 7)
    for y in range(208, 352, 34):
        cv2.rectangle(frame, (315, y), (325, y + 14), ink_bgr, -1)
    return frame


def _auto_run(detector: LaneDetector, frame: np.ndarray, count: int, start: int = 0) -> list[str]:
    return [detector.detect(FramePacket(i * 0.04, i, frame)).profile_name for i in range(start, start + count)]


@pytest.mark.parametrize(
    ("frame", "is_dark"),
    [
        (make_white_board_frame(), False),
        (make_pink_board_frame(), False),
        (_board((90, 170, 80)), False),  # green
        (_board((200, 110, 40)), False),  # blue
        (_board((60, 200, 220)), False),  # yellow
        (make_dark_mat_frame(), True),
        (_board((70, 45, 40), (235, 238, 240)), True),  # dark blue road, white paint
    ],
)
def test_auto_decides_the_surface_on_the_first_frame(
    default_config: AppConfig, frame: np.ndarray, is_dark: bool
) -> None:
    detector = LaneDetector(default_config.perception, profile_name=AUTO_PROFILE)
    assert detector.surface.auto and detector.surface.road_is_dark is None
    est = detector.detect(FramePacket(0.0, 0, frame))
    assert est.status == TrackingStatus.TRACKING and abs(est.lateral_error) < 0.08
    assert est.profile_name == ("auto:dark" if is_dark else "auto:light")
    assert detector.surface.road_is_dark is is_dark
    assert detector.surface.confidence > 0.5
    assert detector.surface.road_bgr is not None
    assert len(set(_auto_run(detector, frame, 40, 1))) == 1


def test_auto_matches_the_explicit_profile(default_config: AppConfig) -> None:
    for frame, name in (
        (_turn_frame(), "pink_board_black_dash"),
        (make_dark_mat_frame(center_offset_px=40), "dark_mat_white_dash"),
    ):
        auto = LaneDetector(default_config.perception, profile_name=AUTO_PROFILE)
        fixed = LaneDetector(default_config.perception, profile_name=name)
        for i in range(15):
            packet = FramePacket(i * 0.04, i, frame)
            a, b = auto.detect(packet), fixed.detect(packet)
            assert replace(a, profile_name=b.profile_name) == b
        assert fixed.surface.auto is False and fixed.surface.confidence == 1.0
        assert fixed.surface.road_is_dark is auto.surface.road_is_dark


def _shadow(frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    out[:, 200:420] = (out[:, 200:420] * 0.4).astype(np.uint8)
    return out


def _glare(frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    for x in range(180, 470, 45):  # thin blown-out reflections, the shape of light paint
        cv2.line(out, (x, 200), (x + 12, 359), (255, 255, 255), 8)
    return out


@pytest.mark.parametrize("disturb", [_shadow, _glare, lambda f: 255 - f])
@pytest.mark.parametrize("make", [make_pink_board_frame, make_dark_mat_frame])
def test_passing_disturbances_do_not_flip_the_surface(default_config: AppConfig, make, disturb) -> None:
    detector = LaneDetector(default_config.perception, profile_name=AUTO_PROFILE)
    names = _auto_run(detector, make(), 15)
    names += _auto_run(detector, disturb(make()), 40, 15)  # 1.6 s
    names += _auto_run(detector, make(), 10, 55)
    assert len(set(names)) == 1
    assert detector.detect(FramePacket(2.6, 65, make())).status == TrackingStatus.TRACKING


def test_auto_ignores_the_floor_after_leaving_the_board(default_config: AppConfig) -> None:
    """Light joints on a dark floor look like a dark road, but the car is off the lane by then."""
    detector = LaneDetector(default_config.perception, profile_name=AUTO_PROFILE)
    _auto_run(detector, make_white_board_frame(), 15)
    floor = np.full((360, 640, 3), (60, 62, 65), dtype=np.uint8)
    for x in range(20, 640, 150):
        cv2.line(floor, (x, 190), (x, 359), (190, 190, 190), 6)
    assert set(_auto_run(detector, floor, 40, 15)) == {"auto:light"}


@pytest.mark.parametrize(
    ("wrong", "right", "expected"),
    [
        (make_dark_mat_frame(), make_pink_board_frame(), "auto:light"),
        (make_white_board_frame(), make_dark_mat_frame(), "auto:dark"),
    ],
)
def test_wrong_first_decision_is_corrected_quickly(
    default_config: AppConfig, wrong: np.ndarray, right: np.ndarray, expected: str
) -> None:
    detector = LaneDetector(default_config.perception, profile_name=AUTO_PROFILE)
    first = _auto_run(detector, wrong, 1)[0]
    names = _auto_run(detector, right, 12, 1)
    assert first != expected and names[-1] == expected
    assert sum(a != b for a, b in zip([first, *names], names)) == 1  # one correction, no flapping
    est = detector.detect(FramePacket(1.0, 13, right))
    assert est.status == TrackingStatus.TRACKING and abs(est.lateral_error) < 0.1
    road = right[340, 280]  # nothing of the old surface survives in the road reference
    assert np.allclose(detector.surface.road_bgr, road, atol=12)


def test_moving_a_trusted_car_to_another_track_is_noticed(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name=AUTO_PROFILE)
    _auto_run(detector, make_pink_board_frame(), 20)
    lifted = np.full((360, 640, 3), 90, dtype=np.uint8)
    _auto_run(detector, lifted, 70, 20)
    assert _auto_run(detector, make_dark_mat_frame(), 10, 90)[-1] == "auto:dark"


@pytest.mark.parametrize("phase", range(5))
def test_trusted_surface_flips_in_the_same_time_although_few_frames_are_scored(phase: int) -> None:
    from autonomous_rc.perception.lane_detector import _SURFACE_FLIP_FRAMES_TRUSTED, _SurfaceClassifier

    surface, scored = _SurfaceClassifier(), 0

    def feed(score: float) -> bool:
        nonlocal scored
        due = surface.due(tracked=True)
        scored += due
        return surface.update(score if due else None, tracked=True)

    for _ in range(11 + phase):
        feed(1.0)
    assert surface.trusted
    scored = 0
    frames = next(n for n in range(1, 400) if feed(-1.0))
    assert _SURFACE_FLIP_FRAMES_TRUSTED - 5 < frames <= _SURFACE_FLIP_FRAMES_TRUSTED
    assert scored == 10


def test_gaps_between_dashes_do_not_keep_a_wrong_surface_alive() -> None:
    """On the opposite surface the gaps look like dashes; following them must not hold the old decision."""

    def board(road: tuple[int, int, int], ink: tuple[int, int, int]) -> np.ndarray:
        frame = np.full((360, 640, 3), road, np.uint8)
        frame[:187] = (110, 120, 130)
        for x in (166, 474):
            cv2.line(frame, (x, 187), (x, 360), ink, 7)
        for y in range(208, 352, 34):
            cv2.rectangle(frame, (315, y), (325, y + 14), ink, -1)
        return frame

    detector = LaneDetector(load_config(REPO_ROOT / "config.live_v1.yaml").perception, AUTO_PROFILE)
    light, dark = board((200, 200, 200), (22, 22, 24)), board((70, 45, 40), (235, 238, 240))
    names = [detector.detect(FramePacket(i * 0.04, i, light if i < 33 else dark)).profile_name for i in range(110)]
    assert "light" in names[32] and "dark" in names[-1]


def test_auto_rejects_a_config_without_both_polarities_at_once(default_config: AppConfig) -> None:
    light = {k: p for k, p in default_config.perception.profiles.items() if p.polarity == "dark_on_light"}
    with pytest.raises(ValueError, match="light_on_dark"):
        LaneDetector(replace(default_config.perception, profiles=light), profile_name=AUTO_PROFILE)


def test_auto_without_evidence_stays_undecided_and_reset_starts_over(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name=AUTO_PROFILE)
    blank = np.full((360, 640, 3), 200, dtype=np.uint8)
    est = detector.detect(FramePacket(0.0, 0, blank))
    assert est.status == TrackingStatus.LOST
    assert detector.surface.road_is_dark is None and detector.surface.confidence == 0.0
    _auto_run(detector, make_dark_mat_frame(), 5, 1)
    assert detector.surface.road_is_dark is True
    detector.reset()
    assert detector.surface.road_is_dark is None and detector.surface.road_bgr is None


def test_grey_gaps_between_dashes_are_opened(default_config: AppConfig) -> None:
    contrast = np.zeros((40, 60), np.uint8)
    contrast[18:21, 5:20] = contrast[18:21, 23:38] = 100
    contrast[18:21, 20:23] = 45  # above the ink threshold, but far weaker than the dashes beside it
    contrast[30:33, 5:38] = 45  # a faint line of its own must stay
    plain = LaneDetector(default_config.perception)
    opened = LaneDetector(replace(default_config.perception, gap_contrast_ratio=0.6))
    assert np.array_equal(plain._open_gaps(contrast), contrast)
    result = opened._open_gaps(contrast)
    assert not result[18:21, 20:23].any()
    assert (result[18:21, 5:20] == 100).all() and (result[30:33, 5:38] == 45).all()


@pytest.mark.parametrize(
    ("sweep", "error", "confirmed"),
    [
        (0.15, 0.55, True),  # the same place again
        (0.15, 0.80, False),  # moved on: rejected as long as the option is off
        (0.40, 0.80, True),  # moved on in the same direction, as in a quick turn
        (0.40, 0.20, False),  # came back: a flicker, not a turn
        (0.40, 0.95, False),  # farther than a car can turn in one picture
    ],
)
def test_a_steady_sweep_confirms_a_jump(
    default_config: AppConfig, sweep: float, error: float, confirmed: bool
) -> None:
    detector = LaneDetector(replace(default_config.perception, confirm_sweep=sweep))
    detector._smoothed_error, detector._jump_cand_err = 0.0, 0.5
    assert detector._confirms(error) is confirmed


def test_lamp_reflections_leave_no_dark_gaps() -> None:
    """Bright streaks on a shiny board: the road between two of them is no dark dash. Real dashes stay."""
    kernel = np.ones((31, 31), np.uint8)
    glare = np.full((160, 640), 150, np.uint8)
    for x in (280, 304, 328):
        cv2.line(glare, (x, 20), (x - 6, 140), 250, 10)
    dash = np.full((160, 640), 150, np.uint8)
    cv2.line(dash, (320, 60), (320, 100), 30, 10)

    def contrast(gray: np.ndarray) -> int:
        return int(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel).max())

    assert contrast(glare) == 100  # as strong as ink: the fault of the first real v8 drive
    assert contrast(_flatten_glare(glare, 1.15)) < 25
    assert contrast(_flatten_glare(dash, 1.15)) == contrast(dash) == 120
