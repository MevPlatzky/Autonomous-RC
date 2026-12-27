"""Visual odometry on rendered pictures, where the true movement is known."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autonomous_rc.mapping.visual_odometry import Lens, VisualMotion, VisualOdometry
from autonomous_rc.simulation.renderer import PerspectiveCameraRenderer
from autonomous_rc.simulation.tracks import build_track

HEIGHT_M, LEVER_M = 0.039, 0.025
# The same lens, once as the renderer and once as the odometry describes it.
HFOV_DEG, BARREL = 110.4, 0.53
FOCAL = 0.5 / math.tan(math.radians(0.5 * HFOV_DEG)) * (1.0 + BARREL)
K1 = BARREL / (4.0 * (0.5**2 + (0.5 * 9.0 / 16.0) ** 2))


@pytest.fixture(scope="module")
def renderer() -> PerspectiveCameraRenderer:
    return PerspectiveCameraRenderer(
        build_track("white_45x130", direction="cw"),
        width=1280,
        height=720,
        camera_height_m=HEIGHT_M,
        camera_pitch_deg=0.0,
        camera_hfov_deg=HFOV_DEG,
        barrel_k1=-BARREL,
    )


def _odometry(**changes: float) -> VisualOdometry:
    return VisualOdometry(Lens(0.5, FOCAL, K1), HEIGHT_M, LEVER_M, **changes)


def _drive(renderer: PerspectiveCameraRenderer, odometry: VisualOdometry, step_m: float, yaw: float) -> np.ndarray:
    """Drive from the start line; returns (yaw right, forward) per picture as measured."""
    x, y, heading = renderer._track.start_pose()
    found = []
    for _ in range(10):
        camera = x + LEVER_M * math.cos(heading), y + LEVER_M * math.sin(heading)
        motion = odometry.step(renderer.render(*camera, heading))
        if motion.forward is not None:
            found.append(motion)
        x += step_m * math.cos(heading - 0.5 * yaw)
        y += step_m * math.sin(heading - 0.5 * yaw)
        heading -= yaw
    assert len(found) >= 7
    return np.array(found, dtype=float)


@pytest.mark.parametrize(("step_m", "yaw_deg"), [(0.002, 0.0), (0.006, 0.0), (0.008, 0.0), (0.005, 3.0), (0.005, -3.0)])
def test_measures_the_driven_distance_and_the_turn(
    renderer: PerspectiveCameraRenderer, step_m: float, yaw_deg: float
) -> None:
    found = _drive(renderer, _odometry(), step_m, math.radians(yaw_deg))
    assert np.median(found[:, 1]) == pytest.approx(step_m, rel=0.12, abs=3e-4)
    assert math.degrees(np.median(found[:, 0])) == pytest.approx(yaw_deg, abs=0.35)


def test_a_standing_car_does_not_move(renderer: PerspectiveCameraRenderer) -> None:
    found = _drive(renderer, _odometry(), 0.0, 0.0)
    assert np.abs(found).max() < 1e-4


def test_scales_are_applied(renderer: PerspectiveCameraRenderer) -> None:
    plain = _drive(renderer, _odometry(), 0.005, 0.05)
    scaled = _drive(renderer, _odometry(yaw_scale=1.1, forward_scale=1.2), 0.005, 0.05)
    assert scaled == pytest.approx(plain * [1.1, 1.2])


def test_pictures_without_marks_measure_nothing() -> None:
    odometry = _odometry()
    blank = np.full((720, 1280, 3), 128, np.uint8)
    assert odometry.step(blank) == VisualMotion()
    assert odometry.step(blank) == VisualMotion()


def test_reset_forgets_the_last_picture(renderer: PerspectiveCameraRenderer) -> None:
    odometry = _odometry()
    _drive(renderer, odometry, 0.005, 0.0)
    odometry.reset()
    x, y, heading = renderer._track.start_pose()
    assert odometry.step(renderer.render(x, y, heading)) == VisualMotion()


def test_lens_pixels_invert_tangents() -> None:
    lens = Lens(0.51, 0.532, 0.4)
    points = np.array([[10.0, 260.0], [240.0, 200.0], [470.0, 150.0]])
    assert lens.pixels(*lens.tangents(points, 480, 270), 480, 270) == pytest.approx(points, abs=0.05)


def test_a_point_on_a_line_only_counts_across_it() -> None:
    picture = np.full((40, 40), 200, np.uint8)
    picture[20:, :] = 20  # one horizontal edge
    grip = VisualOdometry._grip(picture, np.array([[20.0, 20.0]]))[0]
    assert grip @ [1.0, 0.0] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert grip @ [0.0, 1.0] == pytest.approx([0.0, 1.0], abs=1e-6)
