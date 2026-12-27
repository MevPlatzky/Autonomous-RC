"""City board, sprites, scenarios, reverse parking."""

from __future__ import annotations

from dataclasses import replace
import math

import cv2
import numpy as np
import pytest

from autonomous_rc.behavior import CityDriver, Meaning
from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.perception.lane_detector import LaneDetector
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.pipeline import AutonomousPipeline
from autonomous_rc.simulation import PerspectiveCameraRenderer, props
from autonomous_rc.simulation.city import BOARD_COLORS, CITY_ROUTES, build_city_track, draw_city_board
from autonomous_rc.simulation.city_backend import Actor, CityBackend, CityReport, Scenario, SensorModel, load_scenarios
from autonomous_rc.simulation.junction_trial import run_junctions
from autonomous_rc.simulation.parking_trial import run_parking
from autonomous_rc.simulation.renderer import Sprite

PERFECT = SensorModel(distance_error=0.0, offset_error_m=0.0, miss_rate=0.0, delay_frames=0)


@pytest.fixture(scope="module")
def config() -> AppConfig:
    return load_config("config.city.yaml")


def drive(config: AppConfig, scenario: Scenario, direction: str = "cw", seconds: float = 9.0) -> CityReport:
    backend = CityBackend(config, build_city_track(direction=direction), scenario, sim_cfg=replace(config.simulation, duration_s=seconds))
    with backend:
        pipeline = AutonomousPipeline(LaneDetector(config.perception), PidSpeedController(config.control), OverlayRenderer(config.overlay),
                                      city=CityDriver(config), sensor=backend)
        pipeline.run(backend)
        return backend.city_report()


@pytest.mark.parametrize("color", sorted(BOARD_COLORS))
def test_board_has_its_size_and_ink(color: str) -> None:
    board = draw_city_board(color)
    assert board.shape == (1000, 1400, 3)
    away = np.abs(board.astype(int) - BOARD_COLORS[color]).max(axis=2) > 60
    assert 0.02 < away.mean() < 0.12


@pytest.mark.parametrize("route", CITY_ROUTES)
def test_routes_are_closed_and_drivable(route: str) -> None:
    track = build_city_track(route)
    assert track.length_m > 2.0
    turned = np.abs(np.diff(np.unwrap(np.arctan2(track.tangents_xy[:, 1], track.tangents_xy[:, 0]))))
    assert turned.max() / (track.length_m / len(turned)) < 7.0  # 1/m: no bend tighter than the car can turn


def test_unknown_names_are_refused() -> None:
    with pytest.raises(ValueError, match="route"):
        build_city_track("square")
    with pytest.raises(ValueError, match="color"):
        draw_city_board("green")
    with pytest.raises(ValueError, match="junctions"):
        build_city_track("left", junctions=False)
    with pytest.raises(ValueError, match="kind"):
        Actor("dragon", 1.0, 0.0)


@pytest.fixture(scope="module")
def camera() -> PerspectiveCameraRenderer:
    return PerspectiveCameraRenderer(build_city_track(), width=640, height=360, camera_height_m=0.04, camera_pitch_deg=0.0, camera_hfov_deg=90.0, barrel_k1=0.0)


def _changed(camera: PerspectiveCameraRenderer, sprite: Sprite) -> tuple[np.ndarray, np.ndarray]:
    difference = cv2.absdiff(camera.render(0.4, 0.15, 0.0), camera.render(0.4, 0.15, 0.0, sprites=[sprite])).max(axis=2)
    return np.nonzero(difference > 25)


def test_a_sprite_stands_where_geometry_says(camera: PerspectiveCameraRenderer) -> None:
    red = np.full((40, 40, 4), (0, 0, 255, 255), np.uint8)
    # 40 cm ahead, 10 cm to the right; the focal length is 320 pixels.
    rows, cols = _changed(camera, Sprite(0.8, 0.05, 0.04, 0.08, red, facing_rad=math.pi))
    assert cols.mean() == pytest.approx(320 + 320 * 0.10 / 0.40, abs=2)
    assert np.ptp(cols) == pytest.approx(320 * 0.04 / 0.40, abs=2)
    assert rows.max() == pytest.approx(180 + 320 * 0.04 / 0.40, abs=2)
    assert rows.min() == pytest.approx(180 - 320 * 0.04 / 0.40, abs=2)


def test_a_sprite_is_not_mirrored_and_has_no_back(camera: PerspectiveCameraRenderer) -> None:
    half = np.zeros((40, 40, 4), np.uint8)
    half[:, :20] = (0, 0, 255, 255)  # only its left half is there
    _, cols = _changed(camera, Sprite(0.8, 0.15, 0.08, 0.08, half, facing_rad=math.pi))
    assert cols.max() <= 321
    assert len(_changed(camera, Sprite(0.8, 0.15, 0.08, 0.08, half, facing_rad=0.0))[0]) == 0


def test_signs_can_be_drawn() -> None:
    for name in ("stop", "speed_limit", "end_limit", "warning", "parking"):
        assert props.sign_face(name, 30)[:, :, 3].any()
    with pytest.raises(ValueError, match="No drawing"):
        props.sign_face("moose")


def test_the_shipped_scenarios_load() -> None:
    scenarios = load_scenarios()
    assert {"plain", "stop_sign", "red_light", "rush_hour"} <= set(scenarios)


def test_a_wrong_scenario_is_named(tmp_path) -> None:
    path = tmp_path / "s.yaml"
    path.write_text("broken:\n  things:\n    - {kind: stop, at: 1.0, sied: 0.1}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken"):
        load_scenarios(path)


def test_the_sensor_reports_true_places(config: AppConfig) -> None:
    scenario = Scenario("x", (Actor("obstacle", 0.4, 0.05),))
    with CityBackend(config, build_city_track(), scenario, sensor=PERFECT) as backend:
        seen = backend.look(backend.read_frame(), None)
    assert [s.meaning for s in seen] == [Meaning.OBSTACLE]
    assert seen[0].distance_m == pytest.approx(0.4 - 0.5 * config.simulation.camera_forward_m, abs=0.005)
    assert seen[0].offset_m == pytest.approx(0.05)


def test_the_judge_sees_a_collision_and_a_missed_stop(config: AppConfig) -> None:
    blind = replace(config, behavior=replace(config.behavior, sight_m=0.0))
    report = drive(blind, Scenario("x", (Actor("obstacle", 0.7, 0.05), Actor("stop", 0.9, 0.13), Actor("light", 1.1, 0.13, red=60.0))))
    assert not report.passed
    assert {"hit a obstacle", "drove past a stop sign", "ran a red light"} <= set(report.problems)


@pytest.mark.parametrize("name", ["stop_sign", "pedestrian_crosses", "obstacle_right"])
def test_scenarios_pass_in_the_whole_pipeline(config: AppConfig, name: str) -> None:
    scenario = load_scenarios()[name]
    report = drive(config, replace(scenario, must_reach_m=1.2), seconds=12.0)
    assert report.passed, report.problems


def test_parks_backwards_in_a_bay_on_the_right(config: AppConfig) -> None:
    result = run_parking(config, "cw")
    assert result.parked, result
    assert abs(result.angle_deg) < 10.0


@pytest.mark.parametrize("direction", ["cw", "ccw"])
def test_turns_at_junctions_without_leaving_the_road(config: AppConfig, direction: str) -> None:
    result = run_junctions(config, "left", direction, seconds=12.0)
    assert result.turns >= 2 and result.exits == 0, result


def test_parking_needs_reverse(config: AppConfig) -> None:
    with pytest.raises(ValueError, match="allow_reverse"):
        run_parking(replace(config, throttle=replace(config.throttle, allow_reverse=False)), "cw")


def test_the_pipeline_needs_driver_and_sensor_together(config: AppConfig) -> None:
    with pytest.raises(ValueError, match="sensor"):
        AutonomousPipeline(LaneDetector(config.perception), PidSpeedController(config.control), OverlayRenderer(config.overlay), city=CityDriver(config))
