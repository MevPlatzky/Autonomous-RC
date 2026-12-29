"""Track mapper tests in a small synthetic world: no rendering, so many laps run in seconds."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control.car_model import CarModel, CarParams
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.mapping import MapHint, MapLog, MapState, TrackMapper, with_map_mode, with_map_shown
from autonomous_rc.mapping.geometry import LineSet, project_border
from autonomous_rc.mapping.road_map import ClosedLap, KeyFrame, refine_road
from autonomous_rc.mapping.visual_odometry import Lens, VisualMotion
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus
from autonomous_rc.simulation.physics import BicycleCarPhysics

REPO_ROOT = Path(__file__).resolve().parents[2]
SIZE = (640, 360)
DT = 0.04
HALF_WIDTH = 0.065


@pytest.fixture(scope="module")
def cfg() -> AppConfig:
    config = load_config(REPO_ROOT / "configs/config.live_v2.yaml")
    control = replace(
        config.control,
        plant_delay_s=0.16,
        plant_steer_tau_s=0.05,
        plant_speed_tau_s=0.5,
        plant_curvature_left=8.0,
        plant_curvature_right=9.0,
    )
    car = replace(config.simulation, steer_center_error_pct=-3.2)
    return with_map_mode(replace(config, control=control, simulation=car), "assist")


def _loop(length: float, width: float, radius: float) -> np.ndarray:
    """Counter-clockwise rounded rectangle, 5 mm steps, starting on the lower straight."""
    parts = []
    x, y = 0.5 * length - radius, 0.5 * width - radius
    for (cx, cy), start in zip(((x, -y), (x, y), (-x, y), (-x, -y)), (-90, 0, 90, 180)):
        a = np.radians(np.linspace(start, start + 90, 40))
        parts.append(np.column_stack([cx + radius * np.cos(a), cy + radius * np.sin(a)]))
    pts = np.vstack([[[0.0, -0.5 * width]], *parts, [[0.0, -0.5 * width]]])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    at = np.arange(0.0, s[-1], 0.005)
    return np.column_stack([np.interp(at, s, pts[:, k]) for k in (0, 1)])


class World:
    """A car with the modelled delay and lags that follows the lane centre and sees both borders."""

    def __init__(self, cfg: AppConfig, *, clockwise: bool = False, speed_factor: float = 1.0) -> None:
        center = _loop(0.95, 0.55, 0.16)
        self.center = center[::-1] if clockwise else center
        step = np.roll(self.center, -1, axis=0) - np.roll(self.center, 1, axis=0)
        step /= np.hypot(*step.T)[:, None]
        self.normal = np.column_stack([-step[:, 1], step[:, 0]])
        self.length = len(center) * 0.005
        self.params = CarParams.from_control(cfg.control)
        self.center_wheel = 50.0 + cfg.simulation.steer_center_error_pct  # drives this car straight
        self.cfg = cfg
        self.pose = np.array([*self.center[0], math.atan2(step[0, 1], step[0, 0])])
        self.start = self.pose.copy()
        self.speed_factor = speed_factor
        self.speed = self.steer = self.time = self.driven = 0.0
        self.sent = deque([ControlCommand(50.0, 0.0)] * 4)
        self.view_shift = 0.0  # metres that the seen borders are moved sideways: a contradiction

    @property
    def laps(self) -> float:
        return self.driven / self.length

    def lane(self, status: TrackingStatus = TrackingStatus.TRACKING) -> LaneEstimate:
        borders = []
        for side in (1.0, -1.0):
            xy = self.center + (side * HALF_WIDTH + self.view_shift) * self.normal - self.pose[:2]
            c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
            forward, left = c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1]
            index = int(np.argmin(np.hypot(*(self.center - self.pose[:2]).T)))
            order = (index + np.arange(0, 80)) % len(xy)
            forward, left = forward[order], left[order]
            seen = (forward > 0.07) & (forward < 0.4) & (np.abs(left) < 1.2 * forward)
            p = self.cfg.perception
            v = p.horizon_ratio * SIZE[1] + p.focal_ratio * SIZE[0] * 0.052 / forward[seen]
            u = 0.5 * SIZE[0] - left[seen] * p.focal_ratio * SIZE[0] / forward[seen]
            borders.append(tuple((float(a), float(b)) for a, b in zip(u, v)))
        return LaneEstimate(
            status=status,
            valid=status is not TrackingStatus.LOST,
            lateral_error=0.0,
            curvature=0.0,
            confidence=1.0,
            lookahead_point=None,
            centerline_points=(),
            roi_box=(0, 0, *SIZE),
            matched_scanlines=8,
            total_scanlines=8,
            profile_name="test",
            left_border_points=borders[0],
            right_border_points=borders[1],
        )

    def command(self) -> ControlCommand:
        """Pure pursuit on the true centre, from where the command takes effect."""
        ahead = 0.10 + self.speed * 0.2
        index = int(np.argmin(np.hypot(*(self.center - self.pose[:2]).T))) + int(ahead / 0.005)
        dx, dy = self.center[index % len(self.center)] - self.pose[:2]
        alpha = math.remainder(math.atan2(dy, dx) - self.pose[2], 2.0 * math.pi)
        bend = 2.0 * math.sin(alpha) / math.hypot(dx, dy)
        lock = -bend / (self.params.curvature_left if bend > 0 else self.params.curvature_right)
        return ControlCommand(self.center_wheel + 50.0 * max(-1.0, min(1.0, lock)), 62.0)

    def drive(self, command: ControlCommand) -> None:
        self.sent.append(command)
        active = self.sent.popleft()
        model = CarModel(self.params)
        self.steer += DT / (self.params.steer_tau_s + DT) * ((active.wheel - self.center_wheel) / 50.0 - self.steer)
        target = self.speed_factor * model.steady_speed(active.speed, abs(self.steer))
        self.speed += DT / (self.params.speed_tau_s + DT) * (target - self.speed)
        curvature = self.params.curvature_right if self.steer > 0 else self.params.curvature_left
        self.pose[2] -= curvature * self.steer * self.speed * DT
        self.pose[:2] += self.speed * DT * np.array([math.cos(self.pose[2]), math.sin(self.pose[2])])
        self.driven += self.speed * DT
        self.time += DT

    def map_error(self, mapper: TrackMapper) -> tuple[float, float]:
        """(along, across) the lane, metres: where the mapper believes the car is minus where it is."""
        road = mapper.road
        assert road is not None
        s, offset = mapper._locate(road, None)
        delta = self.pose[:2] - self.center
        index = int(np.argmin(np.hypot(*delta.T)))
        along = math.remainder(s / road.length - index / len(self.center), 1.0) * self.length
        return along, offset - float(delta[index] @ self.normal[index])


def _step(world: World, mapper: TrackMapper, status: TrackingStatus = TrackingStatus.TRACKING) -> MapHint | None:
    hint = mapper.update(world.lane(status), world.time, SIZE)
    command = world.command()
    mapper.note_sent(command)
    world.drive(command)
    return hint


def _until(world: World, mapper: TrackMapper, laps: float) -> list[tuple[MapState, MapHint | None]]:
    log = []
    while world.laps < laps:
        log.append((mapper.state, _step(world, mapper)))
        assert world.time < 200.0
    return log


@pytest.fixture()
def locked(cfg: AppConfig) -> tuple[World, TrackMapper]:
    """Car and mapper shortly after the first lap was closed."""
    world, mapper = World(cfg), TrackMapper(cfg, synchronous=True)
    _until(world, mapper, 1.6)
    assert mapper.state is MapState.LOCKED
    return world, mapper


@pytest.mark.parametrize("clockwise", [False, True])
def test_first_lap_is_learned_from_zero(cfg: AppConfig, clockwise: bool) -> None:
    world, mapper = World(cfg, clockwise=clockwise), TrackMapper(cfg, synchronous=True)
    # The loop looks the same after half a lap; that must not close the map.
    assert all(state is MapState.LEARNING and hint is None for state, hint in _until(world, mapper, 0.95))
    _until(world, mapper, 1.6)
    assert (mapper.state, mapper.laps) == (MapState.LOCKED, 1)
    road = mapper.road
    assert road is not None and road.closed
    assert road.length == pytest.approx(world.length, rel=0.04)
    assert float(np.median(road.left + road.right)) == pytest.approx(2 * HALF_WIDTH, abs=0.008)
    along, across = world.map_error(mapper)
    assert abs(along) < 0.03 and abs(across) < 0.01
    mapper.reset()
    assert (mapper.state, mapper.laps, mapper.road) == (MapState.LEARNING, 0, None)
    assert mapper.snapshot()["left"] == []


@pytest.mark.parametrize("factor", [0.90, 0.95, 1.08])
def test_a_speed_change_after_the_first_lap_does_not_shift_the_map(
    locked: tuple[World, TrackMapper], factor: float
) -> None:
    world, mapper = locked
    world.speed_factor = factor
    errors, states = [], []
    while world.laps < 3.3:
        _step(world, mapper)
        errors.append(world.map_error(mapper))
        states.append(mapper.state)
    along, across = np.abs(errors).max(axis=0)
    assert along < 0.05 and across < 0.012
    assert np.mean([s is MapState.LOCKED for s in states]) > 0.95
    assert mapper.laps == 3
    assert mapper._scale == pytest.approx(factor, abs=0.06)


def test_contradiction_with_the_camera_silences_the_map_in_the_same_frame(
    locked: tuple[World, TrackMapper],
) -> None:
    world, mapper = locked
    while (hint := _step(world, mapper)) is None or hint.weight < 1.0:
        pass
    world.view_shift = 0.05  # the borders are suddenly somewhere else
    assert _step(world, mapper) is None
    assert mapper.state is MapState.RELOCKING
    assert mapper.snapshot()["trust"] == 0.0
    for _ in range(10):
        assert _step(world, mapper) is None
    world.view_shift = 0.0
    hints = [_step(world, mapper) for _ in range(120)]
    assert mapper.state is MapState.LOCKED
    weights = [h.weight for h in hints if h is not None]
    assert weights[0] < 0.5 and weights[-1] == 1.0  # fades back in
    assert mapper.laps >= 1


def test_only_clean_laps_reinforce_the_map(cfg: AppConfig) -> None:
    for status, learns in ((TrackingStatus.TRACKING, True), (TrackingStatus.COASTING, False)):
        world, mapper = World(cfg), TrackMapper(cfg, synchronous=True)
        _until(world, mapper, 1.6)
        while world.laps < 2.1:
            _step(world, mapper, status)
        before = mapper.snapshot()
        while world.laps < 3.2:
            hint = _step(world, mapper, status)
            assert status is TrackingStatus.TRACKING or hint is None  # no current measurement, no map either
        after = mapper.snapshot()
        assert (after["refinements"] > before["refinements"]) is learns
        assert (after["rev"] > before["rev"]) is learns
        assert mapper.road is not None
        assert mapper.road.length == pytest.approx(world.length, rel=0.04)


def test_refinement_is_a_weighted_average_of_the_seen_bins_only(locked: tuple[World, TrackMapper]) -> None:
    _, mapper = locked
    road = mapper.road
    assert road is not None
    n = len(road.s)
    # Views from the first third of the lap, with a road 6 mm wider on both sides.
    wide = LineSet.join(
        [LineSet.from_polyline(road.center + side * (d + 0.006)[:, None] * road.normal)
         for side, d in ((1.0, road.left), (-1.0, road.right))]
    )
    frames = []
    for i in range(0, n // 3):
        pose = np.array([*road.center[i], road.heading[i]])
        near = np.flatnonzero(np.hypot(*(wide.xy - pose[:2]).T) < 0.15)
        c, s = math.cos(-pose[2]), math.sin(-pose[2])
        origin = np.array([-(c * pose[0] - s * pose[1]), -(s * pose[0] + c * pose[1]), -pose[2]])
        frames.append(KeyFrame(0.0, 0.01 * i, pose, wide.take(near).moved(origin)))
    new = refine_road(road, frames, 0.2)
    grown = (new.left + new.right) - (road.left + road.right)
    seen = slice(3, n // 3 - 3)
    assert np.median(grown[seen]) == pytest.approx(0.012 / 2, abs=0.002)  # one old and one new lap
    assert np.max(np.abs(grown[n // 2 : n - 5])) < 0.0015
    assert new.laps[n // 6] == 2 and new.laps[3 * n // 4] == 1
    again = refine_road(replace(new, laps=np.full(n, 9.0)), frames, 0.2)
    assert np.median((again.left + again.right - new.left - new.right)[seen]) < 0.004  # older maps move less


def test_a_long_pause_drops_the_trust(locked: tuple[World, TrackMapper], cfg: AppConfig) -> None:
    world, mapper = locked
    world.time += 2.0
    assert _step(world, mapper) is None
    assert mapper.state is MapState.RELOCKING
    learning = TrackMapper(cfg, synchronous=True)
    learning.update(world.lane(), 0.0, SIZE)
    learning.note_sent(ControlCommand(50.0, 60.0))
    learning.update(world.lane(), 5.0, SIZE)
    assert learning.state is MapState.LEARNING and np.allclose(learning.pose, 0.0)


# --- Fusion in the controller ------------------------------------------------------------------


def _lane(error: float, status: TrackingStatus = TrackingStatus.TRACKING) -> LaneEstimate:
    return LaneEstimate(
        status=status, valid=True, lateral_error=error, curvature=0.0, confidence=1.0, lookahead_point=None,
        centerline_points=(), roi_box=(0, 0, *SIZE), matched_scanlines=8, total_scanlines=8, profile_name="test",
    )


def _hint(
    steer: float = 0.0, speed_limit: float = 100.0, brake_share: float = 1.0, weight: float = 1.0
) -> MapHint:
    return MapHint(steer, speed_limit, brake_share, weight, line_offset_m=0.0)


def _settled(cfg: AppConfig, lane: LaneEstimate, hint: MapHint | None) -> ControlCommand:
    controller = PidSpeedController(replace(cfg.control, delay_comp=0.0, kd=0.0))
    for i in range(20):
        command = controller.compute(lane, i * DT, hint)
    return command


def test_the_map_only_adds_a_bounded_turn_and_never_speed(cfg: AppConfig) -> None:
    lane = _lane(0.1)
    base = _settled(cfg, lane, None)
    push = _settled(cfg, lane, _hint(steer=8.0))
    assert push.wheel == pytest.approx(base.wheel + 8.0)
    assert _settled(cfg, lane, _hint(steer=8.0, weight=0.5)).wheel == pytest.approx(base.wheel + 4.0)
    slow = _settled(cfg, lane, _hint(speed_limit=0.0))
    assert cfg.control.min_speed <= slow.speed < base.speed  # never so slow that the car stalls
    part = _settled(cfg, lane, _hint(speed_limit=0.0, brake_share=0.5))
    assert part.speed == pytest.approx(0.5 * (base.speed + slow.speed))
    assert _settled(cfg, lane, _hint(speed_limit=100.0)) == base


def test_the_hint_of_the_mapper_is_bounded(locked: tuple[World, TrackMapper], cfg: AppConfig) -> None:
    world, mapper = locked
    hints = [hint for _, hint in _until(world, mapper, 2.7) if hint is not None]
    assert len(hints) > 100
    assert max(abs(h.steer) for h in hints) <= cfg.mapping.wheel_authority
    assert all(0.0 <= h.weight <= 1.0 and h.speed_limit > 0.0 for h in hints)


def test_the_camera_wins_against_the_map(cfg: AppConfig) -> None:
    for turn in (0.6, -0.6):  # a hard turn is never eased by the map
        assert _settled(cfg, _lane(turn), _hint(steer=-20.0 * turn)) == _settled(cfg, _lane(turn), None)
    coasting = _lane(0.1, TrackingStatus.COASTING)
    assert _settled(cfg, coasting, _hint(steer=8.0, speed_limit=10.0)) == _settled(cfg, coasting, None)


# --- Steering centre and quality of the closed lap ---------------------------------------------


def _with_center(cfg: AppConfig, percent: float) -> AppConfig:
    return replace(cfg, simulation=replace(cfg.simulation, steer_center_error_pct=percent))


def test_the_steering_centre_has_the_sign_of_the_measured_car() -> None:
    """center_byte 113 lets this car drift right, so it needs a little left (< 50 %) to go straight."""
    config = load_config(REPO_ROOT / "configs/config.live_v3.yaml")
    center = config.simulation.steer_center_error_pct
    mapper = TrackMapper(config, synchronous=True)
    assert config.steering.center_byte == 113 and center < 0.0
    assert mapper.report()["initial_steer_center"] == mapper.report()["learned_steer_center"] == center
    for wheel, turn in ((50.0 + center, 0.0), (50.0, 1.0), (50.0 + 2 * center, -1.0)):  # +1: to the right
        physics = BicycleCarPhysics(
            replace(config.simulation, latency_frames=0), config.steering, config.throttle
        )
        model = CarModel(CarParams.from_control(config.control))
        model.trim = mapper._car.trim
        for i in range(40):
            physics.step(ControlCommand(wheel, 60.0), DT)
            model.note(i * DT, wheel, 60.0)
        yaw = model.catch_up(40 * DT).yaw
        assert (np.sign(round(yaw, 6)), np.sign(round(-physics.state.yaw_rad, 6))) == (turn, turn)


def test_a_wrong_steering_centre_is_only_a_first_guess(cfg: AppConfig) -> None:
    world, mapper = World(cfg), TrackMapper(_with_center(cfg, cfg.simulation.steer_center_error_pct + 1.0))
    mapper._synchronous = True
    _until(world, mapper, 1.6)
    report = mapper.report()
    true = cfg.simulation.steer_center_error_pct
    assert mapper.state is MapState.LOCKED
    assert abs(report["learned_steer_center"] - true) < abs(report["initial_steer_center"] - true) - 0.1
    mapper.reset()  # the next START begins with the calibrated value again
    assert mapper.report()["learned_steer_center"] == report["initial_steer_center"]


def test_a_good_lap_may_assist_and_is_reported(locked: tuple[World, TrackMapper]) -> None:
    world, mapper = locked
    report = mapper.report()
    assert report["mode"] == "assist" and report["assist_allowed"] is True and report["assist_blocked_by"] == []
    assert abs(report["closure_angle_deg"]) < 10.0 and 0.0 <= report["closure_pos_cm"] < 12.0
    assert report["closure_scale"] == pytest.approx(1.0, abs=0.05)
    assert 0.0 < report["closure_time_s"] < world.time
    json.dumps(report)


def test_a_bad_lap_is_drawn_but_never_used(cfg: AppConfig) -> None:
    strict = replace(cfg, mapping=replace(cfg.mapping, max_closure_angle_deg=0.0))
    world, mapper = World(cfg), TrackMapper(strict, synchronous=True)
    log = _until(world, mapper, 1.9)
    assert mapper.state is MapState.LOCKED and mapper.snapshot()["line"]  # still drawn
    assert all(hint is None for _, hint in log)
    report = mapper.report()
    assert report["assist_allowed"] is False and report["assist_blocked_by"][0].startswith("angle ")
    mapper.reset()
    assert mapper.report()["assist_blocked_by"] == ["no loop closure"]
    assert mapper.report()["closure_time_s"] is None


@pytest.mark.parametrize(
    "angle, pos_cm, scale, blocked",
    [
        (-24.0, 11.0, 1.06, []),
        (-26.0, 11.0, 1.06, ["angle"]),
        (26.0, 11.0, 0.93, ["angle"]),
        (7.4, 18.8, 0.98, ["position"]),  # the real run live_20261225_134643
        (0.0, 0.0, 0.85, ["scale"]),
        (-49.3, 35.6, 1.159, ["angle", "position", "scale"]),
    ],
)
def test_every_closing_error_has_its_own_limit(
    cfg: AppConfig, angle: float, pos_cm: float, scale: float, blocked: list[str]
) -> None:
    lap = ClosedLap([], 0.0, scale, np.zeros(3), math.radians(angle), pos_cm / 100.0, scale)
    quality = TrackMapper(cfg)._judge(lap, 1.0)
    assert [reason.split()[0] for reason in quality.problems] == blocked


def test_map_log_uses_the_clock_of_the_recording_and_survives_a_restart() -> None:
    log = MapLog()
    log.note(None, 0.0)
    assert log.report is None
    waiting = {"closure_time_s": None, "assist_allowed": False}
    log.note(waiting, 1.0)
    assert log.report == waiting
    closed = {"closure_time_s": 9028.3, "assist_allowed": True}
    log.note(closed, 28.34)
    log.note(closed, 28.38)
    log.note(waiting, 30.0)  # paused and started again: a new map that never closed
    assert log.report == {"closure_time_s": 28.34, "assist_allowed": True}


def test_recorded_simulator_run_saves_the_map_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import run_simulator

    for mode, files in (("show", 1), ("off", 0)):
        out = tmp_path / mode
        args = ["--config", "configs/config.live_v3.yaml", "--track", "white_45x130", "--duration", "1", "--no-previews"]
        assert run_simulator.main([*args, "--record", "--map", mode, "--output-dir", str(out)]) == 0
        found = list(out.glob("*/run_meta.json"))
        assert len(found) == files
    meta = json.loads(next((tmp_path / "show").glob("*/run_meta.json")).read_text(encoding="utf-8"))
    assert (meta["mode"], meta["track"]) == ("sim", "white_45x130")
    assert set(meta["mapping"]) == {
        "mode", "closure_time_s", "closure_angle_deg", "closure_pos_cm", "closure_scale",
        "initial_steer_center", "learned_steer_center", "assist_allowed", "assist_blocked_by",
    }
    assert meta["mapping"]["assist_allowed"] is False


# --- Mini-map ----------------------------------------------------------------------------------


def test_mini_map_is_drawn_in_one_corner(cfg: AppConfig, locked: tuple[World, TrackMapper]) -> None:
    _, mapper = locked
    image = np.full((360, 640, 3), 200, dtype=np.uint8)
    lane, command = _lane(0.0), ControlCommand(50.0, 50.0)
    for track_map in (TrackMapper(cfg).snapshot(), mapper.snapshot()):
        renderer = OverlayRenderer(cfg.overlay)
        plain = renderer.render(image, lane, command, fps=25.0, profile_name="x")
        shown = renderer.render(image, lane, command, fps=25.0, profile_name="x", track_map=track_map)
        changed = np.argwhere(np.any(plain != shown, axis=2))
        assert changed[:, 1].min() > 0.7 * 640 and changed[:, 0].max() < 0.6 * 360
        assert np.all(image == 200)
    green = (shown[:, :, 1].astype(int) - shown[:, :, 2]) > 80
    assert np.count_nonzero(green[60:]) > 50  # the racing line


def test_with_map_mode(cfg: AppConfig) -> None:
    base = load_config(REPO_ROOT / "configs/config.live_v2.yaml")
    assert base.mapping.enabled is False  # off until it was tried on the real car
    assert with_map_mode(base, None) is base
    assert [(m.enabled, m.assist) for m in (with_map_mode(cfg, x).mapping for x in ("off", "show", "assist"))] == [
        (False, False), (True, False), (True, True),
    ]
    modes = [with_map_shown(base, x).mapping for x in (None, "off", "assist")]
    assert [(m.enabled, m.assist) for m in modes] == [(True, False), (False, False), (True, True)]
    assist = with_map_mode(base, "assist")
    assert with_map_shown(assist) is assist  # a config that uses the map keeps its own mode
    show = TrackMapper(with_map_mode(cfg, "show"), synchronous=True)
    world = World(cfg)
    assert all(hint is None for _, hint in _until(world, show, 1.8))
    assert show.state is MapState.LOCKED


def test_simulator_pipeline_shows_the_same_mini_map(cfg: AppConfig) -> None:
    from autonomous_rc.core.types import FramePacket
    from autonomous_rc.perception import LaneDetector
    from autonomous_rc.pipeline import AutonomousPipeline
    from conftest import make_pink_board_frame

    packet = FramePacket(0.0, 0, make_pink_board_frame())
    images = []
    for mapper in (None, TrackMapper(cfg, synchronous=True)):
        pipeline = AutonomousPipeline(
            LaneDetector(cfg.perception), PidSpeedController(cfg.control), OverlayRenderer(cfg.overlay), mapper
        )
        images.append(pipeline.step(packet, fps=25.0).overlay_image)
    h, w = images[0].shape[:2]
    changed = np.argwhere(np.any(images[0] != images[1], axis=2))
    assert len(changed) > 500
    assert changed[:, 1].min() > 0.7 * w and changed[:, 0].max() < 0.6 * h


class TrueEyes:
    """Stands in for VisualOdometry: reports how the car of the test world really moved."""

    def __init__(self, world: World) -> None:
        self._world = world
        self.reset()

    def reset(self) -> None:
        self._last = self._world.pose.copy(), self._world.driven

    def step(self, _image: np.ndarray) -> VisualMotion:
        (pose, driven), (now, total) = self._last, (self._world.pose.copy(), self._world.driven)
        self._last = now, total
        return VisualMotion(yaw=float(pose[2] - now[2]), forward=total - driven)


def test_motion_seen_in_the_pictures_beats_a_wrong_car_model(cfg: AppConfig) -> None:
    """The car drives at 70 % of the modelled speed; only the pictures can know that in the first lap."""
    closing = []
    for eyes in (False, True):
        world = World(cfg, speed_factor=0.7)
        mapper = TrackMapper(cfg, synchronous=True)
        if eyes:
            mapper._eyes = TrueEyes(world)  # type: ignore[assignment]
        image = np.zeros((2, 2, 3), np.uint8)
        while world.laps < 1.6:
            mapper.update(world.lane(), world.time, SIZE, image)
            command = world.command()
            mapper.note_sent(command)
            world.drive(command)
        assert mapper.report()["closure_pos_cm"] is not None or not eyes
        closing.append(mapper.report())
        if eyes:
            assert mapper.state is MapState.LOCKED and mapper.assist_allowed
            assert max(map(abs, world.map_error(mapper))) < 0.02
            assert mapper.road is not None and mapper.road.length == pytest.approx(world.length, rel=0.04)
    assert closing[1]["closure_pos_cm"] < 4.0 and abs(closing[1]["closure_scale"] - 1.0) < 0.03


def test_visual_odometry_is_built_from_the_config(cfg: AppConfig) -> None:
    assert TrackMapper(cfg)._eyes is None  # older configs compute the motion from the commands
    assert TrackMapper(cfg, replace(cfg.mapping, visual_odometry=True))._eyes is not None


def test_borders_are_projected_through_the_barrel_lens() -> None:
    lens, height = Lens(0.51, 0.532, 0.4), 0.039
    ahead, right = np.linspace(0.10, 0.18, 12), np.full(12, 0.06)
    pixels = lens.pixels(right / ahead, height / ahead, 1280, 720)
    view = project_border([tuple(p) for p in pixels], (1280, 720), 0.51, 0.532, height, 0.5, 0.4)
    assert view.xy[:, 1] == pytest.approx(np.full(len(view), -0.06), abs=1e-3)
    assert view.xy[:, 0] == pytest.approx(ahead[2:-2], abs=2e-3)
