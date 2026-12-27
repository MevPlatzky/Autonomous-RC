"""City scenarios in the simulator: things that stand, walk or drive, and a judge that watches the car."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from autonomous_rc.behavior.types import Meaning, Sighting
from autonomous_rc.config import AppConfig, SimulationConfig
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception.types import LaneEstimate
from autonomous_rc.simulation import props
from autonomous_rc.simulation.backend import SimulatorBackend
from autonomous_rc.simulation.renderer import Sprite
from autonomous_rc.simulation.tracks import TrackWorld

SCENARIO_FILE = Path("scenarios/city.yaml")
_SIGNS = ("stop", "speed_limit", "end_limit", "warning", "parking")
# width and height in metres when the scenario does not say
_SIZES = {"obstacle": (0.03, 0.04), "person": (0.03, 0.075), "car": (0.045, 0.031), "light": (0.07, 0.14)}
_SIGN_SIZE = (0.035, 0.07)  # a 3.5 cm face on a pole
_BODY_FRONT_M, _BODY_BACK_M, _BODY_WIDTH_M = 0.055, -0.018, 0.04  # the 7.3 cm body, from the rear axle


@dataclass(frozen=True)
class Actor:
    """One thing of a scenario; see scenarios/city.yaml for the meaning of the fields."""

    kind: str
    at: float
    side: float
    to: float | None = None
    speed: float = 0.0
    when_near: float = 0.6
    stops_after: float = math.inf
    appears_near: float = math.inf  # not there until the front bumper is this close
    red: float = 5.0
    green: float = 5.0
    value: float | None = None
    width: float = 0.0
    height: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in _SIZES and self.kind not in _SIGNS:
            raise ValueError(f"Unknown kind '{self.kind}'. Available: {', '.join([*_SIZES, *_SIGNS])}")
        if self.kind == "speed_limit" and not self.value:
            raise ValueError("A speed_limit needs a value")
        width, height = _SIZES.get(self.kind, _SIGN_SIZE)
        object.__setattr__(self, "width", self.width or width)
        object.__setattr__(self, "height", self.height or height)


@dataclass(frozen=True)
class Scenario:
    name: str
    actors: tuple[Actor, ...]
    must_reach_m: float = 0.0
    min_stops: int = 0
    may_stop: bool = False  # stopping without min_stops is no mistake


def load_scenarios(path: str | Path = SCENARIO_FILE) -> dict[str, Scenario]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"'{path}' must map scenario names to scenarios")
    out = {}
    for name, block in raw.items():
        try:
            expect: dict[str, Any] = block.get("expect") or {}
            actors = tuple(Actor(**thing) for thing in block.get("things") or [])
            out[name] = Scenario(name, actors, float(expect.get("pass", 0.0)), int(expect.get("stops", 0)), bool(expect.get("may_stop", False)))
        except (TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"Scenario '{name}' in '{path}': {error}") from error
    return out


@dataclass(frozen=True)
class SensorModel:
    """How badly the simulated object detector sees."""

    range_m: float = 0.60
    half_angle_deg: float = 50.0
    distance_error: float = 0.08  # share of the distance, one standard deviation
    offset_error_m: float = 0.006
    miss_rate: float = 0.15
    delay_frames: int = 3  # pictures between taking one and having its result
    false_rate: float = 0.0  # share of pictures with an obstacle that does not exist


@dataclass
class CityReport:
    scenario: str
    passed: bool
    reached_m: float
    stops: int
    problems: list[str]
    seconds_standing: float
    min_gap_cm: float | None  # smallest distance between the car and anything solid
    stop_gaps_cm: list[float] = field(default_factory=list)  # front bumper to the thing it stopped for
    max_side_cm: float = 0.0


class CityBackend(SimulatorBackend):
    """The simulator with a scenario. It is also the object sensor of the run (ObjectSensor.look)."""

    def __init__(self, config: AppConfig, track: TrackWorld, scenario: Scenario, *, sim_cfg: SimulationConfig | None = None,
                 sensor: SensorModel = SensorModel(), seed: int = 0, randomize: bool = False) -> None:
        super().__init__(config, sim_cfg=sim_cfg, seed=seed, randomize=randomize, track=track)
        self._scenario, self._sensor = scenario, sensor

    def open(self) -> None:
        super().open()
        self._sense_rng = np.random.default_rng(self._seed + 1000)
        n = len(self._scenario.actors)
        self._along = [a.at for a in self._scenario.actors]
        self._side = [a.side for a in self._scenario.actors]
        self._walking = [False] * n
        self._there = [math.isinf(a.appears_near) for a in self._scenario.actors]
        self._results: deque[list[Sighting]] = deque()
        self._problems: list[str] = []
        self._touching: set[int] = set()
        self._stop_done: dict[int, bool] = {}
        self._last_front = self._front_m()
        self._standing = False
        self._moved = False
        self._stops, self._standing_s = 0, 0.0
        self._gaps: list[float] = []
        self._min_gap = math.inf

    # ------------------------------------------------------------------ world

    def _way_m(self, forward_m: float) -> float:
        """Way along the route from the start to a point this far before the rear axle."""
        return self._total_progress_m + forward_m - 0.5 * self._sim.camera_forward_m

    def _front_m(self) -> float:
        return self._way_m(_BODY_FRONT_M)

    def _is_green(self, actor: Actor) -> bool:
        return self._sim_time_s % max(actor.red + actor.green, 1e-3) >= actor.red

    def _pose(self, k: int) -> tuple[float, float, float]:
        """World position of an actor and the direction of the road there."""
        t = self._track
        i = int(np.argmin(np.abs(t.s_m - self._along[k] % t.length_m)))
        x, y = t.centerline_xy[i]
        nx, ny = t.left_normals_xy[i]
        tx, ty = t.tangents_xy[i]
        return float(x - self._side[k] * nx), float(y - self._side[k] * ny), math.atan2(ty, tx)

    def _record_metrics(self) -> bool:
        over = super()._record_metrics()
        for k, a in enumerate(self._scenario.actors):
            if self._front_m() - self._along[k] > 0.5 * self._track.length_m:  # met again in the next lap
                self._along[k] += self._track.length_m
                self._stop_done.pop(k, None)
                self._touching.discard(k)
            self._there[k] |= 0.0 < self._along[k] - self._front_m() < a.appears_near
            if a.kind == "person" and a.to is not None:
                self._walking[k] |= self._along[k] - self._front_m() < a.when_near
                if self._walking[k]:
                    step = a.speed * self._dt
                    self._side[k] += max(-step, min(step, a.to - self._side[k]))
            elif a.kind == "car" and self._sim_time_s < a.stops_after:
                self._along[k] += a.speed * self._dt
        self._judge()
        return over

    def _judge(self) -> None:
        front, st = self._front_m(), self._physics.state
        standing = abs(st.speed_mps) < 0.01
        self._moved |= not standing
        if standing and self._moved:
            self._standing_s += self._dt
        if standing and not self._standing and self._moved:
            self._stops += 1
            ahead = [self._along[k] - front for k in range(len(self._along)) if self._along[k] > front]
            if ahead:
                self._gaps.append(100.0 * min(ahead))
        self._standing = standing
        cos, sin = math.cos(st.yaw_rad), math.sin(st.yaw_rad)
        for k, a in enumerate(self._scenario.actors):
            crossed = self._last_front < self._along[k] <= front
            if a.kind == "stop":
                if standing and 0.0 < self._along[k] - front < 0.20:
                    self._stop_done[k] = True
                if crossed and not self._stop_done.get(k):
                    self._problems.append("drove past a stop sign")
            elif a.kind == "light":
                line = self._along[k] - 0.10  # its stop line, see BehaviorConfig.light_gap_m
                if self._last_front < line <= front and not self._is_green(a):
                    self._problems.append("ran a red light")
            elif a.kind in ("obstacle", "person", "car") and self._there[k]:
                x, y, road = self._pose(k)
                thick = min(0.5 * a.width, 0.015)
                gap = math.inf
                for t in np.linspace(thick - 0.5 * a.width, 0.5 * a.width - thick, 7):  # across the road
                    dx, dy = x - t * math.sin(road) - st.x_m, y + t * math.cos(road) - st.y_m
                    along, across = dx * cos + dy * sin, -dx * sin + dy * cos
                    outside = max(_BODY_BACK_M - along, along - _BODY_FRONT_M, 0.0), max(abs(across) - 0.5 * _BODY_WIDTH_M, 0.0)
                    gap = min(gap, math.hypot(*outside) - thick)
                self._min_gap = min(self._min_gap, gap)
                if gap < 0.0 and k not in self._touching:
                    self._touching.add(k)
                    self._problems.append(f"hit a {a.kind}")
        self._last_front = front

    def _sprites(self) -> Sequence[Sprite]:
        out = []
        for k, a in enumerate(self._scenario.actors):
            if not self._there[k]:
                continue
            x, y, road = self._pose(k)
            facing: float | None = road + math.pi  # towards the coming car
            if a.kind == "person":
                image, facing = props.person(), None
            elif a.kind == "obstacle":
                image, facing = props.box(), None
            elif a.kind == "car":
                image = props.car_back()
            elif a.kind == "light":
                image = props.light(self._is_green(a))
            else:
                image = _pole(a.kind, int(a.value or 0))
            out.append(Sprite(x, y, a.width, a.height, image, facing_rad=facing))
        return out

    # ----------------------------------------------------------------- sensor

    def look(self, packet: FramePacket, lane: LaneEstimate) -> Sequence[Sighting]:
        """What an object detector of this quality would report; it uses the true positions, not the picture."""
        m, rng, st = self._sensor, self._sense_rng, self._physics.state
        cam_x, cam_y = self._ahead(self._sim.camera_forward_m)
        cos, sin = math.cos(st.yaw_rad), math.sin(st.yaw_rad)
        now = []
        for k, a in enumerate(self._scenario.actors):
            if not self._there[k]:
                continue
            x, y, _ = self._pose(k)
            forward, left = (x - cam_x) * cos + (y - cam_y) * sin, -(x - cam_x) * sin + (y - cam_y) * cos
            away = math.hypot(forward, left)
            if forward <= 0.02 or away > m.range_m or abs(math.degrees(math.atan2(left, forward))) > m.half_angle_deg:
                continue
            if rng.random() < m.miss_rate:
                continue
            meaning = Meaning.GREEN_LIGHT if a.kind == "light" and self._is_green(a) else Meaning.RED_LIGHT if a.kind == "light" else Meaning(a.kind)
            along = self._along[k] - self._way_m(self._sim.camera_forward_m)
            now.append(Sighting(meaning, along * (1.0 + rng.normal(0.0, m.distance_error)), self._side[k] + rng.normal(0.0, m.offset_error_m),
                                packet.timestamp, a.width, a.value))
        if rng.random() < m.false_rate:
            now.append(Sighting(Meaning.OBSTACLE, rng.uniform(0.1, m.range_m), rng.uniform(-0.1, 0.1), packet.timestamp, 0.03))
        self._results.append(now)
        return self._results.popleft() if len(self._results) > m.delay_frames else ()

    def city_report(self) -> CityReport:
        s, problems = self._scenario, list(self._problems)
        if self._off_track_events:
            problems.append(f"left the road {self._off_track_events} times")
        if self._total_progress_m < s.must_reach_m:
            problems.append(f"reached only {self._total_progress_m:.2f} of {s.must_reach_m:.2f} m")
        if self._stops < s.min_stops:
            problems.append(f"stopped {self._stops} times instead of {s.min_stops}")
        if s.min_stops == 0 and self._stops and not s.may_stop:
            problems.append(f"stopped {self._stops} times without a reason")
        return CityReport(s.name, not problems, round(self._total_progress_m, 2), self._stops, problems, round(self._standing_s, 1),
                          round(100.0 * self._min_gap, 1) if math.isfinite(self._min_gap) else None,
                          [round(g, 1) for g in self._gaps], round(100.0 * self._max_cte_m, 1))


def _pole(kind: str, value: int) -> np.ndarray:
    key = (kind, value)
    if key not in _POLES:
        _POLES[key] = props.on_pole(props.sign_face(kind, value))
    return _POLES[key]


_POLES: dict[tuple[str, int], np.ndarray] = {}
