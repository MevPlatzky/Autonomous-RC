"""Learns the track during the first lap and gives the controller a racing-line hint afterwards.

Blindfold rule: everything here comes from the camera, the commands sent, and time. Nothing is
loaded from disk, and reset() forgets all of it.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
import logging
import math
import threading
from typing import Any

import numpy as np

from autonomous_rc.config import AppConfig, MappingConfig
from autonomous_rc.control.car_model import CarModel, CarParams, Motion
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.mapping.geometry import (
    LineSet,
    apply_transform,
    compose,
    match_view,
    project_border,
    rotation,
)
from autonomous_rc.mapping.planner import RacingPlan, plan_line
from autonomous_rc.mapping.road_map import (
    ClosedLap,
    KeyFrame,
    RoadMap,
    border_lines,
    build_road,
    close_loop,
    find_closure,
    refine_road,
)
from autonomous_rc.mapping.lap_counter import LapCounter
from autonomous_rc.mapping.visual_odometry import Lens, VisualMotion, VisualOdometry, working_picture
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus

LOG = logging.getLogger(__name__)

_KEYFRAME_M = 0.01
_RECENT_VIEWS = 30  # views that a new picture is compared with while the map is not closed
_REBUILD_M = 0.06  # driven distance between two background map updates
_MATCH_GATE_M = 0.02
_LEARN_SIGMA_M, _MATCH_SIGMA_M = 0.008, 0.004  # border noise while learning / on the closed map
_VIEW_POINTS = 40
# Odometry error per metre forward / left and per radian of yaw. The measured car model turns very
# accurately: on the real run live_20261225_134643 trusting the views more lost 59 degrees per lap.
_LEARN_NOISE, _LEARN_FLOOR = (0.20, 0.05, 0.05), (1e-3, 1e-3, 0.005)
# On the closed map the views are compared with a fixed reference, so there they may correct more,
# which is what follows a car that suddenly drives faster or slower than in the first lap.
_STEP_NOISE, _STEP_FLOOR = (0.40, 0.10, 0.30), (1e-3, 1e-3, 0.04)
# Motion measured in the pictures does not drift when the car speeds up or slips.
_SEEN_NOISE, _SEEN_FLOOR = (0.15, 0.08, 0.08), (1e-3, 1e-3, 0.01)
_TRIM_DISTANCE_M = 0.8  # driven distance over which the steering trim is averaged
_MAX_TRIM = 12.0  # wheel percent
_WINDOW_BEHIND_M, _WINDOW_AHEAD_M = 0.05, 0.30  # part of the map compared with one picture
_MIN_INLIERS = 0.5
_MAX_RMS_M = 0.009
_MAX_JUMP_M, _MAX_JUMP_RAD = 0.02, math.radians(12.0)
_BAD_FRAMES, _BAD_WINDOW = 4, 6  # this many contradictions in the last frames drop the map
_BLIND_M = 0.15  # driving farther than this without seeing a border also drops it
_RELOCK_M = 0.08  # consistent driving needed before the map is trusted again
_RELOCK_ONCE_M = 0.02  # the same after a single contradicting picture
_TRUST_M = 0.06  # driven distance over which the influence of the map fades in
_BLIND_TRUST_M = 0.10  # and out again while no border is in view
_SCALE_DISTANCE_M = 0.5  # driven distance over which the real speed is averaged
_MIN_SCALE, _MAX_SCALE = 0.5, 1.5  # drag makes a weak battery cost far more speed than voltage
_MAX_GAP_S = 0.6  # longer pauses between two pictures break the odometry
_MIN_CLEAN_SHARE = 0.3  # a lap with fewer clean views than this teaches nothing
_SEARCH_M = 0.25  # lost for longer than this: search the whole lap for the current view
_MAX_POLYLINE = 160


class MapState(str, Enum):
    """What the map is doing now; it advises the driving only in LOCKED."""

    LEARNING = "LEARNING"
    LOCKED = "LOCKED"
    RELOCKING = "RELOCKING"


@dataclass(frozen=True)
class MapHint:
    """Feedforward for the controller; what the current picture asks for stays the reference."""

    steer: float  # bounded wheel percent toward the side of the racing line ahead, > 0 right
    speed_limit: float  # planned throttle, percent: the map may slow the car down, never speed it up
    brake_share: float  # [0, 1] how much of that slowdown to apply
    weight: float  # [0, 1] trust in the map; 0 as soon as the camera contradicts it
    line_offset_m: float  # racing line relative to the lane centre here, > 0 left


@dataclass(frozen=True)
class _LockedTrack:
    road: RoadMap
    plan: RacingPlan
    borders: LineSet
    border_s: np.ndarray
    corridor: tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class _LapResult:
    """What the background worker found: the closed track and how to move the live pose onto it."""

    track: _LockedTrack
    lap: ClosedLap


@dataclass(frozen=True)
class ClosureQuality:
    """How far the first lap missed its own start before the error was spread over the map."""

    timestamp: float  # clock of the pictures, the moment the map was LOCKED
    angle_deg: float  # > 0: the odometry has to turn farther left
    pos_cm: float
    scale: float
    steer_center: float  # wheel percent, as learned during that lap
    problems: tuple[str, ...]  # limits that were exceeded; empty: the map may assist


@dataclass(frozen=True)
class _JobResult:
    draft: RoadMap | None = None
    lap: _LapResult | None = None
    refined: _LockedTrack | None = None


class TrackMapper:
    """Call update() after detection and before the controller, and note_sent() after sending."""

    def __init__(
        self, config: AppConfig, mapping: MappingConfig | None = None, *, synchronous: bool = False
    ) -> None:
        self._cfg = mapping if mapping is not None else config.mapping
        self._horizon = self._cfg.horizon_ratio or config.perception.horizon_ratio
        self._focal = self._cfg.focal_ratio or config.perception.focal_ratio
        self._camera_height = self._cfg.camera_height_m or config.simulation.camera_height_m
        self._params = self._car_params(config, self._cfg)
        self._lever = config.simulation.camera_forward_m
        self._eyes: VisualOdometry | None = None
        if self._cfg.visual_odometry:
            lens = Lens(self._horizon, self._focal, self._cfg.barrel_k1)
            scales = self._cfg.visual_yaw_scale, self._cfg.visual_forward_scale
            self._eyes = VisualOdometry(lens, self._camera_height, self._lever, *scales)
        # The simulated car is the measured car, so its steering centre is the one place to calibrate.
        center = config.simulation.steer_center_error_pct
        self._initial_trim = max(-_MAX_TRIM, min(_MAX_TRIM, center))
        self._lap_counter = LapCounter()
        self._synchronous = synchronous
        self._lock = threading.Lock()  # guards the snapshot fields and the worker result
        self._worker: threading.Thread | None = None
        self._generation = 0
        self.reset()

    @staticmethod
    def _car_params(config: AppConfig, cfg: MappingConfig) -> CarParams:
        params = CarParams.from_control(config.control)
        if cfg.use_measured_car and config.control.delay_comp > 0.0:
            return params
        return replace(
            params,
            speed_mps=cfg.speed_mps,
            speed_curve=(),
            static_drag_mps=0.0,
            steer_drag_mps=0.0,
            curvature_left=math.tan(math.radians(cfg.left_max_steer_deg)) / cfg.wheelbase_m,
            curvature_right=math.tan(math.radians(cfg.right_max_steer_deg)) / cfg.wheelbase_m,
        )

    # --- Public API -----------------------------------------------------------------------

    @property
    def state(self) -> MapState:
        return self._state

    @property
    def laps(self) -> int:
        return len(self._lap_times)

    @property
    def pose(self) -> np.ndarray:
        """Current pose in the map frame: x forward, y left of the start pose, yaw counter-clockwise."""
        return self._pose.copy()

    @property
    def road(self) -> RoadMap | None:
        return self._track.road if self._track is not None else self._draft

    def reset(self) -> None:
        """Forget everything (called on START)."""
        with self._lock:
            self._generation += 1  # a result of a running background job becomes worthless
            self._result: _JobResult | None = None
        self._busy = False
        self._state = MapState.LEARNING
        self._car = CarModel(self._params)
        self._car.trim = self._initial_trim  # _learn_trim() continues from here
        if self._eyes is not None:
            self._eyes.reset()
        self._lap_counter.reset()
        self._closure: ClosureQuality | None = None
        self._pose = np.zeros(3)
        self._covariance = np.diag([1e-6, 1e-6, 1e-6])
        self._scale = 1.0
        self._travel = 0.0
        self._last_time: float | None = None
        self._start_time = 0.0
        self._noted = False
        self._frames: list[KeyFrame] = []
        self._clean: list[KeyFrame] = []  # trustworthy views of the running lap
        self._lap_views = 0
        self._recent: deque[LineSet] = deque(maxlen=_RECENT_VIEWS)
        self._built_at = 0.0
        self._draft: RoadMap | None = None
        self._track: _LockedTrack | None = None
        self._progress = 0.0  # metres along the lane since START, unwrapped over laps
        self._lap_start = 0.0
        self._lap_times: list[float] = []
        self._lap_confirmed = True
        self._bad: deque[bool] = deque(maxlen=_BAD_WINDOW)
        self._blind_m = 0.0
        self._consistent_m = 0.0
        self._relock_m = _RELOCK_M
        self._trust = 0.0
        self._lost_m = 0.0
        self._refinements = 0
        self._revision = 0
        self._geometry: dict[str, Any] = _empty_geometry()
        self._publish()

    def note_sent(self, command: ControlCommand) -> None:
        """Remember what was really sent for the picture of the last update()."""
        if self._last_time is None:
            return
        if self._noted:
            self._car.amend_last(command.wheel, command.speed)
        else:
            self._car.note(self._last_time, command.wheel, command.speed)
        self._noted = True

    def update(
        self,
        lane: LaneEstimate,
        timestamp: float,
        frame_size: tuple[int, int],
        image: np.ndarray | None = None,
    ) -> MapHint | None:
        """Process one picture; frame_size is (width, height). Returns a hint only while LOCKED.

        With mapping.visual_odometry the `image` tells how the car moved; without it the commands do.
        """
        if self._last_time is not None and timestamp - self._last_time > _MAX_GAP_S:
            self._interrupt()
        if self._last_time is None:
            self._start_time = self._lap_start = timestamp
        self._last_time, self._noted = timestamp, False
        self._collect(timestamp)
        before = self._pose[2]
        seen = self._eyes.step(image) if self._eyes is not None and image is not None else VisualMotion()
        distance, motion_covariance, modelled_turn = self._move(timestamp, seen)
        if self._eyes is not None and image is not None:
            self._lap_counter.update(working_picture(image), self._pose[2] - before, timestamp)
        placed = self._pose[2]
        view = self._view(lane, frame_size)
        if self._track is None:
            if lane.status is not TrackingStatus.TRACKING:
                view = LineSet.empty()  # the map is built from clean views only
            self._learn(view, timestamp, distance, motion_covariance)
        else:
            self._localize(self._track, lane, view, timestamp, distance, motion_covariance)
        # A corrected position error on the map is not a turn, so count only what matching changes little.
        turned = self._pose[2] - before
        if distance > 0.0 and abs(self._pose[2] - placed) < _MAX_JUMP_RAD:
            self._learn_trim(turned, modelled_turn)
        trusted = self._state is MapState.LOCKED and self._trust > 0.0 and lane.status is TrackingStatus.TRACKING
        hint = self._hint(self._track, timestamp) if self._track is not None and trusted else None
        self._publish()
        return hint if self._cfg.assist and self.assist_allowed else None

    @property
    def steers(self) -> bool:
        """False: update() never returns a hint, so it may run after the command was sent."""
        return self._cfg.assist

    @property
    def assist_allowed(self) -> bool:
        """False until a lap was closed with a small enough error."""
        return self._closure is not None and not self._closure.problems

    def report(self) -> dict[str, Any]:
        """Quality of the map for run_meta.json. closure_time_s is on the clock of the pictures."""
        closure = self._closure
        blocked = list(closure.problems) if closure is not None else ["no loop closure"]
        # Afterwards the value jumps by several percent whenever the map corrects the position.
        learned = closure.steer_center if closure is not None else self._car.trim
        return {
            "mode": "assist" if self._cfg.assist else "show",
            "closure_time_s": round(closure.timestamp, 3) if closure is not None else None,
            "closure_angle_deg": round(closure.angle_deg, 1) if closure is not None else None,
            "closure_pos_cm": round(closure.pos_cm, 1) if closure is not None else None,
            "closure_scale": round(closure.scale, 3) if closure is not None else None,
            "initial_steer_center": round(self._initial_trim, 2),  # wheel percent, like the config
            "learned_steer_center": round(learned, 2),
            "assist_allowed": self.assist_allowed,
            "assist_blocked_by": blocked,
        }

    def _interrupt(self) -> None:
        """The video stood still, so the distance driven meanwhile is unknown."""
        if self._track is None:
            self.reset()
            return
        if self._eyes is not None:
            self._eyes.reset()
        self._state = MapState.RELOCKING
        self._trust = self._consistent_m = self._lost_m = 0.0
        self._relock_m = _RELOCK_M
        self._covariance = np.diag([0.05**2, 0.05**2, 0.2**2])

    def snapshot(self) -> dict[str, Any]:
        """State for the UI. Geometry lists are shared, so treat the result as read-only."""
        with self._lock:
            return {**self._status, **self._geometry}

    # --- Odometry -------------------------------------------------------------------------

    def _move(self, timestamp: float, seen: VisualMotion) -> tuple[float, np.ndarray, float]:
        """Advance the pose to the moment the picture shows; returns distance, covariance, modelled yaw."""
        motion: Motion = self._car.catch_up(timestamp)
        modelled_turn = -motion.yaw
        if seen.yaw is not None or seen.forward is not None:
            yaw = motion.yaw if seen.yaw is None else seen.yaw
            length = motion.distance if seen.forward is None else seen.forward
            motion = Motion(yaw, length * math.cos(0.5 * yaw), length * math.sin(0.5 * yaw), length)
        if self._lever:  # the pose is that of the camera, which swings sideways in front of the axle
            forward = motion.forward - self._lever * (1.0 - math.cos(motion.yaw))
            motion = motion._replace(forward=forward, right=motion.right + self._lever * math.sin(motion.yaw))
        scale = self._scale
        step = np.array([scale * motion.forward, -scale * motion.right, -motion.yaw])
        moving = motion.distance > 0.0
        share, floor = _STEP_NOISE, _STEP_FLOOR
        if self._track is None:
            share, floor = _LEARN_NOISE, _LEARN_FLOOR
        elif seen.forward is not None:
            share, floor = _SEEN_NOISE, _SEEN_FLOOR
        noise = np.array(share) * [scale * motion.distance, scale * motion.distance, abs(motion.yaw)]
        noise += np.array(floor) if moving else 1e-5
        covariance = np.diag(noise**2)
        turn = np.eye(3)
        turn[:2, :2] = rotation(self._pose[2])
        self._pose = compose(self._pose, float(step[0]), float(step[1]), float(step[2]))
        distance = math.hypot(step[0], step[1])
        self._travel += distance
        return distance, turn @ covariance @ turn.T, modelled_turn

    def _learn_trim(self, turned: float, modelled: float) -> None:
        """Learn which wheel value drives straight: servo trim differs from car to car."""
        params = self._params
        full = params.curvature_right if self._car.steer > 0.0 else params.curvature_left
        excess = modelled - turned  # > 0: the car turned farther right than the model
        trim = self._car.trim - 50.0 * excess / (full * _TRIM_DISTANCE_M)
        self._car.trim = max(-_MAX_TRIM, min(_MAX_TRIM, trim))

    def _view(self, lane: LaneEstimate, frame_size: tuple[int, int]) -> LineSet:
        """Detected borders on the ground, in the car frame."""
        view = LineSet.join(
            [
                project_border(
                    border,
                    frame_size,
                    self._horizon,
                    self._focal,
                    self._camera_height,
                    self._cfg.max_range_m,
                    self._cfg.barrel_k1,
                )
                for border in (lane.left_border_points, lane.right_border_points)
            ]
        )
        stride = max(1, math.ceil(len(view) / _VIEW_POINTS))
        return view.take(np.arange(0, len(view), stride))

    # --- First lap ------------------------------------------------------------------------

    def _learn(self, view: LineSet, timestamp: float, distance: float, covariance: np.ndarray) -> None:
        if distance > 0.0 and self._recent:
            target = LineSet.join(list(self._recent))
            match = match_view(view, target, self._pose, covariance, gate_m=_MATCH_GATE_M, sigma_m=_LEARN_SIGMA_M)
            if match.inlier_ratio >= _MIN_INLIERS:
                self._pose = match.pose
        self._progress = self._travel
        if self._frames and self._travel - self._frames[-1].s < _KEYFRAME_M:
            return
        self._frames.append(KeyFrame(timestamp, self._travel, self._pose.copy(), view))
        if len(view):
            self._recent.append(view.moved(self._pose))
        if self._travel - self._built_at >= _REBUILD_M and not self._busy:
            self._built_at = self._travel
            frames = list(self._frames)
            self._run(lambda: self._build(frames))

    def _build(self, frames: list[KeyFrame]) -> _JobResult:
        """Background: rebuild the road so far and look for the end of the first lap."""
        cfg = self._cfg
        draft = build_road(frames, cfg.bin_m, closed=False, max_range_m=cfg.max_range_m)
        if draft is None or draft.length < cfg.min_lap_m:
            return _JobResult(draft)
        closure = find_closure(draft, frames, cfg.min_lap_m)
        if closure is None:
            return _JobResult(draft)
        lap = close_loop(frames, closure)
        road = build_road(lap.frames, cfg.bin_m, closed=True, max_range_m=cfg.max_range_m)
        if road is None:
            return _JobResult(draft)
        return _JobResult(draft, _LapResult(self._plan(road), lap))

    def _judge(self, lap: ClosedLap, timestamp: float) -> ClosureQuality:
        """Compare the closing error with the limits. The error is spread, not repaired, so a large one
        leaves a map that looks closed but has the wrong shape."""
        cfg = self._cfg
        angle, pos, scale = math.degrees(lap.yaw_gap), 100.0 * lap.position_gap_m, lap.raw_scale
        problems = []
        if abs(angle) > cfg.max_closure_angle_deg:
            problems.append(f"angle {abs(angle):.1f} deg > {cfg.max_closure_angle_deg:g} deg")
        if pos > cfg.max_closure_pos_cm:
            problems.append(f"position {pos:.1f} cm > {cfg.max_closure_pos_cm:g} cm")
        if abs(scale - 1.0) > cfg.max_closure_scale_error:
            problems.append(f"scale {scale:.3f} outside 1 +/- {cfg.max_closure_scale_error:g}")
        found = f"angle {angle:+.1f} deg, position {pos:.1f} cm, scale {scale:.3f}"
        if problems:
            LOG.warning("track map closed (%s) but is only shown: %s", found, "; ".join(problems))
        else:
            LOG.info("track map closed (%s)", found)
        return ClosureQuality(timestamp, angle, pos, scale, self._car.trim, tuple(problems))

    def _plan(self, road: RoadMap) -> _LockedTrack:
        cfg = self._cfg
        return _LockedTrack(
            road=road,
            plan=plan_line(road, self._params, cfg),
            borders=border_lines(road),
            border_s=np.concatenate([road.s[~road.left_inferred], road.s[~road.right_inferred]]),
            corridor=road.usable(0.5 * cfg.car_width_m + cfg.safety_margin_m),
        )

    def _run(self, job: Callable[[], _JobResult]) -> None:
        generation = self._generation

        def work() -> None:
            try:
                result = job()
            except (ValueError, IndexError, np.linalg.LinAlgError):
                result = _JobResult()  # degenerate geometry: keep what is known
            with self._lock:
                if generation == self._generation:
                    self._result = result

        self._busy = True
        if self._synchronous:
            work()
        else:
            self._worker = threading.Thread(target=work, name="track-mapper", daemon=True)
            self._worker.start()

    def _collect(self, timestamp: float) -> None:
        """Take over a finished background result."""
        with self._lock:
            result, self._result = self._result, None
        if result is None:
            return
        self._busy = False
        if result.refined is not None:
            self._adopt(result.refined)
            return
        draft, closed = result.draft, result.lap
        if draft is not None:
            self._draft = draft
        if closed is None:
            if draft is not None:
                self._set_geometry(draft, None)
            return
        lap = closed.lap
        self._closure = self._judge(lap, timestamp)
        self._pose = apply_transform(lap.transform, self._pose)
        self._scale = min(_MAX_SCALE, max(_MIN_SCALE, lap.scale))
        self._covariance = np.diag([0.01**2, 0.01**2, 0.05**2])
        # The start line was passed before the lap was recognised: look its time up.
        s = [f.s for f in self._frames]
        passed = float(np.interp(lap.end_s, s, [f.time for f in self._frames]))
        self._lap_times.append(passed - self._lap_start)
        self._lap_start = passed
        self._track = closed.track
        self._progress = closed.track.road.length + self._locate(closed.track.road, None)[0]
        self._state = MapState.LOCKED
        self._frames = []
        self._recent.clear()
        self._set_geometry(closed.track.road, closed.track)

    # --- Following laps -------------------------------------------------------------------

    def _adopt(self, track: _LockedTrack) -> None:
        """Switch to the refined map; only the length of the lap changes a little."""
        laps = math.floor(self._progress / self._track.road.length) if self._track is not None else 1
        self._track = track
        here = self._locate(track.road, None)[0]
        self._progress = laps * track.road.length + here
        self._refinements += 1
        self._set_geometry(track.road, track)

    def _remember(self, timestamp: float, view: LineSet, clean: bool) -> None:
        """Collect the views of this lap that may correct the map at the end of it."""
        if self._clean and self._travel - self._clean[-1].s < _KEYFRAME_M:
            return
        self._lap_views += 1
        if clean:
            self._clean.append(KeyFrame(timestamp, self._travel, self._pose.copy(), view))

    def _reinforce(self, road: RoadMap) -> None:
        frames, views = self._clean, self._lap_views
        self._clean, self._lap_views = [], 0
        if self._busy or len(frames) < max(5, _MIN_CLEAN_SHARE * views):
            return
        self._run(lambda: _JobResult(refined=self._plan(refine_road(road, frames, self._cfg.max_range_m))))

    def _locate(self, road: RoadMap, near_s: float | None) -> tuple[float, float]:
        """(s, metres left of the lane centre) of the pose, searched near `near_s` if given."""
        delta = self._pose[:2] - road.center
        dist2 = np.einsum("ij,ij->i", delta, delta)
        if near_s is not None:
            away = np.abs((road.s - near_s + 0.5 * road.length) % road.length - 0.5 * road.length)
            dist2 = np.where(away < 0.20, dist2, np.inf)
        i = int(np.argmin(dist2))
        normal = road.normal[i]
        along = float(delta[i, 0] * normal[1] - delta[i, 1] * normal[0])
        return float(road.s[i]) + along, float(delta[i] @ normal)

    def _localize(
        self,
        track: _LockedTrack,
        lane: LaneEstimate,
        view: LineSet,
        timestamp: float,
        distance: float,
        motion_covariance: np.ndarray,
    ) -> None:
        road = track.road
        here = self._progress % road.length
        ahead = (track.border_s - here + _WINDOW_BEHIND_M) % road.length
        target = track.borders.take(np.flatnonzero(ahead < _WINDOW_BEHIND_M + _WINDOW_AHEAD_M))
        self._covariance = self._covariance + motion_covariance
        searching = self._state is MapState.RELOCKING
        match = match_view(
            view,
            target,
            self._pose,
            self._covariance,
            gate_m=(2.0 if searching else 1.0) * _MATCH_GATE_M,
            sigma_m=_MATCH_SIGMA_M,
        )
        jump = match.pose - self._pose
        self._last_match = (match.points, match.inlier_ratio, match.rms_m, *jump)
        agrees = match.points >= 6 and match.inlier_ratio >= _MIN_INLIERS and match.rms_m <= _MAX_RMS_M
        sudden = math.hypot(jump[0], jump[1]) > _MAX_JUMP_M or abs(jump[2]) > _MAX_JUMP_RAD
        lost = lane.status is TrackingStatus.LOST
        bad = lost or sudden or (match.points >= 6 and not agrees)
        if agrees:
            if not sudden and distance > 0.0 and self._state is MapState.LOCKED:
                along = float(jump[0] * math.cos(self._pose[2]) + jump[1] * math.sin(self._pose[2]))
                scale = self._scale * (1.0 + along / _SCALE_DISTANCE_M)
                self._scale = max(_MIN_SCALE, min(_MAX_SCALE, scale))
            self._pose, self._covariance = match.pose, match.covariance
            self._blind_m = 0.0
        else:
            self._blind_m += distance
        self._bad.append(bad)
        if bad:  # the camera wins at once, not after a vote
            self._trust = 0.0
        elif agrees and self._state is MapState.LOCKED:
            self._trust = min(1.0, self._trust + distance / _TRUST_M)
        else:
            self._trust = max(0.0, self._trust - distance / _BLIND_TRUST_M)

        s, _ = self._locate(road, here)
        self._progress += (s - here + 0.5 * road.length) % road.length - 0.5 * road.length
        if self._state is MapState.LOCKED:
            if bad or self._blind_m > _BLIND_M:
                self._state = MapState.RELOCKING
                self._consistent_m = self._lost_m = 0.0
                self._relock_m = _RELOCK_ONCE_M
        else:
            self._lost_m += distance
            self._consistent_m = self._consistent_m + distance if agrees and not lost and not sudden else 0.0
            if sum(self._bad) >= _BAD_FRAMES or self._blind_m > _BLIND_M:
                self._relock_m = _RELOCK_M
            if self._consistent_m >= self._relock_m:
                self._state = MapState.LOCKED
                self._bad.clear()
            elif self._lost_m > _SEARCH_M:
                self._lost_m = 0.0
                self._search(track, view)
        settled = self._state is MapState.LOCKED and self._trust >= 1.0
        self._remember(timestamp, view, settled and agrees and lane.status is TrackingStatus.TRACKING)
        self._count_lap(road, timestamp)

    def _count_lap(self, road: RoadMap, timestamp: float) -> None:
        """Count a lap once the start line is passed and the borders confirm the place."""
        if self._state is MapState.LOCKED and self._progress >= (self.laps + 1) * road.length:
            self._lap_times.append(timestamp - self._lap_start)
            self._lap_start = timestamp
            self._reinforce(road)

    def _search(self, track: _LockedTrack, view: LineSet) -> None:
        """Lost for a while: try the current view everywhere on the lap and take a clear winner."""
        if len(view) < 12:
            return
        road = track.road
        heading = road.heading
        prior = np.diag([0.02**2, 0.02**2, 0.15**2])
        scores: list[tuple[float, float, np.ndarray]] = []
        for i in range(0, len(road.s), 3):
            guess = np.array([*road.center[i], heading[i]])
            ahead = (track.border_s - road.s[i] + _WINDOW_BEHIND_M) % road.length
            target = track.borders.take(np.flatnonzero(ahead < _WINDOW_BEHIND_M + _WINDOW_AHEAD_M))
            match = match_view(view, target, guess, prior, gate_m=0.03, sigma_m=_MATCH_SIGMA_M, iterations=2)
            scores.append((match.inlier_ratio - 40.0 * match.rms_m, float(road.s[i]), match.pose))
        best = max(scores, key=lambda item: item[0])
        apart = [
            score
            for score, s, _ in scores
            if abs((s - best[1] + 0.5 * road.length) % road.length - 0.5 * road.length) > 0.12
        ]
        if best[0] < 0.6 or (apart and max(apart) > best[0] - 0.1):
            return
        self._pose = best[2]
        self._covariance = prior
        here = self._progress % road.length
        self._progress += (best[1] - here + 0.5 * road.length) % road.length - 0.5 * road.length

    # --- Hint -----------------------------------------------------------------------------

    def _hint(self, track: _LockedTrack, timestamp: float) -> MapHint:
        """What is coming up behind the visible road: the side to lean to, and how fast to arrive.

        Only the road ahead is used, never the believed distance from the line: keeping the car in
        the lane is the job of the camera, and a second opinion on the position would fight it.
        """
        plan, cfg = track.plan, self._cfg
        pending, _, speed = self._car.pending(timestamp)
        pose = compose(self._pose, self._scale * pending.forward, -self._scale * pending.right, -pending.yaw)
        i = plan.nearest(pose[:2])
        n = len(plan.s)
        bins_per_m = n / plan.length
        lean = float(plan.offset[(i + int(round(cfg.line_lead_m * bins_per_m))) % n])
        # The throttle works with the lag of the speed, so ask now for what is needed then.
        brake = int(round((cfg.brake_lead_m + self._scale * speed * self._params.steer_tau_s) * bins_per_m))
        limit = float(np.min(plan.throttle[(i + np.arange(brake + 1)) % n]))
        steer = max(-cfg.wheel_authority, min(cfg.wheel_authority, -100.0 * cfg.line_gain * lean))
        return MapHint(
            steer=steer,
            speed_limit=limit,
            brake_share=cfg.brake_share,
            weight=self._trust,
            line_offset_m=float(plan.offset[i]),
        )

    # --- Snapshot -------------------------------------------------------------------------

    def _publish(self) -> None:
        length = self._track.road.length if self._track is not None else 0.0
        status = {
            "enabled": self._cfg.enabled,
            "assist": self._cfg.assist,
            "state": self._state.value,
            "laps": self.laps,
            "lap_times": [round(t, 2) for t in self._lap_times],
            "s": round(self._progress % length if length else self._progress, 3),
            "pose": [round(float(v), 3) for v in self._pose],
            "speed": round(self._car.speed * self._scale, 3),
            "closed": self._track is not None,
            "trust": round(self._trust, 2) if self._state is MapState.LOCKED else 0.0,
            "refinements": self._refinements,
            "passes": list(self._lap_counter.passes),  # laps seen by the camera, on the clock of the pictures
        }
        with self._lock:
            self._status = status

    def _set_geometry(self, road: RoadMap, track: _LockedTrack | None) -> None:
        room = road.usable(0.5 * self._cfg.car_width_m + self._cfg.safety_margin_m)
        stride = max(1, math.ceil(len(road.s) / _MAX_POLYLINE))
        self._revision += 1
        geometry: dict[str, Any] = {
            "rev": self._revision,
            "left": _rounded(road.left_border, stride),
            "right": _rounded(road.right_border, stride),
            "corridor_left": _rounded(road.center + room[0][:, None] * road.normal, stride),
            "corridor_right": _rounded(road.center - room[1][:, None] * road.normal, stride),
            "line": [],
        }
        if track is not None:
            rows = np.column_stack([track.plan.xy, track.plan.throttle])
            geometry["line"] = _rounded(rows, stride)
        with self._lock:
            self._geometry = geometry


def _empty_geometry() -> dict[str, Any]:
    return {"rev": 0, "left": [], "right": [], "corridor_left": [], "corridor_right": [], "line": []}


def _rounded(points: np.ndarray, stride: int) -> list[list[float]]:
    return np.round(points[::stride], 3).tolist()
