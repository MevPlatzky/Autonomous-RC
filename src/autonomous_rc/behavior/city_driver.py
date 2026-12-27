"""Turns sightings into a speed cap and a place on the road.

The lane keeper stays in charge of the wheel. This layer only moves its target sideways and lowers its speed,
so without sightings the car drives exactly as before.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
import math

import numpy as np

from autonomous_rc.behavior.types import Decision, Meaning, Sighting
from autonomous_rc.config import AppConfig
from autonomous_rc.control.car_model import CarModel, CarParams
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.mapping.visual_odometry import Lens
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus

_LIGHTS = (Meaning.RED_LIGHT, Meaning.GREEN_LIGHT)
_MATCH_OFFSET_M = 0.08  # two sightings of one meaning closer than this sideways, and than _same_distance along, are one thing
_KEPT = (Meaning.STOP, Meaning.SPEED_LIMIT, Meaning.END_LIMIT, Meaning.WARNING, Meaning.OBSTACLE)  # these do not walk away
_KEPT_HITS = 5  # seen this often, a thing that cannot move is believed until it is passed
_MAX_PLACE_FIX_M = 0.04
_TOO_CLOSE = "too close to drive around"
_BACK_UP_TRIES = 3
_ADVANCE_M = 0.05  # a car that did not get this much farther within parked_after_s is parked


def _same_distance(distance: float) -> float:
    """Detectors judge the distance of far things badly."""
    return 0.10 + 0.25 * max(0.0, distance)


@dataclass
class _Thing:
    """A thing on the road ahead, remembered between pictures."""

    meaning: Meaning
    distance_m: float
    offset_m: float
    width_m: float
    value: float | None
    last_seen: float
    hits: int = 1
    done: bool = False  # a stop sign that was obeyed
    speed_mps: float = 0.0  # along the road, only for cars
    reached: tuple[float, float] | None = None  # of a car: (time, way along the road) when it last got farther


class CityDriver:
    """Remembers what was seen and applies the traffic rules to it."""

    def __init__(self, config: AppConfig) -> None:
        self._cfg = config.behavior
        self._may_reverse = config.throttle.allow_reverse
        view = config.mapping if config.mapping.focal_ratio > 0.0 else config.perception
        self._lens = Lens(view.horizon_ratio, view.focal_ratio, getattr(view, "barrel_k1", 0.0))
        self._car = CarModel(CarParams.from_control(config.control))
        self.reset()

    def reset(self) -> None:
        self._car.reset()
        self._things: list[_Thing] = []
        self._driven = 0.0
        self._way: deque[tuple[float, float]] = deque(maxlen=100)  # (time, way driven until then)
        self._limit_mps: float | None = None
        self._limit_end = 0.0
        self._warned_until = -1.0
        self._offset = self._cfg.lane_offset_m
        self._place_fix = 0.0  # learned difference between the asked and the driven place on the road
        self._moved = 0.0
        self._place: float | None = None  # where the car is on the road, measured
        self._room_wanted = 0.0  # way to drive backwards
        self._backing_from: float | None = None  # way driven when it began to back up
        self._swerving = False  # there was enough room when it began to drive around the obstacle ahead
        self._askew = 0.0  # direction of the middle line seen from the car, > 0 to the right
        self._stuck = False  # too close to drive around; ends with enough room
        self._backed = 0  # times it backed up before the same obstacle
        self._stopped_since: float | None = None
        self._holding = False
        self._now = 0.0
        self._roll = 0.0
        self.decision = Decision(offset_m=self._offset)

    # ------------------------------------------------------------------ memory

    def _driven_since(self, moment: float) -> float:
        """Way driven since an older picture."""
        for time, way in reversed(self._way):
            if time <= moment + 1e-6:
                return self._driven - way
        return self._driven - self._way[0][1] if self._way else 0.0

    def _remember(self, sightings: Sequence[Sighting], now: float, moved: float) -> None:
        cfg = self._cfg
        for thing in self._things:
            thing.distance_m -= moved
            if thing.meaning is Meaning.CAR:
                thing.distance_m += thing.speed_mps * max(0.0, now - self._now)
        free = list(self._things)
        for s in sightings:
            distance = s.distance_m - self._driven_since(s.seen_at)
            if distance > cfg.sight_m:
                continue
            group = _LIGHTS if s.meaning in _LIGHTS else (s.meaning,)
            near = [t for t in free if t.meaning in group and abs(t.distance_m - distance) < _same_distance(distance)
                    and abs(t.offset_m - s.offset_m) < _MATCH_OFFSET_M]
            if not near:
                self._things.append(_Thing(s.meaning, distance, s.offset_m, s.width_m, s.value, now))
                continue
            thing = min(near, key=lambda t: abs(t.distance_m - distance))
            free.remove(thing)
            gap = max(now - thing.last_seen, 1e-3)
            if thing.meaning is Meaning.CAR:
                # The innovation of an alpha-beta filter: distance that the assumed speed did not explain.
                thing.speed_mps = max(0.0, thing.speed_mps + 0.03 * (distance - thing.distance_m) / gap)
            share = 0.4
            thing.distance_m += share * (distance - thing.distance_m)
            thing.offset_m += share * (s.offset_m - thing.offset_m)
            thing.meaning, thing.value = s.meaning, s.value if s.value is not None else thing.value
            thing.width_m = max(s.width_m, 0.9 * thing.width_m)
            thing.last_seen = now
            thing.hits += 1
            if thing.meaning is Meaning.CAR:
                way = self._driven + thing.distance_m
                if thing.reached is None or way > thing.reached[1] + _ADVANCE_M:
                    thing.reached = now, way
                elif self._parked(thing, now):
                    thing.speed_mps = 0.0
        kept: list[_Thing] = []
        for t in sorted(self._things, key=lambda t: -t.hits):  # two memories of one thing end as one
            twin = any(k.meaning is t.meaning and abs(k.offset_m - t.offset_m) < _MATCH_OFFSET_M
                       and abs(k.distance_m - t.distance_m) < _same_distance(t.distance_m) for k in kept)
            if not twin and not self._forgotten(t, now):
                kept.append(t)
        self._things = kept

    def _forgotten(self, thing: _Thing, now: float) -> bool:
        cfg = self._cfg
        unseen = now - thing.last_seen
        if thing.distance_m < -cfg.passed_m:
            return True
        if thing.meaning is Meaning.RED_LIGHT and thing.hits >= cfg.min_sightings:
            return unseen > cfg.red_timeout_s  # losing sight of a red light is not permission to go
        if thing.meaning is Meaning.PERSON:
            return unseen > (cfg.person_memory_s if thing.distance_m < cfg.blind_m else cfg.memory_s)
        if thing.meaning in _KEPT and (thing.hits >= _KEPT_HITS or thing.distance_m < cfg.blind_m):
            # Out of the picture, but still there; unless the car stands before it and it was taken away.
            standing = self._stopped_since is not None and thing.meaning is Meaning.OBSTACLE
            return standing and unseen > cfg.person_memory_s
        if thing.distance_m < cfg.blind_m:
            return False
        return unseen > cfg.memory_s

    # ------------------------------------------------------------------- rules

    def observe(self, sightings: Sequence[Sighting], now: float) -> Decision:
        """Update the memory with this picture and decide."""
        moved = self._car.catch_up(now).distance
        self._moved = moved
        self._driven += moved
        self._way.append((now, self._driven))
        self._remember(sightings, now, moved)
        self._now = now
        pending, _, speed = self._car.pending(now)
        self._roll = pending.distance + speed * self._car.params.speed_tau_s  # way it rolls if told to stop now
        if abs(speed) < 0.02:
            self._stopped_since = now if self._stopped_since is None else self._stopped_since
        else:
            self._stopped_since = None

        sure = [t for t in self._things if t.hits >= self._cfg.min_sightings]
        wanted, blocked, caps = self._choose_place(sure)
        caps += self._speed_rules(sure, blocked, now)
        step = self._cfg.offset_step * max(abs(moved), 0.001)
        self._offset += max(-step, min(step, wanted - self._offset))
        if self._stuck:  # it stands or backs up: be ready to steer out at once
            self._offset = wanted
        caps.append((self._cfg.top_mps, "free road"))
        cap, reason = min(caps, key=lambda c: c[0])
        if self._back_up(cap, reason):
            self._holding = True
            self.decision = Decision(self._cfg.crawl_mps, self._offset, "backing up", reverse=True)
            return self.decision
        # A car that stopped does not creep: it waits until there is clearly more room.
        self._holding = cap == 0.0
        self.decision = Decision(cap, self._offset, reason)
        return self.decision

    def _stop_at(self, distance: float, gap: float) -> float:
        """Speed (m/s) now, so that the car comes to rest `gap` before the thing."""
        room = distance - gap - self._roll
        if room <= (0.03 if self._holding else 0.0):
            return 0.0
        return max(self._cfg.crawl_mps, room / (2.0 * max(self._car.params.speed_tau_s, 0.05)))

    def _choose_place(self, things: list[_Thing]) -> tuple[float, _Thing | None, list[tuple[float, str]]]:
        """Where on the road to drive; the thing that blocks the whole road; speed caps while passing."""
        cfg = self._cfg
        base = cfg.lane_offset_m
        half_car = 0.5 * cfg.car_width_m
        edge = cfg.half_road_m - half_car - cfg.border_margin_m
        solid = [
            t for t in things
            if -cfg.passed_m < t.distance_m < cfg.avoid_from_m and abs(t.offset_m) - 0.5 * t.width_m < cfg.half_road_m
            and (t.meaning is Meaning.OBSTACLE or t.meaning is Meaning.CAR and self._parked(t))
        ]
        if not solid:
            self._swerving = self._stuck = False
            return base, None, []

        def clear(place: float) -> bool:
            return abs(place) <= edge + 1e-9 and all(abs(place - t.offset_m) >= self._side_room(t) - 1e-9 for t in solid)

        if clear(base):
            return base, None, []
        places = []
        for t in solid:
            for side in (-1.0, 1.0):
                p = t.offset_m + side * (self._side_room(t) + cfg.extra_side_m)  # generous, but on the road
                p = max(-edge, min(edge, p))
                places += [p] if clear(p) and (cfg.may_cross_line or p * base > 0.0) else []
        nearest = min(solid, key=lambda t: t.distance_m if t.distance_m > 0.0 else math.inf)
        if not places:
            return base, nearest, []
        # Prefer the smallest detour, but do not change sides halfway.
        best = min(places, key=lambda p: abs(p - base) + 0.5 * abs(p - self._offset))
        place = self._place if self._place is not None else self._offset
        in_the_way = abs(place - nearest.offset_m) < self._side_room(nearest)
        # Once stuck, only real room frees the car: the measured place on the road is too noisy to squeeze past.
        if nearest.distance_m > 0.0 and (in_the_way or self._stuck):
            needed = self._swerve_m(best - (nearest.offset_m if self._stuck else place))
            if nearest.distance_m < (0.6 if self._swerving else 1.0) * needed:
                self._swerving, self._stuck = False, True
                self._room_wanted = needed + 0.04 - nearest.distance_m
                return best, None, [(0.0, _TOO_CLOSE)]
        self._swerving, self._stuck = True, False
        return best, None, [(cfg.careful_mps, "driving around an obstacle")]

    def _swerve_m(self, sideways: float) -> float:
        """Way the lane keeper needs to move the car this far sideways, measured in the simulator."""
        return 0.05 + 4.0 * abs(sideways)

    def _back_up(self, cap: float, reason: str) -> bool:
        """Whether to drive backwards now: only from standstill, only to get room for driving around something."""
        if self._backing_from is not None:
            self._room_wanted = min(self._room_wanted, self._cfg.back_up_m)
            if self._driven - self._backing_from <= -self._room_wanted:
                self._backing_from = None
                return False
            return True
        if reason != _TOO_CLOSE:
            self._backed = 0 if reason == "free road" else self._backed
            return False
        waited = self._stopped_since is not None and self._now - self._stopped_since > 0.5
        if cap == 0.0 and waited and self._may_reverse and self._backed < _BACK_UP_TRIES:
            self._backing_from = self._driven
            self._backed += 1
            return True
        return False

    def _side_room(self, thing: _Thing) -> float:
        return 0.5 * thing.width_m + 0.5 * self._cfg.car_width_m + self._cfg.side_margin_m

    def _parked(self, car: _Thing, now: float | None = None) -> bool:
        return car.reached is not None and (self._now if now is None else now) - car.reached[0] > self._cfg.parked_after_s

    def _speed_rules(self, things: list[_Thing], blocked: _Thing | None, now: float) -> list[tuple[float, str]]:
        cfg = self._cfg
        caps: list[tuple[float, str]] = []
        if blocked is not None:
            caps.append((self._stop_at(blocked.distance_m, cfg.gap_m), "road is blocked"))
        for t in things:
            ahead = t.distance_m > 0.0
            if t.meaning is Meaning.PERSON and ahead:
                if abs(t.offset_m) < cfg.half_road_m + 0.02:
                    caps.append((self._stop_at(t.distance_m, cfg.person_gap_m), "person on the road"))
                elif abs(t.offset_m) < cfg.half_road_m + 0.10:
                    caps.append((cfg.careful_mps, "person beside the road"))
            elif t.meaning is Meaning.CAR and ahead and not self._parked(t) and abs(t.offset_m - cfg.lane_offset_m) < self._side_room(t):
                room = t.distance_m - cfg.car_gap_m - self._roll
                follow = t.speed_mps + room / (2.0 * self._car.params.speed_tau_s)
                least = 0.5 * cfg.crawl_mps + (0.05 if self._holding else 0.0)
                caps.append((0.0 if follow < least else follow, "following a car"))
            elif t.meaning is Meaning.RED_LIGHT and t.distance_m > cfg.light_gap_m - 0.08:
                caps.append((self._stop_at(t.distance_m, cfg.light_gap_m), "red light"))
            elif t.meaning is Meaning.STOP and ahead and not t.done:
                caps.append((self._stop_at(t.distance_m, cfg.sign_gap_m), "stop sign"))
                close = t.distance_m < cfg.sign_gap_m + 0.08
                if close and self._stopped_since is not None and now - self._stopped_since >= cfg.stop_wait_s:
                    t.done = True
            elif t.meaning is Meaning.WARNING:
                if ahead:
                    caps.append((cfg.careful_mps + t.distance_m / (2.0 * self._car.params.speed_tau_s), "warning sign"))
                else:
                    self._warned_until = max(self._warned_until, self._driven + cfg.warning_length_m + t.distance_m)
            elif t.meaning is Meaning.SPEED_LIMIT and t.value:
                limit = max(cfg.crawl_mps, t.value * cfg.mps_per_sign_unit)
                if ahead:
                    caps.append((limit + t.distance_m / (2.0 * self._car.params.speed_tau_s), f"limit {t.value:.0f}"))
                elif not t.done:
                    t.done, self._limit_mps, self._limit_end = True, limit, self._driven + cfg.limit_length_m
            elif t.meaning is Meaning.END_LIMIT and not ahead:
                self._limit_mps = None
        if self._driven < self._warned_until:
            caps.append((cfg.careful_mps, "warning sign"))
        if self._limit_mps is not None and self._driven < self._limit_end:
            caps.append((self._limit_mps, "speed limit"))
        return caps

    # --------------------------------------------------------- lane keeper side

    def _floor_point(self, pixel: tuple[int, int], size: tuple[int, int]) -> tuple[float, float]:
        """(ahead, right) in metres of a point of the picture that lies on the road."""
        right, down = self._lens.tangents(np.array([pixel], dtype=float), *size)
        ahead = self._cfg.camera_height_m / max(float(down[0]), 0.05)
        return ahead, float(right[0]) * ahead

    def _learn_place(self, lane: LaneEstimate, size: tuple[int, int], wanted: float) -> None:
        """Slowly correct the target until the measured place on the road is the asked one."""
        if lane.status is not TrackingStatus.TRACKING or not lane.centerline_points:
            return
        floor = np.array([self._floor_point(p, size) for p in lane.centerline_points])
        if np.ptp(floor[:, 0]) > 0.03:
            self._askew = float(np.polyfit(floor[:, 0], floor[:, 1], 1)[0])
        ahead, right = self._floor_point(max(lane.centerline_points, key=lambda p: p[1]), size)
        steer = self._car.steer
        bend = steer * (self._car.params.curvature_right if steer > 0.0 else self._car.params.curvature_left)
        # In a bend the line has already turned away at the point that is measured.
        place = 0.5 * bend * ahead * ahead - right
        self._place = place if self._place is None else self._place + 0.4 * (place - self._place)
        share = min(1.0, max(0.0, self._moved) / 0.12)
        fix = self._place_fix + share * (wanted - place)
        self._place_fix = max(-_MAX_PLACE_FIX_M, min(_MAX_PLACE_FIX_M, fix))

    def shift_lane(self, lane: LaneEstimate, size: tuple[int, int]) -> LaneEstimate:
        """Move the lane keeper's target sideways by the decided offset; `size` is the picture's (width, height)."""
        offset = self.decision.offset_m
        if not lane.valid:
            return lane
        ahead = 5.0 * self._cfg.camera_height_m
        if lane.lookahead_point is not None:
            ahead = self._floor_point(lane.lookahead_point, size)[0]
        self._learn_place(lane, size, offset)
        shift = 2.0 * self._lens.focal * (offset + self._place_fix) / max(ahead, 0.03)
        return replace(lane, lateral_error=max(-1.0, min(1.0, lane.lateral_error + shift)))

    def limit(self, command: ControlCommand) -> ControlCommand:
        """Lower the speed to the decided cap; the wheel is never touched."""
        cap = self.decision.speed_cap_mps
        if cap is None or not math.isfinite(cap):
            return command
        if cap <= 0.0:
            return replace(command, speed=0.0)
        car = self._car.params
        if self.decision.reverse:
            # Straighten up on the way: backwards, the wheel to the left turns the nose to the right.
            return ControlCommand(wheel=50.0 - max(-40.0, min(40.0, 80.0 * self._askew)), speed=self._cfg.back_up_speed, reverse=True)
        drag = car.static_drag_mps + abs(command.wheel - 50.0) / 50.0 * car.steer_drag_mps
        return replace(command, speed=min(command.speed, max(0.0, car.throttle_for(cap + drag))))

    def note_sent(self, command: ControlCommand, now: float) -> None:
        self._car.note(now, command.wheel, command.signed_speed)
