"""Turns into another street at a junction, where the lane keeper alone would just follow the nearest line."""

from __future__ import annotations

import math

import numpy as np

from autonomous_rc.behavior.pose_keeper import PoseKeeper, RoadPose
from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import ControlCommand

_LOCK = 0.8  # share of full steering planned for the arc
_LOOK_M = 0.07


class JunctionTurn:
    """Call step() for every picture; None means that the lane keeper drives.

    The way is: straight on, an arc, straight into the new street, so far beside its middle line as asked.
    """

    def __init__(self, config: AppConfig, start: RoadPose, *, to_right: bool, lane_offset_m: float | None = None, speed_mps: float | None = None) -> None:
        self._keeper = PoseKeeper(config, start, to_right=to_right)
        self._speed = speed_mps if speed_mps is not None else config.behavior.careful_mps
        offset = lane_offset_m if lane_offset_m is not None else config.behavior.lane_offset_m
        # The right lane of the new street lies before its middle line for a right turn and behind it for a left turn.
        self._line = -offset if to_right else offset
        self._radius = 1.0 / (_LOCK * self._keeper.curvature)
        self._turning = False
        self.done = False

    @property
    def pose(self) -> RoadPose:
        return self._keeper.pose

    def step(self, image: np.ndarray, now: float) -> ControlCommand | None:
        self._keeper.update(image, now, check=self._turning)
        soon, _ = self._keeper.soon(now)
        if self.done:
            return None
        if not self._turning:
            if soon.along < self._line - self._radius:
                return None
            self._turning = True
        if soon.heading > math.radians(78.0) and abs(soon.along - self._line) < 0.05 or soon.heading > math.radians(100.0):
            self.done = True  # the new street lies ahead: back to the lane keeper
            return None
        # Aim at a point of the new street's lane; the circle that leads there from the present direction.
        to_along = self._line - soon.along
        to_side = max(_LOOK_M, to_along)
        ahead = to_along * math.cos(soon.heading) + to_side * math.sin(soon.heading)
        across = -to_along * math.sin(soon.heading) + to_side * math.cos(soon.heading)
        bend = 2.0 * across / max(ahead * ahead + across * across, 1e-4)
        lock = max(-1.0, min(1.0, bend / self._keeper.curvature))
        car = self._keeper.car.params
        speed = car.throttle_for(self._speed + car.static_drag_mps + abs(lock) * car.steer_drag_mps)
        return ControlCommand(wheel=self._keeper.wheel(lock), speed=min(100.0, speed))

    def note_sent(self, command: ControlCommand, now: float) -> None:
        self._keeper.note_sent(command, now)
