"""Parks the car backwards in a bay at a right angle to the road.

The lane keeper drives past the bay, this module stops the car, then steers it backwards on one arc into the bay.
The way driven is measured in the pictures (mapping.VisualOdometry), so errors of the steering show up and are corrected.
"""

from __future__ import annotations

from enum import Enum
import math

import numpy as np

from autonomous_rc.behavior.pose_keeper import PoseKeeper, RoadPose
from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import ControlCommand

_LOCK = 0.9  # share of full steering planned for the arc; the rest is kept for corrections
_LOOK_M = 0.06  # on the straight part, aim this far ahead (that is, behind the car)
_REAR_M = 0.018  # rear axle to rear bumper


class ParkingState(str, Enum):
    PASSING = "passing the bay"
    STOPPING = "stopping"
    BACKING = "backing in"
    DONE = "parked"
    FAILED = "gave up parking"


class ReverseParking:
    """Call step() for every picture; it returns None as long as the lane keeper should drive on."""

    def __init__(self, config: AppConfig, start: RoadPose, *, bay_on_right: bool, bay_depth_m: float = 0.13) -> None:
        if not config.throttle.allow_reverse:
            raise ValueError("Parking needs 'throttle.allow_reverse: true'")
        self._keeper = PoseKeeper(config, start, to_right=bay_on_right)
        self._radius = 1.0 / (_LOCK * self._keeper.curvature)
        self._goal = config.behavior.half_road_m + bay_depth_m - _REAR_M - 0.012
        self.state = ParkingState.PASSING
        self._aim = 0.0
        self._stood = 0
        self._started_at: float | None = None

    @property
    def pose(self) -> RoadPose:
        return self._keeper.pose

    def step(self, image: np.ndarray, now: float) -> ControlCommand | None:
        self._keeper.update(image, now, reversing=self.state is not ParkingState.PASSING, check=self.state is ParkingState.BACKING)
        self._stood = self._stood + 1 if abs(self._keeper.forward) < 0.0004 else 0
        soon, roll = self._keeper.soon(now)
        if self.state is ParkingState.PASSING:
            if soon.along + roll < self._radius:
                return None
            self.state = ParkingState.STOPPING
        if self.state is ParkingState.STOPPING:
            if self._stood < 5:
                return ControlCommand.stop()
            self.state, self._started_at = ParkingState.BACKING, now
            # The arc from here that points straight into the bay when it reaches the bay's middle line.
            self._aim = self.pose.side + max(0.02, self.pose.along)
        if self.state is ParkingState.BACKING:
            if soon.side + abs(roll) >= self._goal:
                self.state = ParkingState.DONE
            elif self._started_at is not None and now - self._started_at > 12.0 or abs(soon.heading) > 2.2 or soon.along < -0.10:
                self.state = ParkingState.FAILED
        if self.state is not ParkingState.BACKING:
            return ControlCommand.stop()
        lock = self._steering(soon)
        return ControlCommand(wheel=self._keeper.wheel(lock), speed=45.0 + 27.0 * abs(lock), reverse=True)

    def _steering(self, pose: RoadPose) -> float:
        """Share of full lock towards the bay (< 0: away from it) that leads backwards to the aim on the bay's middle line."""
        to_along, to_side = -pose.along, max(self._aim, pose.side + _LOOK_M) - pose.side
        # Straight back is the direction (-cos, -sin) of the heading; its left-hand normal leads towards the bay.
        back = -to_along * math.cos(pose.heading) - to_side * math.sin(pose.heading)
        across = -to_along * math.sin(pose.heading) + to_side * math.cos(pose.heading)
        bend = 2.0 * across / max(back * back + across * across, 1e-4)
        return max(-1.0, min(1.0, bend / self._keeper.curvature))

    def note_sent(self, command: ControlCommand, now: float) -> None:
        self._keeper.note_sent(command, now)
