"""Parks the car backwards in a bay at a right angle to the road.

The lane keeper drives past the bay, this module stops the car, then steers it backwards on one arc into the bay.
The way driven is measured in the pictures (mapping.VisualOdometry), so errors of the steering show up and are corrected.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from autonomous_rc.config import AppConfig
from autonomous_rc.control.car_model import CarModel, CarParams
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.mapping.visual_odometry import Lens, VisualOdometry

_LOCK = 0.9  # share of full steering planned for the arc; the rest is kept for corrections
_LOOK_M = 0.06  # on the straight part, aim this far ahead (that is, behind the car)
_REAR_M = 0.018  # rear axle to rear bumper


# A picture without good marks can give a wrong movement. More than this away from the car model is not believed.
_YAW_DOUBT, _STEP_DOUBT_M = 0.015, 0.003  # per picture


def _believable(seen: float | None, expected: float, doubt: float) -> float:
    return expected if seen is None or abs(seen - expected) > doubt + 0.3 * abs(expected) else seen


class ParkingState(str, Enum):
    PASSING = "passing the bay"
    STOPPING = "stopping"
    BACKING = "backing in"
    DONE = "parked"
    FAILED = "gave up parking"


@dataclass(frozen=True)
class BayPose:
    """Rear axle of the car as seen from the bay.

    along: metres past the middle of the bay in driving direction;  side: metres from the middle line of the road
    towards the bay;  heading: radians away from the road's direction, > 0 towards the bay.
    """

    along: float
    side: float
    heading: float = 0.0


class ReverseParking:
    """Call step() for every picture; it returns None as long as the lane keeper should drive on."""

    def __init__(self, config: AppConfig, start: BayPose, *, bay_on_right: bool, bay_depth_m: float = 0.13, half_road_m: float | None = None) -> None:
        if not config.throttle.allow_reverse:
            raise ValueError("Parking needs 'throttle.allow_reverse: true'")
        m = config.mapping
        if m.focal_ratio <= 0.0:
            raise ValueError("Parking needs the camera geometry in the 'mapping' section")
        self._eyes = VisualOdometry(Lens(m.horizon_ratio, m.focal_ratio, m.barrel_k1), m.camera_height_m, config.simulation.camera_forward_m,
                                    m.visual_yaw_scale, m.visual_forward_scale)
        self._car = CarModel(CarParams.from_control(config.control))
        self._car.trim = config.simulation.steer_center_error_pct
        self._sign = 1.0 if bay_on_right else -1.0
        self._curvature = self._car.params.curvature_right if bay_on_right else self._car.params.curvature_left
        self._radius = 1.0 / (_LOCK * self._curvature)
        self._goal = (half_road_m if half_road_m is not None else config.behavior.half_road_m) + bay_depth_m - _REAR_M - 0.012
        self.pose = start
        self.state = ParkingState.PASSING
        self._aim = 0.0
        self._last_motion = (0.0, 0.0)
        self._stood = 0
        self._started_at: float | None = None

    def _moved(self, pose: BayPose, yaw: float, forward: float) -> BayPose:
        """`yaw` > 0 is a turn to the right."""
        turn = self._sign * yaw
        middle = pose.heading + 0.5 * turn
        return BayPose(pose.along + forward * math.cos(middle), pose.side + forward * math.sin(middle), pose.heading + turn)

    def step(self, image: np.ndarray, now: float) -> ControlCommand | None:
        expected = self._car.catch_up(now)
        seen = self._eyes.step(image, reversing=self.state is not ParkingState.PASSING)
        backing = self.state is ParkingState.BACKING  # before that, the model does not know the speed yet
        yaw = _believable(seen.yaw, expected.yaw, _YAW_DOUBT if backing else math.inf)
        forward = _believable(seen.forward, expected.forward, _STEP_DOUBT_M if backing else math.inf)
        self.pose = self._moved(self.pose, yaw, forward)
        standing = abs(forward) < 0.0004
        self._stood = self._stood + 1 if standing else 0
        pending, _, speed = self._car.pending(now)
        soon = self._moved(self.pose, pending.yaw, pending.forward)  # when this command takes effect
        roll = speed * self._car.params.speed_tau_s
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
        return ControlCommand(wheel=50.0 + 50.0 * self._sign * lock + self._car.trim, speed=45.0 + 27.0 * abs(lock), reverse=True).clamped()

    def _steering(self, pose: BayPose) -> float:
        """Share of full lock towards the bay (< 0: away from it) that leads backwards to the aim on the bay's middle line."""
        to_along, to_side = -pose.along, max(self._aim, pose.side + _LOOK_M) - pose.side
        # Straight back is the direction (-cos, -sin) of the heading; its left-hand normal leads towards the bay.
        back = -to_along * math.cos(pose.heading) - to_side * math.sin(pose.heading)
        across = -to_along * math.sin(pose.heading) + to_side * math.cos(pose.heading)
        bend = 2.0 * across / max(back * back + across * across, 1e-4)
        return max(-1.0, min(1.0, bend / self._curvature))

    def note_sent(self, command: ControlCommand, now: float) -> None:
        self._car.note(now, command.wheel, command.signed_speed)
