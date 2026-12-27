"""Keeps track of where the car is during a manoeuvre, when there is no line to follow."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from autonomous_rc.config import AppConfig
from autonomous_rc.control.car_model import CarModel, CarParams, Motion
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.mapping.visual_odometry import Lens, VisualOdometry

# A picture without good marks can give a wrong movement. More than this away from the car model is not believed.
_YAW_DOUBT, _STEP_DOUBT_M = 0.015, 0.003  # per picture


@dataclass(frozen=True)
class RoadPose:
    """Rear axle of the car as seen from a place on the road where something branches off (a bay, a street).

    along: metres past the middle of that place in driving direction;  side: metres from the middle line of the road
    towards it;  heading: radians away from the road's direction, > 0 towards it.
    """

    along: float
    side: float
    heading: float = 0.0


def _believable(seen: float | None, expected: float, doubt: float) -> float:
    return expected if seen is None or abs(seen - expected) > doubt + 0.3 * abs(expected) else seen


class PoseKeeper:
    """Adds up the movement measured in the pictures, checked against the model of the car."""

    def __init__(self, config: AppConfig, start: RoadPose, *, to_right: bool) -> None:
        m = config.mapping
        if m.focal_ratio <= 0.0:
            raise ValueError("Manoeuvres need the camera geometry in the 'mapping' section")
        self._eyes = VisualOdometry(Lens(m.horizon_ratio, m.focal_ratio, m.barrel_k1), m.camera_height_m, config.simulation.camera_forward_m,
                                    m.visual_yaw_scale, m.visual_forward_scale)
        self.car = CarModel(CarParams.from_control(config.control))
        self.car.trim = config.simulation.steer_center_error_pct
        self.sign = 1.0 if to_right else -1.0
        self.curvature = self.car.params.curvature_right if to_right else self.car.params.curvature_left  # 1/m at full lock
        self.pose = start
        self.forward = 0.0  # metres since the last picture

    def _moved(self, pose: RoadPose, yaw: float, forward: float) -> RoadPose:
        """`yaw` > 0 is a turn to the right."""
        turn = self.sign * yaw
        middle = pose.heading + 0.5 * turn
        return RoadPose(pose.along + forward * math.cos(middle), pose.side + forward * math.sin(middle), pose.heading + turn)

    def update(self, image: np.ndarray, now: float, *, reversing: bool = False, check: bool = True) -> None:
        """Take in a new picture. `check` compares it with the car model, which first has to know the speed."""
        expected: Motion = self.car.catch_up(now)
        seen = self._eyes.step(image, reversing=reversing)
        yaw = _believable(seen.yaw, expected.yaw, _YAW_DOUBT if check else math.inf)
        self.forward = _believable(seen.forward, expected.forward, _STEP_DOUBT_M if check else math.inf)
        self.pose = self._moved(self.pose, yaw, self.forward)

    def soon(self, now: float) -> tuple[RoadPose, float]:
        """Pose when the next command takes effect, and the way (signed) the car would then still roll."""
        pending, _, speed = self.car.pending(now)
        return self._moved(self.pose, pending.yaw, pending.forward), speed * self.car.params.speed_tau_s

    def wheel(self, lock: float) -> float:
        """Wheel percent for a share of full lock, > 0 towards the branch."""
        return max(0.0, min(100.0, 50.0 + 50.0 * self.sign * lock + self.car.trim))

    def note_sent(self, command: ControlCommand, now: float) -> None:
        self.car.note(now, command.wheel, command.signed_speed)
