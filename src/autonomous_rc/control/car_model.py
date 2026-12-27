"""Measured model of the car (delay, steering lag, speed lag, friction), shared by control and mapping."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import NamedTuple

from autonomous_rc.config import ControlConfig

_MAX_STEP_S = 0.04
_REVERSE_SHARE = 0.25  # speed backwards / forwards at the same percentage (the reverse range starts lower)


def interpolate(points: Sequence[tuple[float, float]], x: float) -> float:
    """Piecewise linear through (x, y) points sorted by x; constant beyond both ends."""
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


@dataclass(frozen=True)
class CarParams:
    """Physical constants of the car; curvatures are for full steering lock."""

    delay_s: float  # command -> first visible reaction in the video
    steer_tau_s: float
    speed_mps: float  # speed per 100% throttle before friction
    static_drag_mps: float
    steer_drag_mps: float  # speed lost at full steering lock
    curvature_left: float  # 1/m
    curvature_right: float
    speed_tau_s: float = 0.32
    speed_curve: tuple[tuple[float, float], ...] = ()  # (throttle percent, m/s); replaces speed_mps

    def gross_speed(self, throttle: float) -> float:
        """Speed (m/s) this throttle percentage stands for, before friction."""
        if self.speed_curve:
            return interpolate(self.speed_curve, throttle)
        return throttle / 100.0 * self.speed_mps

    def throttle_for(self, gross_speed: float) -> float:
        """Inverse of gross_speed(): throttle percentage, not limited to 100."""
        if self.speed_curve:
            return interpolate([(speed, pct) for pct, speed in self.speed_curve], gross_speed)
        return 100.0 * gross_speed / self.speed_mps

    @classmethod
    def from_control(cls, cfg: ControlConfig) -> CarParams:
        return cls(
            delay_s=cfg.plant_delay_s,
            steer_tau_s=cfg.plant_steer_tau_s,
            speed_mps=cfg.plant_speed_mps,
            static_drag_mps=cfg.plant_static_drag_mps,
            steer_drag_mps=cfg.plant_steer_drag_mps,
            curvature_left=cfg.plant_curvature_left,
            curvature_right=cfg.plant_curvature_right,
            speed_tau_s=cfg.plant_speed_tau_s,
            speed_curve=cfg.plant_speed_curve,
        )


class Motion(NamedTuple):
    """Movement in the car frame at its start: yaw > 0 is right, forward/right in metres."""

    yaw: float = 0.0
    forward: float = 0.0
    right: float = 0.0
    distance: float = 0.0


class CarModel:
    """Turns the commands sent so far into motion, separated by what the camera already shows."""

    def __init__(self, params: CarParams) -> None:
        self.params = params
        self.reset()

    def reset(self) -> None:
        self._sent: deque[tuple[float, float, float]] = deque(maxlen=200)  # (time, wheel, speed)
        self._time = float("-inf")  # the state below is valid for this moment
        self.steer = 0.0  # [-1, 1] modelled front-wheel lock
        self.speed = 0.0  # m/s
        self.trim = 0.0  # wheel offset (percent) at which the car really goes straight

    def note(self, timestamp: float, wheel: float, speed: float) -> None:
        self._sent.append((timestamp, wheel, speed))

    def amend_last(self, wheel: float, speed: float) -> None:
        """Replace the newest command by what was really sent."""
        if self._sent:
            self._sent[-1] = (self._sent[-1][0], wheel, speed)

    def catch_up(self, now: float) -> Motion:
        """Advance to the moment the newest camera picture shows, dropping used commands."""
        seen = now - self.params.delay_s
        parts: list[Motion] = []
        while len(self._sent) > 1 and self._sent[1][0] <= seen:
            start, wheel, speed = self._sent.popleft()
            parts.append(self._advance(wheel, speed, self._sent[0][0] - max(start, self._time)))
            self._time = self._sent[0][0]
        if not self._sent:
            return Motion()
        start, wheel, speed = self._sent[0]
        parts.append(self._advance(wheel, speed, seen - max(start, self._time)))
        self._time = max(self._time, seen)
        return _compose(parts)

    def pending(self, now: float) -> tuple[Motion, float, float]:
        """Motion that commands already sent will still add, and the (steer, speed) after it."""
        if not self._sent:
            return Motion(), self.steer, self.speed
        seen = now - self.params.delay_s
        saved = self.steer, self.speed
        parts: list[Motion] = []
        for i, (start, wheel, speed) in enumerate(self._sent):
            end = self._sent[i + 1][0] if i + 1 < len(self._sent) else now
            parts.append(self._advance(wheel, speed, end - max(start, seen)))
        after = self.steer, self.speed
        self.steer, self.speed = saved
        return _compose(parts), after[0], after[1]

    def steady_speed(self, throttle: float, lock: float) -> float:
        """Speed (m/s) reached with this throttle percentage at the steering lock [0, 1]."""
        if throttle <= 0.0:
            return 0.0
        drag = self.params.static_drag_mps + lock * self.params.steer_drag_mps
        return max(0.0, self.params.gross_speed(throttle) - drag)

    def _advance(self, wheel: float, speed: float, duration: float) -> Motion:
        """Integrate the car for `duration` seconds."""
        p = self.params
        yaw = forward = right = distance = 0.0
        remaining = min(duration, 1.0)
        while remaining > 1e-6:
            dt = min(remaining, _MAX_STEP_S)
            remaining -= dt
            self.steer += dt / (p.steer_tau_s + dt) * ((wheel - self.trim - 50.0) / 50.0 - self.steer)
            target = self.steady_speed(abs(speed), abs(self.steer))
            if speed < 0.0:  # driving backwards; the share comes from a course mate's car, not measured on ours
                target *= -_REVERSE_SHARE
            self.speed += dt / (p.speed_tau_s + dt) * (target - self.speed)
            curvature = p.curvature_right if self.steer > 0.0 else p.curvature_left
            turn = curvature * self.steer * self.speed * dt
            step = self.speed * dt
            forward += step * math.cos(yaw + 0.5 * turn)
            right += step * math.sin(yaw + 0.5 * turn)
            distance += step
            yaw += turn
        return Motion(yaw, forward, right, distance)


def _compose(parts: list[Motion]) -> Motion:
    yaw = forward = right = distance = 0.0
    for part in parts:
        c, s = math.cos(yaw), math.sin(yaw)
        forward += c * part.forward - s * part.right
        right += s * part.forward + c * part.right
        yaw += part.yaw
        distance += part.distance
    return Motion(yaw, forward, right, distance)
