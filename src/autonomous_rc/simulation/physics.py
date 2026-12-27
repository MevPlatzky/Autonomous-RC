"""Kinematic bicycle car model with asymmetric steering, deadzone, friction, and latency queue."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from autonomous_rc.config import SimulationConfig, SteeringConfig, ThrottleConfig
from autonomous_rc.control.car_model import interpolate
from autonomous_rc.core.types import ControlCommand


@dataclass(frozen=True)
class CarState:
    """Instantaneous kinematic state of the simulated RC car."""

    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float
    steer_rad: float


class BicycleCarPhysics:
    """Models real RC car quirks: throttle deadzone, asymmetric steering, and lag."""

    def __init__(
        self,
        sim_cfg: SimulationConfig,
        steering_cfg: SteeringConfig,
        throttle_cfg: ThrottleConfig,
    ) -> None:
        self._sim = sim_cfg
        self._steer = steering_cfg
        self._throttle = throttle_cfg
        self._queue: deque[ControlCommand] = deque()
        self._state = CarState(x_m=0.0, y_m=0.0, yaw_rad=0.0, speed_mps=0.0, steer_rad=0.0)
        self.clear_to_stop()

    @property
    def state(self) -> CarState:
        return self._state

    @property
    def latency_frames(self) -> int:
        return self._sim.latency_frames

    def reset(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        self._state = CarState(
            x_m=float(x_m),
            y_m=float(y_m),
            yaw_rad=float(yaw_rad),
            speed_mps=0.0,
            steer_rad=0.0,
        )
        self.clear_to_stop()

    def clear_to_stop(self) -> None:
        stop = ControlCommand.stop()
        self._queue.clear()
        for _ in range(self._sim.latency_frames):
            self._queue.append(stop)
        self._state = CarState(
            x_m=self._state.x_m,
            y_m=self._state.y_m,
            yaw_rad=self._state.yaw_rad,
            speed_mps=0.0,
            steer_rad=0.0,
        )

    def _map_speed_mps(self, speed_pct: float) -> float:
        """Mirror protocol.py throttle byte mapping calibrated to empirical floor speed.

        Along throttle.speed_curve if there is one, otherwise linear from min_effective_byte (deadzone)
        to ref_throttle_byte (max_speed_mps).
        """
        clamped = max(0.0, min(100.0, float(speed_pct)))
        if clamped <= 0.0:
            return 0.0
        cfg = self._throttle
        min_off = cfg.min_effective_byte - cfg.stop_byte
        max_off = cfg.max_effective_byte - cfg.stop_byte
        raw_byte = int(round(cfg.stop_byte + min_off + (clamped / 100.0) * (max_off - min_off)))
        if raw_byte <= cfg.min_effective_byte:
            return 0.0
        if cfg.speed_curve:
            return interpolate(cfg.speed_curve, raw_byte)
        ref_span = max(1, self._sim.ref_throttle_byte - cfg.min_effective_byte)
        frac = (raw_byte - cfg.min_effective_byte) / float(ref_span)
        v = frac * self._sim.max_speed_mps
        return max(0.0, min(self._sim.max_speed_mps * 1.25, v))

    def _map_reverse_mps(self, speed_pct: float) -> float:
        """Speed backwards (>= 0) for a reverse percentage, mirroring protocol.map_reverse()."""
        cfg = self._throttle
        pct = max(0.0, min(100.0, float(speed_pct)))
        if pct <= 0.0 or not cfg.allow_reverse:
            return 0.0
        slow, fast = cfg.stop_byte - cfg.reverse_min_byte, cfg.stop_byte - cfg.reverse_max_byte
        mirrored = cfg.stop_byte + slow + pct / 100.0 * (fast - slow)
        if cfg.speed_curve:
            forwards = interpolate(cfg.speed_curve, mirrored)
        else:
            span = max(1, self._sim.ref_throttle_byte - cfg.min_effective_byte)
            forwards = max(0.0, mirrored - cfg.min_effective_byte) / span * self._sim.max_speed_mps
        return self._sim.reverse_speed_share * forwards

    def _map_steer_rad(self, wheel_pct: float) -> float:
        """Map canonical wheel [0, 100] -> raw byte around center_byte -> physical angle (rad)."""
        cfg = self._steer
        clamped = max(0.0, min(100.0, float(wheel_pct)))
        norm = (clamped - 50.0) / 50.0  # [-1 left .. 0 straight .. +1 right]
        sign = -1.0 if cfg.invert else 1.0
        max_offset = cfg.left_max_offset if norm < 0.0 else cfg.right_max_offset
        raw_byte = int(round(cfg.center_byte + sign * norm * max_offset))
        raw_byte = max(cfg.min_byte, min(cfg.max_byte, raw_byte))

        if raw_byte < cfg.center_byte:
            span = max(1, cfg.center_byte - cfg.min_byte)
            frac = (cfg.center_byte - raw_byte) / float(span)
            return frac * math.radians(self._sim.left_max_steer_deg)
        if raw_byte > cfg.center_byte:
            span = max(1, cfg.max_byte - cfg.center_byte)
            frac = (raw_byte - cfg.center_byte) / float(span)
            return -frac * math.radians(self._sim.right_max_steer_deg)
        return 0.0

    def step(self, command: ControlCommand, dt_s: float) -> CarState:
        """Advance vehicle state by dt_s through the command latency FIFO."""
        safe = command.clamped()
        if self._sim.latency_frames > 0:
            self._queue.append(safe)
            effective = self._queue.popleft()
        else:
            effective = safe

        target_steer = self._map_steer_rad(effective.wheel - self._sim.steer_center_error_pct)
        steer_tau = self._sim.steer_response_tau_s
        steer_rad = self._state.steer_rad + (dt_s / (steer_tau + dt_s)) * (target_steer - self._state.steer_rad)

        backwards = effective.reverse and self._throttle.allow_reverse and effective.speed > 0.0
        target_v = self._map_reverse_mps(effective.speed) if backwards else 0.0 if effective.reverse else self._map_speed_mps(effective.speed)
        if target_v > 0.0:  # rolling friction, plus tyre scrub that grows with the steering angle
            full = self._sim.right_max_steer_deg if steer_rad < 0.0 else self._sim.left_max_steer_deg
            lock = abs(steer_rad) / math.radians(full)
            target_v = max(0.0, target_v - self._sim.static_drag_mps - lock * self._sim.steer_drag_mps)

        tau = self._sim.throttle_response_tau_s
        if backwards:
            target_v = -target_v
            if self._state.speed_mps > 0.0:  # the motor brakes the rolling car first
                tau = self._sim.reverse_brake_tau_s
        if tau <= 1e-6:
            v = target_v
        else:
            alpha = min(1.0, dt_s / (tau + dt_s))
            v = self._state.speed_mps + alpha * (target_v - self._state.speed_mps)

        # Midpoint bicycle kinematics.
        yaw_rate = (v / self._sim.wheelbase_m) * math.tan(steer_rad)
        mid_yaw = self._state.yaw_rad + 0.5 * yaw_rate * dt_s
        x_next = self._state.x_m + v * math.cos(mid_yaw) * dt_s
        y_next = self._state.y_m + v * math.sin(mid_yaw) * dt_s
        yaw_next = (self._state.yaw_rad + yaw_rate * dt_s + math.pi) % (2.0 * math.pi) - math.pi

        self._state = CarState(
            x_m=x_next,
            y_m=y_next,
            yaw_rad=yaw_next,
            speed_mps=v,
            steer_rad=steer_rad,
        )
        return self._state
