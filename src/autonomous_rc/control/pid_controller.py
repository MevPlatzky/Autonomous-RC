"""Discrete PID steering controller with adaptive cornering speed scheduling."""

from __future__ import annotations

from dataclasses import dataclass
import math

from autonomous_rc.config import ControlConfig
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus


@dataclass
class SteeringControllerState:
    """Mutable internal state of the closed-loop PID steering controller."""

    prev_error: float = 0.0
    integral: float = 0.0
    prev_derivative: float = 0.0
    last_timestamp: float | None = None
    last_wheel: float = 50.0


@dataclass(frozen=True)
class ControllerDebug:
    """Per-step diagnostic breakdown of the PID and speed-scheduling terms."""

    dt: float
    p_term: float
    i_term: float
    d_term: float
    turn_factor: float


class PidSpeedController:
    """Computes canonical ControlCommand(wheel, speed) from LaneEstimate and real timestamps."""

    def __init__(self, control_cfg: ControlConfig) -> None:
        self._cfg = control_cfg
        self._state = SteeringControllerState()
        self._last_debug: ControllerDebug | None = None

    @property
    def state(self) -> SteeringControllerState:
        return self._state

    @property
    def last_debug(self) -> ControllerDebug | None:
        return self._last_debug

    def reset(self) -> None:
        """Reset PID accumulator, derivative filter, and timestamp memory."""
        self._state = SteeringControllerState()
        self._last_debug = None

    def compute(self, lane: LaneEstimate, timestamp: float) -> ControlCommand:
        """Compute a clamped forward-only ControlCommand using real clamped dt."""
        cfg = self._cfg
        ts = float(timestamp)
        if self._state.last_timestamp is None:
            dt = cfg.nominal_dt_s
        else:
            raw_dt = ts - self._state.last_timestamp
            dt = max(cfg.dt_min_s, min(cfg.dt_max_s, raw_dt))
        self._state.last_timestamp = ts

        error = float(lane.lateral_error)
        curvature = float(lane.curvature)
        if not math.isfinite(error):
            error = 0.0
        if not math.isfinite(curvature):
            curvature = 0.0
        edge_bias = float(lane.edge_bias) if lane.valid and math.isfinite(lane.edge_bias) else 0.0
        error = max(-1.0, min(1.0, error))
        # The edge push shifts only the proportional target; I and D see the pure lane error.
        biased_error = max(-1.0, min(1.0, error + edge_bias))

        if lane.status == TrackingStatus.LOST:
            self._state.integral *= cfg.lost_integral_decay
            raw_deriv = 0.0
        else:
            self._state.integral += error * dt
            if cfg.integral_limit > 0.0:
                if cfg.ki > 0.0:
                    max_i = cfg.integral_limit / cfg.ki
                    self._state.integral = max(-max_i, min(max_i, self._state.integral))
                else:
                    self._state.integral = max(
                        -cfg.integral_limit, min(cfg.integral_limit, self._state.integral)
                    )
            else:
                self._state.integral = 0.0
            # Wi-Fi bursts deliver frames a few ms apart; a floor on dt keeps D from kicking the wheel.
            raw_deriv = (error - self._state.prev_error) / max(dt, cfg.derivative_dt_min_s)

        alpha = cfg.derivative_alpha
        d_filtered = alpha * raw_deriv + (1.0 - alpha) * self._state.prev_derivative

        p_term = cfg.kp * biased_error
        i_term = max(-cfg.integral_limit, min(cfg.integral_limit, cfg.ki * self._state.integral))
        d_term = cfg.kd * d_filtered

        target_wheel = max(0.0, min(100.0, 50.0 + p_term + i_term + d_term))
        delta = target_wheel - self._state.last_wheel
        if abs(delta) > cfg.max_wheel_step:
            wheel = self._state.last_wheel + math.copysign(cfg.max_wheel_step, delta)
        else:
            wheel = target_wheel
        wheel = max(0.0, min(100.0, wheel))

        self._state.prev_error = error
        self._state.prev_derivative = d_filtered
        self._state.last_wheel = wheel

        steer_norm = abs(wheel - 50.0) / 50.0
        curv_norm = cfg.curvature_speed_weight * abs(curvature)
        # Far-point preview affects speed only, so braking starts before the wheel turns.
        preview = float(lane.preview_turn) if math.isfinite(lane.preview_turn) else 0.0
        preview_norm = cfg.preview_speed_weight * max(0.0, preview)
        turn_factor = min(1.0, max(steer_norm, abs(error), curv_norm, preview_norm))

        if lane.status == TrackingStatus.LOST:
            speed = cfg.lost_lane_speed
        else:
            scaled = turn_factor ** cfg.speed_curve_power
            speed = cfg.max_speed - (cfg.max_speed - cfg.min_speed) * scaled

        speed = max(0.0, min(100.0, speed))
        self._last_debug = ControllerDebug(
            dt=dt,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            turn_factor=turn_factor,
        )
        return ControlCommand(wheel=wheel, speed=speed).clamped()
