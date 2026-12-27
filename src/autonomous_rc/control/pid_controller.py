"""Discrete PID steering controller with adaptive cornering speed scheduling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from statistics import median
from typing import Protocol

from autonomous_rc.config import ControlConfig
from autonomous_rc.control.car_model import CarModel, CarParams
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus

_TURN_MEMORY_FRAMES = 5  # tracked frames whose median wheel defines "the turn we were in"
_SURE_CONFIDENCE = 0.2  # share of the picture rows with a dash, below which one frame may not undo a turn
_SURE_HOLD_S = 0.25  # how long the last clearly seen turn is kept through such frames
_ERROR_PER_RAD = 0.766  # lateral_error per radian of yaw near the image centre (focal_ratio / 0.5)
_HARD_TURN = 25.0  # wheel percent from the middle beyond which the map may not steer against the camera
_LONG_TURN_LOCK = 0.7  # share of full lock from which the wheel counts as "still in a hard turn"
_LOST_STOP_RAMP_S = 0.3  # after the hold window the car rolls to a stop within this time


@dataclass
class SteeringControllerState:
    """Mutable internal state of the closed-loop PID steering controller."""

    prev_error: float = 0.0
    integral: float = 0.0
    prev_derivative: float = 0.0
    last_timestamp: float | None = None
    last_wheel: float = 50.0


class SteeringHint(Protocol):
    """What the controller needs from the track map (see mapping.MapHint)."""

    @property
    def steer(self) -> float: ...  # wheel percent to add, > 0 right
    @property
    def speed_limit(self) -> float: ...  # percent
    @property
    def brake_share(self) -> float: ...  # [0, 1]
    @property
    def weight(self) -> float: ...  # [0, 1] trust in the map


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
        self._recent_wheels: deque[float] = deque(maxlen=_TURN_MEMORY_FRAMES)
        self._sure_at: float | None = None
        self._sure_offset = 0.0
        self._lost_since: float | None = None
        self._holding_turn = False
        self._lock_time = 0.0
        self._car = CarModel(CarParams.from_control(control_cfg))

    @property
    def holding_turn(self) -> bool:
        """True while a lost lane is being bridged by holding the last turn (coast-hold)."""
        return self._holding_turn

    def note_sent(self, command: ControlCommand) -> None:
        """Tell the delay compensation what was really sent, e.g. after a speed cap or while paused."""
        self._car.amend_last(command.wheel, command.speed)

    def _pending_yaw(self, now: float) -> float:
        """Yaw (rad, > 0 right) that commands already sent will still add to what the camera shows.

        The newest frame shows the car as it was before the last plant_delay_s of commands took
        effect. Without subtracting their effect the controller keeps adding steering to a turn
        that is already on its way, overshoots, and swings from lock to lock.
        """
        self._car.catch_up(now)
        return self._car.pending(now)[0].yaw

    def _planned_throttle(self, throttle: float, lock: float, lane: LaneEstimate, now: float) -> float:
        """Throttle that reaches the scheduled speed in time, and no faster than the seen road allows.

        `throttle` is what the normal schedule asks for. The car follows the throttle with a long lag, so
        waiting for it brakes too late after a fast straight and leaves the car slow after a turn.
        """
        cfg, car = self._cfg, self._car.params
        wanted = self._car.steady_speed(throttle, lock)
        pending, _, speed = self._car.pending(now)  # as the car will be when this command takes effect
        if cfg.sight_turn_speed_mps > 0.0 and lane.clear_ahead > 0.0:
            free = lane.clear_ahead * cfg.sight_camera_height_m - pending.distance - cfg.sight_margin_m
            # With a first-order lag the car needs lag * (speed difference) metres to slow down.
            wanted = min(wanted, cfg.sight_turn_speed_mps + max(0.0, free) / max(car.speed_tau_s, 0.05))
        net = wanted
        if cfg.speed_lead_s > 0.0:
            net = speed + (wanted - speed) * max(1.0, car.speed_tau_s / cfg.speed_lead_s)
        drag = car.static_drag_mps + lock * car.steer_drag_mps
        floor = min(throttle, cfg.speed_lead_floor)
        return max(floor, min(100.0, car.throttle_for(max(0.0, net + drag))))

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
        self._recent_wheels.clear()
        self._sure_at = None
        self._lost_since = None
        self._holding_turn = False
        self._lock_time = 0.0
        self._car.reset()

    def _held_turn(self) -> float:
        """Signed wheel offset of the turn being driven, or 0 when the car was going straight."""
        if not self._recent_wheels:
            return 0.0
        offset = median(self._recent_wheels) - 50.0
        return offset if abs(offset) * 2.0 >= self._cfg.lost_hold_min_turn else 0.0

    def compute(self, lane: LaneEstimate, timestamp: float, hint: SteeringHint | None = None) -> ControlCommand:
        """Compute a clamped forward-only ControlCommand using real clamped dt.

        `hint` is optional feedforward from the learned track map. The camera always wins: the hint
        adds a small bounded amount of steering, may lower the speed but never raise it, and is
        ignored while the lane is not being tracked. It never takes steering out of a hard turn.
        """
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
        biased_error = max(-1.0, min(1.0, error + edge_bias + (cfg.lane_bias if lane.valid else 0.0)))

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

        heading = float(lane.preview_heading) if lane.valid and math.isfinite(lane.preview_heading) else 0.0
        offset = p_term + i_term + d_term + cfg.preview_steer_gain * heading
        if cfg.delay_comp > 0.0:
            # A yaw of 1 rad moves the lookahead point by _ERROR_PER_RAD and the heading by 4/pi.
            pending = cfg.delay_comp * self._pending_yaw(ts)
            if lane.valid:
                seen = offset
                offset -= pending * (cfg.kp * _ERROR_PER_RAD + cfg.preview_steer_gain * 4.0 / math.pi)
                if abs(error) > cfg.delay_comp_keep_error and seen * error > 0.0:
                    offset = max(0.0, offset) if error > 0.0 else min(0.0, offset)
        if offset < 0.0:
            # The real car turns less per wheel percent to the left (smaller mechanical stop).
            offset *= cfg.left_steer_gain

        lost = lane.status == TrackingStatus.LOST
        hold_enabled = cfg.lost_hold_s > 0.0
        lost_for = 0.0
        self._holding_turn = False
        if not lost:
            self._lost_since = None
        elif self._lost_since is None:
            self._lost_since = ts
        else:
            lost_for = ts - self._lost_since
        if hold_enabled and lane.status != TrackingStatus.TRACKING:
            held = self._held_turn()
            if lost and held != 0.0 and 0.0 <= lost_for <= cfg.lost_hold_s:
                fade = 1.0 - (1.0 - cfg.lost_hold_decay) * lost_for / cfg.lost_hold_s
                offset = held * fade
                self._holding_turn = True
            elif not lost and held * offset >= 0.0 and abs(held) > abs(offset):
                offset = held  # coasting error decays toward zero; do not unwind the turn with it

        if cfg.coast_hold_turn > 0.0 and lane.valid:
            if lane.status == TrackingStatus.TRACKING and lane.confidence >= _SURE_CONFIDENCE:
                self._sure_at = ts
                self._sure_offset = max(-50.0, min(50.0, offset))
            elif self._sure_at is not None and 0.0 <= ts - self._sure_at <= _SURE_HOLD_S:
                turn = self._sure_offset
                towards_line = turn * error >= 0.0
                if towards_line and abs(turn) >= cfg.coast_hold_turn and offset * turn < turn * turn:
                    offset = turn  # nothing was really seen that asks for less turn or for the other side

        target_wheel = max(0.0, min(100.0, 50.0 + offset))
        trust = hint.weight if hint is not None and lane.status == TrackingStatus.TRACKING else 0.0
        if hint is not None and trust > 0.0:
            opposes_turn = hint.steer * offset < 0.0 and abs(offset) > _HARD_TURN
            target_wheel += 0.0 if opposes_turn else trust * hint.steer
        delta = target_wheel - self._state.last_wheel
        if abs(delta) > cfg.max_wheel_step:
            wheel = self._state.last_wheel + math.copysign(cfg.max_wheel_step, delta)
        else:
            wheel = target_wheel
        wheel = max(0.0, min(100.0, wheel))

        self._state.prev_error = error
        self._state.prev_derivative = d_filtered
        self._state.last_wheel = wheel
        if lane.status == TrackingStatus.TRACKING:
            self._recent_wheels.append(wheel)

        steer_norm = abs(wheel - 50.0) / 50.0
        curv_norm = cfg.curvature_speed_weight * abs(curvature)
        # Far-point preview affects speed only, so braking starts before the wheel turns.
        preview = float(lane.preview_turn) if math.isfinite(lane.preview_turn) else 0.0
        preview_norm = cfg.preview_speed_weight * max(0.0, preview)
        turn_factor = min(1.0, max(steer_norm, abs(error), curv_norm, preview_norm))

        if self._holding_turn:
            speed = cfg.lost_hold_speed
        elif lost:
            speed = cfg.lost_lane_speed
            if hold_enabled and not 0.0 <= lost_for <= cfg.lost_hold_s:
                over = lost_for - cfg.lost_hold_s
                speed *= max(0.0, 1.0 - over / _LOST_STOP_RAMP_S) if over > 0.0 else 0.0
        else:
            # Small errors on a straight must not brake; only demand above the deadband does.
            demand = max(0.0, turn_factor - cfg.speed_deadband) / (1.0 - cfg.speed_deadband)
            scaled = demand ** cfg.speed_curve_power
            speed = cfg.max_speed - (cfg.max_speed - cfg.min_speed) * scaled

        if speed > 0.0 and not lost:
            speed += cfg.turn_throttle_boost * steer_norm
            if cfg.speed_lead_s > 0.0 or cfg.sight_turn_speed_mps > 0.0:
                speed = self._planned_throttle(speed, steer_norm, lane, ts)
        # A wheel that stays near full lock means a hairpin; a short dip (one noisy frame) does not end it at once.
        self._lock_time = min(2.0 * cfg.long_turn_s, max(0.0, self._lock_time + (dt if steer_norm >= _LONG_TURN_LOCK else -2.0 * dt)))
        if cfg.long_turn_s > 0.0 and self._lock_time > cfg.long_turn_s:
            share = self._lock_time / cfg.long_turn_s - 1.0
            speed -= share * max(0.0, speed - cfg.long_turn_speed)
        if hint is not None and trust > 0.0:
            # Never below the throttle that still turns the car at this steering lock.
            floor = min(speed, cfg.min_speed + cfg.turn_throttle_boost * steer_norm)
            speed -= trust * hint.brake_share * max(0.0, speed - max(floor, hint.speed_limit))
        speed = max(0.0, min(100.0, speed))
        if cfg.delay_comp > 0.0:
            self._car.note(ts, wheel, speed)
        self._last_debug = ControllerDebug(
            dt=dt,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            turn_factor=turn_factor,
        )
        return ControlCommand(wheel=wheel, speed=speed).clamped()
