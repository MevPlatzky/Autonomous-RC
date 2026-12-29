"""Offline unit tests for PidSpeedController."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control import PidSpeedController
from autonomous_rc.control.car_model import CarParams
from autonomous_rc.perception import LaneEstimate, TrackingStatus


def _lane(
    error: float,
    *,
    curvature: float = 0.0,
    status: TrackingStatus = TrackingStatus.TRACKING,
) -> LaneEstimate:
    return LaneEstimate(
        status=status,
        valid=status != TrackingStatus.LOST,
        lateral_error=error,
        curvature=curvature,
        confidence=1.0 if status == TrackingStatus.TRACKING else 0.0,
        lookahead_point=(320, 240) if status != TrackingStatus.LOST else None,
        centerline_points=((320, 200), (320, 350)) if status != TrackingStatus.LOST else (),
        roi_box=(0, 200, 640, 350),
        matched_scanlines=6 if status == TrackingStatus.TRACKING else 0,
        total_scanlines=8,
        profile_name="dark_mat_white_dash",
    )


def test_steering_direction_and_zero_error(default_config: AppConfig) -> None:
    ctrl = PidSpeedController(default_config.control)
    straight = ctrl.compute(_lane(0.0), timestamp=0.0)
    assert abs(straight.wheel - 50.0) < 1e-6
    assert abs(straight.speed - default_config.control.max_speed) < 1e-6

    ctrl.reset()
    right = ctrl.compute(_lane(0.4), timestamp=0.0)
    assert right.wheel > 50.0

    ctrl.reset()
    left = ctrl.compute(_lane(-0.4), timestamp=0.0)
    assert left.wheel < 50.0


def test_real_dt_clamping(default_config: AppConfig) -> None:
    ctrl = PidSpeedController(default_config.control)
    ctrl.compute(_lane(0.0), timestamp=10.0)
    assert ctrl.last_debug is not None
    assert ctrl.last_debug.dt == default_config.control.nominal_dt_s

    # Tiny dt -> clamped to dt_min_s
    ctrl.compute(_lane(0.1), timestamp=10.0001)
    assert ctrl.last_debug.dt == default_config.control.dt_min_s

    # Huge stall dt -> clamped to dt_max_s
    ctrl.compute(_lane(0.2), timestamp=15.0)
    assert ctrl.last_debug.dt == default_config.control.dt_max_s


def test_integral_anti_windup_and_bounds(default_config: AppConfig) -> None:
    cfg = replace(default_config.control, kp=10.0, ki=5.0, kd=0.0, integral_limit=12.0, max_wheel_step=100.0)
    ctrl = PidSpeedController(cfg)
    for i in range(100):
        cmd = ctrl.compute(_lane(1.0), timestamp=i * 0.1)
        assert 0.0 <= cmd.wheel <= 100.0
        assert 0.0 <= cmd.speed <= 100.0
    assert ctrl.last_debug is not None
    assert abs(ctrl.last_debug.i_term) <= cfg.integral_limit + 1e-6


def test_adaptive_cornering_slowdown_and_no_reverse(default_config: AppConfig) -> None:
    ctrl = PidSpeedController(default_config.control)
    straight = ctrl.compute(_lane(0.0, curvature=0.0), timestamp=0.0)
    ctrl.reset()
    sharp = ctrl.compute(_lane(0.9, curvature=0.9), timestamp=0.0)
    assert sharp.speed < straight.speed
    assert sharp.speed >= default_config.control.min_speed
    assert sharp.speed >= 0.0


def test_lost_lane_uses_safe_speed_and_decays_integral(default_config: AppConfig) -> None:
    ctrl = PidSpeedController(default_config.control)
    ctrl.compute(_lane(0.8), timestamp=0.0)
    i_before = ctrl.state.integral
    cmd = ctrl.compute(_lane(0.0, status=TrackingStatus.LOST), timestamp=0.04)
    assert cmd.speed == default_config.control.lost_lane_speed
    assert abs(ctrl.state.integral) <= abs(i_before)

    ctrl.reset()
    assert ctrl.state.integral == 0.0
    assert ctrl.state.last_timestamp is None


def test_preview_slows_down_while_wheel_is_still_straight(default_config: AppConfig) -> None:
    ctrl = PidSpeedController(default_config.control)
    cruise = ctrl.compute(_lane(0.0), timestamp=0.0)
    ctrl.reset()
    braking = ctrl.compute(replace(_lane(0.0), preview_turn=1.0), timestamp=0.0)
    assert braking.wheel == cruise.wheel == 50.0
    assert braking.speed < cruise.speed


def test_edge_bias_pushes_wheel_without_derivative_kick(default_config: AppConfig) -> None:
    ctrl = PidSpeedController(default_config.control)
    ctrl.compute(_lane(0.0), timestamp=0.0)
    pushed = ctrl.compute(replace(_lane(0.0), edge_bias=0.1), timestamp=0.04)
    assert ctrl.last_debug is not None
    assert abs(pushed.wheel - (50.0 + 0.1 * default_config.control.kp)) < 1e-6
    assert ctrl.last_debug.d_term == 0.0


def test_wifi_burst_does_not_kick_derivative(default_config: AppConfig) -> None:
    """Two frames 2 ms apart must not produce a larger D kick than a normal 20 ms step."""
    kicks = []
    for gap in (0.002, 0.020):
        ctrl = PidSpeedController(default_config.control)
        ctrl.compute(_lane(0.0), timestamp=1.0)
        ctrl.compute(_lane(0.05), timestamp=1.0 + gap)
        assert ctrl.last_debug is not None
        kicks.append(ctrl.last_debug.d_term)
    assert abs(kicks[0] - kicks[1]) < 1e-6


def _hold_control(cfg: AppConfig):  # noqa: ANN202
    return replace(
        cfg.control, lost_hold_s=0.4, lost_hold_decay=0.7, lost_hold_speed=40.0, max_wheel_step=100.0, ki=0.0, kd=0.0
    )


def _drive_then_lose(ctrl: PidSpeedController, error: float, times: list[float]) -> list[tuple[float, float, bool]]:
    for i in range(8):
        ctrl.compute(_lane(error), timestamp=i * 0.04)
    out = []
    for t in times:
        cmd = ctrl.compute(_lane(0.0, status=TrackingStatus.LOST), timestamp=0.32 + t)
        out.append((cmd.wheel, cmd.speed, ctrl.holding_turn))
    return out


def test_lost_mid_turn_holds_direction_then_stops(default_config: AppConfig) -> None:
    for error in (0.8, -0.8):
        ctrl = PidSpeedController(_hold_control(default_config))
        start, mid, end, after, stopped = _drive_then_lose(ctrl, error, [0.0, 0.2, 0.39, 0.5, 1.0])
        side = 1.0 if error > 0 else -1.0
        assert start[2] and mid[2] and end[2] and not after[2] and not stopped[2]
        assert side * (start[0] - 50.0) >= side * (mid[0] - 50.0) >= side * (end[0] - 50.0) > 0.0
        assert end[1] == 40.0
        assert after[1] < default_config.control.lost_lane_speed
        assert stopped[:2] == (50.0, 0.0)


def test_lost_on_a_straight_never_invents_a_turn(default_config: AppConfig) -> None:
    ctrl = PidSpeedController(_hold_control(default_config))
    for i in range(8):
        # One noisy frame right before the loss is not a turn.
        ctrl.compute(_lane(0.9 if i == 7 else 0.01), timestamp=i * 0.04)
    for i in range(20):
        cmd = ctrl.compute(_lane(0.0, status=TrackingStatus.LOST), timestamp=0.32 + i * 0.04)
        assert not ctrl.holding_turn
        assert abs(cmd.wheel - 50.0) < 1e-6
    assert cmd.speed == 0.0


def test_hold_is_time_based_and_cleared_by_reset_and_reacquisition(default_config: AppConfig) -> None:
    ctrl = PidSpeedController(_hold_control(default_config))
    # A slow camera (two frames) must expire the window exactly like a fast one.
    assert [h for _, _, h in _drive_then_lose(ctrl, 0.8, [0.0, 0.45])] == [True, False]
    ctrl.compute(_lane(0.0), timestamp=1.0)
    assert not ctrl.holding_turn
    _drive_then_lose(ctrl, 0.8, [0.0])
    ctrl.reset()
    assert not ctrl.holding_turn
    ctrl.compute(_lane(0.0, status=TrackingStatus.LOST), timestamp=5.0)
    assert not ctrl.holding_turn


def test_coasting_does_not_unwind_a_turn_when_hold_is_enabled(default_config: AppConfig) -> None:
    ctrl = PidSpeedController(_hold_control(default_config))
    for i in range(8):
        turning = ctrl.compute(_lane(0.8), timestamp=i * 0.04)
    coast = ctrl.compute(_lane(0.2, status=TrackingStatus.COASTING), timestamp=0.32)
    assert coast.wheel == turning.wheel


def test_left_gain_compensates_the_weaker_left_lock(default_config: AppConfig) -> None:
    cfg = replace(default_config.control, kp=100.0, ki=0.0, kd=0.0, left_steer_gain=1.6, max_wheel_step=100.0)
    right = PidSpeedController(cfg).compute(_lane(0.2), timestamp=0.0)
    left = PidSpeedController(cfg).compute(_lane(-0.2), timestamp=0.0)
    assert abs((right.wheel - 50.0) - 20.0) < 1e-6
    assert abs((50.0 - left.wheel) - 32.0) < 1e-6


def test_deadband_keeps_full_speed_for_small_errors_only(default_config: AppConfig) -> None:
    cfg = replace(default_config.control, kp=50.0, kd=0.0, speed_deadband=0.2, speed_curve_power=1.0)
    small = PidSpeedController(cfg).compute(_lane(0.1), timestamp=0.0)
    large = PidSpeedController(cfg).compute(_lane(0.6), timestamp=0.0)
    full = PidSpeedController(cfg).compute(_lane(1.0), timestamp=0.0)
    assert small.speed == cfg.max_speed
    assert cfg.min_speed < large.speed < cfg.max_speed
    assert abs(full.speed - cfg.min_speed) < 1e-6


def _compensated(default_config: AppConfig, gain: float) -> PidSpeedController:
    return PidSpeedController(replace(default_config.control, kp=80.0, kd=0.0, ki=0.0, max_wheel_step=100.0, delay_comp=gain))


def test_delay_compensation_unwinds_a_turn_that_is_already_on_its_way(default_config: AppConfig) -> None:
    """The camera still shows the old error, but the commands in flight will already remove part of it."""
    plain, comp = _compensated(default_config, 0.0), _compensated(default_config, 1.0)
    for sign, side in ((1.0, 1.0), (-1.0, -1.0)):
        plain.reset(), comp.reset()
        wheels = [
            (plain.compute(_lane(0.3 * sign), i * 0.04).wheel, comp.compute(_lane(0.3 * sign), i * 0.04).wheel)
            for i in range(20)
        ]
        assert wheels[0][0] == wheels[0][1]  # nothing has been sent yet
        assert abs(wheels[-1][1] - 50.0) < 0.9 * abs(wheels[-1][0] - 50.0)
        assert (wheels[-1][1] - 50.0) * side > 0.0  # softer, never the opposite way


def test_delay_compensation_uses_what_was_really_sent(default_config: AppConfig) -> None:
    driven, parked = _compensated(default_config, 1.0), _compensated(default_config, 1.0)
    for i in range(20):
        a = driven.compute(_lane(0.3), i * 0.04)
        b = parked.compute(_lane(0.3), i * 0.04)
        parked.note_sent(replace(b, speed=0.0))  # paused: the car does not turn
    assert abs(b.wheel - 74.0) < 1e-6 and a.wheel < b.wheel


def test_delay_compensation_forgets_the_past_on_reset_and_after_a_stall(default_config: AppConfig) -> None:
    ctrl = _compensated(default_config, 1.0)
    fresh = ctrl.compute(_lane(0.2), 0.0).wheel
    for i in range(20):
        ctrl.compute(_lane(0.9), 0.04 * i)
    ctrl.reset()
    assert ctrl.compute(_lane(0.2), 0.0).wheel == fresh
    wheel = ctrl.compute(_lane(0.2), 30.0).wheel  # a 30 s gap must neither hang nor explode
    assert 0.0 <= wheel <= 100.0


def test_turn_throttle_boost_adds_power_only_in_turns(default_config: AppConfig) -> None:
    cfg = replace(default_config.control, min_speed=40.0, max_speed=40.0, turn_throttle_boost=20.0, max_wheel_step=100.0)
    ctrl = PidSpeedController(cfg)
    assert ctrl.compute(_lane(0.0), 0.0).speed == 40.0
    ctrl.reset()
    assert ctrl.compute(_lane(1.0), 0.0).speed > 55.0
    assert ctrl.compute(_lane(0.0, status=TrackingStatus.LOST), 0.04).speed <= cfg.lost_lane_speed


def test_seen_road_limits_the_speed_and_unknown_road_does_not(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/config.live_v4.yaml").control

    def cruise(clear_ahead: float) -> float:
        ctrl = PidSpeedController(cfg)
        lane = replace(_lane(0.0), clear_ahead=clear_ahead)
        return [ctrl.compute(lane, i * 0.04).speed for i in range(100)][-1]

    assert cruise(0.0) == cfg.max_speed  # nothing seen to judge by: the normal schedule
    near, middle, far = cruise(2.0), cruise(4.0), cruise(6.0)
    assert 0.0 < near < middle < far < cfg.max_speed


def test_speed_lead_brakes_harder_when_fast_and_pushes_when_slow(repo_root: Path) -> None:
    base = load_config(repo_root / "configs/config.live_v4.yaml").control
    cfg = replace(base, sight_turn_speed_mps=0.0, speed_lead_s=0.4, speed_lead_floor=5.0, max_speed=30.0)
    plain = PidSpeedController(replace(cfg, speed_lead_s=0.0))
    lead = PidSpeedController(cfg)
    turn = replace(_lane(0.0), preview_turn=1.0)
    assert lead.compute(_lane(0.0), 0.0).speed > plain.compute(_lane(0.0), 0.0).speed  # standing still
    for i in range(1, 100):
        lead.compute(_lane(0.0), i * 0.04)
        plain.compute(_lane(0.0), i * 0.04)
    slow, normal = lead.compute(turn, 4.0).speed, plain.compute(turn, 4.0).speed
    assert cfg.speed_lead_floor <= slow < normal


def test_car_model_follows_the_measured_curve_both_ways(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/config.live_v4.yaml")
    params = CarParams.from_control(cfg.control)
    low, high = cfg.throttle.min_effective_byte, cfg.throttle.max_effective_byte
    for byte, speed in cfg.throttle.speed_curve:
        percent = 100.0 * (byte - low) / (high - low)
        assert params.gross_speed(percent) == pytest.approx(speed)
        assert params.throttle_for(speed) == pytest.approx(percent)


def _turn_then_lose_sight(default_config: AppConfig, hold: float, seen: float = 0.6, frames: int = 8) -> list[float]:
    """Wheel while the line is gone right after a hard turn began; the turn already sent is still on its way."""
    control = replace(
        default_config.control, kp=60.0, ki=0.0, kd=0.0, max_wheel_step=60.0, delay_comp=1.3, coast_hold_turn=hold
    )
    ctrl = PidSpeedController(control)
    for i in range(4):
        ctrl.compute(_lane(seen), timestamp=i * 0.04)
    return [
        ctrl.compute(_lane(0.08 * seen, status=TrackingStatus.COASTING), timestamp=(4 + i) * 0.04).wheel for i in range(frames)
    ]


def test_short_loss_of_sight_does_not_turn_the_wheel_to_the_other_side(default_config: AppConfig) -> None:
    assert min(_turn_then_lose_sight(default_config, 0.0)) < 50.0  # the fault of the first real v7 drive
    held = _turn_then_lose_sight(default_config, 12.0)
    assert min(held[:6]) > 60.0
    mirrored = _turn_then_lose_sight(default_config, 12.0, seen=-0.6)
    assert max(mirrored[:6]) < 40.0


def test_turn_kept_without_sight_ends_after_a_quarter_second(default_config: AppConfig) -> None:
    wheels = _turn_then_lose_sight(default_config, 12.0, frames=12)
    assert wheels[5] > 60.0 and abs(wheels[-1] - 50.0) < 12.0


def test_delay_compensation_never_steers_away_from_a_far_line(default_config: AppConfig) -> None:
    def last_wheel(keep_error: float) -> float:
        control = replace(
            default_config.control, kp=60.0, ki=0.0, kd=0.0, max_wheel_step=100.0, delay_comp=1.5,
            plant_delay_s=0.4, plant_curvature_right=40.0, plant_speed_mps=1.0, delay_comp_keep_error=keep_error,
        )
        ctrl = PidSpeedController(control)
        return min(ctrl.compute(_lane(0.9), timestamp=i * 0.04).wheel for i in range(40))

    assert last_wheel(1.0) < 50.0
    assert last_wheel(0.7) >= 50.0


def _speeds_in_turn(default_config: AppConfig, frames: int, long_turn_s: float) -> list[float]:
    control = replace(
        default_config.control, kp=100.0, ki=0.0, kd=0.0, max_wheel_step=100.0, long_turn_s=long_turn_s, long_turn_speed=10.0
    )
    ctrl = PidSpeedController(control)
    return [ctrl.compute(_lane(0.9), timestamp=i * 0.04).speed for i in range(frames)]


def test_only_a_long_turn_slows_the_car_down(default_config: AppConfig) -> None:
    off, on = (_speeds_in_turn(default_config, 40, s) for s in (0.0, 0.24))
    assert on[:6] == off[:6]  # a short turn keeps its speed
    assert on[9] < off[9] and on[-1] == pytest.approx(10.0)
    assert all(a >= b for a, b in zip(on, on[1:]))  # slows down smoothly


def test_speed_returns_after_a_long_turn(default_config: AppConfig) -> None:
    control = replace(
        default_config.control, kp=100.0, ki=0.0, kd=0.0, max_wheel_step=100.0, long_turn_s=0.24, long_turn_speed=10.0
    )
    ctrl = PidSpeedController(control)
    for i in range(40):
        ctrl.compute(_lane(0.9), timestamp=i * 0.04)
    speeds = [ctrl.compute(_lane(0.0), timestamp=(40 + i) * 0.04).speed for i in range(8)]
    assert speeds[-1] == pytest.approx(control.max_speed)
