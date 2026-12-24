"""Offline unit tests for PidSpeedController."""

from __future__ import annotations

from dataclasses import replace

from autonomous_rc.config import AppConfig
from autonomous_rc.control import PidSpeedController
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
