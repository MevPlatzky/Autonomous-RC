"""Unit tests for BatteryMonitor runtime transitions, reset, and telemetry override."""

from __future__ import annotations

from autonomous_rc.config import BatteryConfig
from autonomous_rc.core.types import BatteryLevel
from autonomous_rc.hardware.battery import BatteryMonitor
from conftest import FakeClock


def test_battery_runtime_transitions_pause_and_reset() -> None:
    clock = FakeClock()
    monitor = BatteryMonitor(
        BatteryConfig(full_until_minutes=8.0, medium_until_minutes=14.0),
        clock=clock,
    )

    assert monitor.status() == BatteryLevel.FULL
    monitor.start()
    clock.advance(7.5 * 60.0)
    assert monitor.status() == BatteryLevel.FULL

    clock.advance(1.0 * 60.0)  # 8.5 min
    assert monitor.status() == BatteryLevel.MEDIUM

    monitor.pause()
    clock.advance(10.0 * 60.0)  # paused time must not count
    assert monitor.status() == BatteryLevel.MEDIUM

    monitor.start()
    clock.advance(6.0 * 60.0)  # 14.5 min active
    assert monitor.status() == BatteryLevel.EMPTY

    monitor.reset()
    assert monitor.status() == BatteryLevel.FULL
    assert monitor.elapsed_minutes() == 0.0


def test_battery_telemetry_provider_override_and_fallback() -> None:
    clock = FakeClock()
    override: BatteryLevel | None = BatteryLevel.EMPTY
    monitor = BatteryMonitor(
        BatteryConfig(full_until_minutes=8.0, medium_until_minutes=14.0),
        clock=clock,
        telemetry_provider=lambda: override,
    )

    assert monitor.status() == BatteryLevel.EMPTY
    override = None
    assert monitor.status() == BatteryLevel.FULL
