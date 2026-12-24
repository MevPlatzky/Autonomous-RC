"""Offline unit tests for PhysicalCarBackend heartbeat, watchdog, E-stop, and cleanup."""

from __future__ import annotations

from dataclasses import replace
import threading
import time

import pytest

from autonomous_rc.backends.physical import PhysicalCarBackend
from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import BatteryLevel, ControlCommand
from autonomous_rc.hardware.battery import BatteryMonitor
from autonomous_rc.hardware.protocol import UdpCommandClient
from autonomous_rc.hardware.rtsp_reader import LatestFrameGrabber
from conftest import FakeClock, FakeVideoCapture, MockUdpTransport, make_test_frame


def _fast_config(default_config: AppConfig) -> AppConfig:
    return replace(
        default_config,
        safety=replace(
            default_config.safety,
            heartbeat_interval_s=0.015,
            watchdog_timeout_ms=500.0,
            stop_burst_count=5,
            stop_burst_interval_s=0.0,
        ),
    )


def _make_backend(
    default_config: AppConfig,
    *,
    cap: FakeVideoCapture,
    clock: FakeClock,
    command_timeout_s: float | None = None,
) -> tuple[PhysicalCarBackend, MockUdpTransport]:
    cfg = _fast_config(default_config)
    transport = MockUdpTransport()
    udp = UdpCommandClient(cfg, transport=transport, sleep_fn=lambda _: None)
    grabber = LatestFrameGrabber(
        cfg.car.rtsp_url,
        capture_factory=lambda _: cap,
        clock=clock,
        connect_timeout_s=2.0,
    )
    battery = BatteryMonitor(cfg.battery, clock=clock)
    backend = PhysicalCarBackend(
        cfg,
        udp_client=udp,
        grabber=grabber,
        battery_monitor=battery,
        clock=clock,
        sleep_fn=lambda _: None,
        command_timeout_s=command_timeout_s,
    )
    return backend, transport


def test_heartbeat_keeps_resending_active_command(default_config: AppConfig) -> None:
    clock = FakeClock()
    cap = FakeVideoCapture(frames=[make_test_frame(1)], loop=True, read_delay_s=0.005)
    backend, transport = _make_backend(default_config, cap=cap, clock=clock)

    with backend:
        backend.send_command(ControlCommand(wheel=75.0, speed=100.0))
        transport.clear()
        time.sleep(0.08)
        packets = [pkt for pkt, _ in transport.snapshot()]
        assert len(packets) >= 3
        for pkt in packets:
            assert pkt[9] == 156  # 113 + 0.5 * 85
            assert pkt[10] == default_config.throttle.max_effective_byte  # max_effective_byte

    assert transport.closed is True


def test_stale_command_becomes_neutral_only_when_timeout_enabled(default_config: AppConfig) -> None:
    """Frozen control loop with live video: the heartbeat must not keep driving the car."""
    for timeout, expected_throttle in ((0.3, 128), (None, default_config.throttle.max_effective_byte)):
        clock = FakeClock()
        cap = FakeVideoCapture(frames=[make_test_frame(1)], loop=True, read_delay_s=0.005)
        backend, transport = _make_backend(default_config, cap=cap, clock=clock, command_timeout_s=timeout)
        with backend:
            backend.send_command(ControlCommand(wheel=75.0, speed=100.0))
            clock.advance(0.4)
            time.sleep(0.05)
            assert backend.is_faulted is False
            transport.clear()
            time.sleep(0.06)
            packets = [pkt for pkt, _ in transport.snapshot()]
            assert packets and all(pkt[10] == expected_throttle for pkt in packets)
            if timeout is not None:
                assert all(pkt[9] == 113 for pkt in packets)
                backend.send_command(ControlCommand(wheel=50.0, speed=100.0))
                assert transport.snapshot()[-1][0][10] == default_config.throttle.max_effective_byte


def test_watchdog_triggers_stop_burst_on_frame_stall(default_config: AppConfig) -> None:
    clock = FakeClock()
    stall_event = threading.Event()

    def frame_fn(idx: int):
        if idx == 0:
            return True, make_test_frame(0)
        stall_event.wait(timeout=2.0)
        return False, None

    cap = FakeVideoCapture(frame_fn=frame_fn)
    backend, transport = _make_backend(default_config, cap=cap, clock=clock)

    try:
        backend.open()
        backend.send_command(ControlCommand(wheel=50.0, speed=100.0))
        transport.clear()

        # Advance fake clock past 500 ms watchdog threshold without delivering new frames
        clock.advance(0.6)
        deadline = time.monotonic() + 1.0
        while not backend.is_faulted and time.monotonic() < deadline:
            time.sleep(0.01)

        assert backend.is_faulted is True
        assert backend.fault_reason is not None
        assert "timeout" in backend.fault_reason.lower()

        packets = [pkt for pkt, _ in transport.snapshot()]
        assert len(packets) >= 5
        assert all(pkt[9] == 113 and pkt[10] == 128 for pkt in packets[-5:])

        # Faulted backend must refuse new forward or reverse motion
        transport.clear()
        backend.send_command(ControlCommand(wheel=80.0, speed=100.0))
        backend.send_reverse_smoke_test(wheel=20.0)
        assert transport.snapshot() == []
    finally:
        stall_event.set()
        backend.close()


def test_emergency_stop_rearm_reverse_and_battery_reset(default_config: AppConfig) -> None:
    clock = FakeClock()
    cap = FakeVideoCapture(frames=[make_test_frame(1)], loop=True, read_delay_s=0.005)
    backend, transport = _make_backend(default_config, cap=cap, clock=clock)

    with backend:
        backend.send_reverse_smoke_test(wheel=50.0)
        assert backend.last_raw_command.throttle == 118

        transport.clear()
        backend.emergency_stop()
        assert backend.is_estopped is True
        burst = [pkt for pkt, _ in transport.snapshot()]
        assert len(burst) >= 5
        assert all(pkt[9] == 113 and pkt[10] == 128 for pkt in burst)

        # Cannot move while ESTOPPED
        transport.clear()
        backend.send_command(ControlCommand(wheel=50.0, speed=80.0))
        assert transport.snapshot() == []

        assert backend.clear_emergency_stop() is True
        assert backend.is_estopped is False
        backend.send_command(ControlCommand(wheel=50.0, speed=100.0))
        assert backend.last_raw_command.throttle == default_config.throttle.max_effective_byte

        assert backend.get_battery_status() == BatteryLevel.FULL
        backend.reset_battery()
        assert backend.get_battery_status() == BatteryLevel.FULL


def test_context_manager_sends_stop_burst_on_unhandled_exception(default_config: AppConfig) -> None:
    clock = FakeClock()
    cap = FakeVideoCapture(frames=[make_test_frame(1)], loop=True, read_delay_s=0.005)
    backend, transport = _make_backend(default_config, cap=cap, clock=clock)

    with pytest.raises(RuntimeError, match="control crash"):
        with backend:
            backend.send_command(ControlCommand(wheel=90.0, speed=100.0))
            transport.clear()
            raise RuntimeError("control crash")

    tail = [pkt for pkt, _ in transport.snapshot()]
    assert len(tail) >= 5
    assert all(pkt[9] == 113 and pkt[10] == 128 for pkt in tail[-5:])
    assert transport.closed is True
