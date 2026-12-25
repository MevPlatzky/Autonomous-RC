"""Offline unit tests for PhysicalCarBackend heartbeat, watchdog, E-stop, and cleanup."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
import threading
import time

import numpy as np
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
    clock: Callable[[], float],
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


def _only_neutral(transport: MockUdpTransport) -> bool:
    return all((pkt[9], pkt[10]) == (113, 128) for pkt, _ in transport.snapshot())


def _wait(predicate: Callable[[], bool], timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    return predicate()


@pytest.mark.parametrize("sender", ["heartbeat", "send_command"])
def test_send_error_faults_and_neutral_resumes_when_the_link_returns(
    default_config: AppConfig, sender: str, caplog: pytest.LogCaptureFixture
) -> None:
    cap = FakeVideoCapture(frames=[make_test_frame(1)], loop=True, read_delay_s=0.005)
    quick = replace(default_config, safety=replace(default_config.safety, stall_hold_s=0.1, stall_fault_s=0.2))
    backend, transport = _make_backend(quick, cap=cap, clock=time.monotonic)
    deliver = transport.send

    def broken(payload: bytes, address: tuple[str, int]) -> None:
        raise OSError(10051, "network unreachable")

    with backend:
        backend.send_command(ControlCommand(wheel=80.0, speed=100.0))
        transport.send = broken  # type: ignore[method-assign]
        if sender == "send_command":
            backend.send_command(ControlCommand(wheel=80.0, speed=100.0))  # must not raise
        assert _wait(lambda: backend.is_faulted)
        assert "network unreachable" in (backend.fault_reason or "")
        time.sleep(0.15)
        assert backend.link_ok is False
        assert sum("not sent" in r.message for r in caplog.records) == 1  # rate limited
        backend.emergency_stop()  # must not raise either
        assert backend.link_ok is False

        transport.clear()
        transport.send = deliver  # type: ignore[method-assign]
        assert _wait(lambda: len(transport.snapshot()) >= 3)  # the heartbeat thread is still alive
        assert backend.is_faulted and backend.link_ok and _only_neutral(transport)
    assert backend.link_ok is False  # closed: nothing can be delivered any more


class StubGrabber:
    """A camera that is always live, so only the command link decides."""

    is_connected, last_error = True, None

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def frame_age_ms(self) -> float:
        return 5.0

    def is_live(self, window_s: float) -> bool:
        return True


def _manual_backend(default_config: AppConfig) -> tuple[PhysicalCarBackend, MockUdpTransport, FakeClock]:
    """Heartbeat slowed to a standstill, so the test alone decides which packet fails and when."""
    clock = FakeClock()
    slow = replace(default_config, safety=replace(default_config.safety, stop_burst_interval_s=0.0))
    slow = replace(slow, safety=replace(slow.safety, heartbeat_interval_s=60.0))
    transport = MockUdpTransport()
    backend = PhysicalCarBackend(
        slow,
        udp_client=UdpCommandClient(slow, transport=transport, sleep_fn=lambda _: None),
        grabber=StubGrabber(),  # type: ignore[arg-type]
        battery_monitor=BatteryMonitor(slow.battery, clock=clock),
        clock=clock,
        sleep_fn=lambda _: None,
    )
    backend.open()
    assert _wait(lambda: len(transport.snapshot()) >= 1)  # the only heartbeat has passed
    return backend, transport, clock


def _broken(payload: bytes, address: tuple[str, int]) -> None:
    raise OSError(10051, "network unreachable")


DRIVE = ControlCommand(wheel=50.0, speed=100.0)


def test_isolated_send_failures_keep_driving_and_a_success_resets_the_counter(default_config: AppConfig) -> None:
    backend, transport, _ = _manual_backend(default_config)
    deliver = transport.send
    try:
        for failures in (1, 3, 8):  # the time without a sent packet counts, not the number of failures
            transport.send = _broken  # type: ignore[method-assign]
            for _ in range(failures):
                backend.send_command(DRIVE)
            assert backend.send_failures == failures and backend.stall_cause is None
            transport.send = deliver  # type: ignore[method-assign]
            transport.clear()
            backend.send_command(DRIVE)
            assert transport.snapshot()[-1][0][10] == default_config.throttle.max_effective_byte
            assert backend.send_failures == 0 and backend.link_ok and not backend.is_faulted
        assert backend.send_failures_total == 12
    finally:
        backend.close()


def test_failing_sends_hold_then_wait_then_resume(default_config: AppConfig) -> None:
    backend, transport, clock = _manual_backend(default_config)
    deliver = transport.send
    try:
        backend.send_command(DRIVE)
        transport.send = _broken  # type: ignore[method-assign]
        clock.advance(0.29)
        backend.send_command(DRIVE)
        assert backend.stall_cause is None and backend.last_command == DRIVE  # still within the hold time
        clock.advance(0.02)
        assert backend.stall_cause == "link" and backend.last_command == ControlCommand.stop()
        clock.advance(0.7)  # 1 s without a sent packet
        backend._control_tick()
        backend.send_command(DRIVE)
        assert not backend.is_faulted and not backend.armed

        transport.send = deliver  # type: ignore[method-assign]
        transport.clear()
        backend._control_tick()  # the first packet that gets through is neutral
        assert transport.snapshot() and _only_neutral(transport)
        backend.send_command(DRIVE)
        assert backend.armed and not _only_neutral(transport)
    finally:
        backend.close()


def test_link_silence_above_the_limit_is_a_latched_fault(default_config: AppConfig) -> None:
    backend, transport, clock = _manual_backend(default_config)
    deliver = transport.send
    try:
        transport.send = _broken  # type: ignore[method-assign]
        backend.send_command(DRIVE)
        clock.advance(3.4)
        backend._control_tick()
        assert not backend.is_faulted
        clock.advance(0.2)
        backend._control_tick()
        assert backend.is_faulted and "network unreachable" in (backend.fault_reason or "")

        transport.send = deliver  # type: ignore[method-assign]
        transport.clear()
        backend.send_command(DRIVE)  # a link that recovers now must not resume the drive by itself
        backend._control_tick()
        assert transport.snapshot() and _only_neutral(transport) and backend.is_faulted
    finally:
        backend.close()


class SilentCamera:
    """25 fps camera on the real clock; while `silent` is set, reading blocks and then fails."""

    def __init__(self) -> None:
        self.silent = threading.Event()
        self.capture = FakeVideoCapture(frame_fn=self._read)

    def _read(self, idx: int) -> tuple[bool, np.ndarray | None]:
        time.sleep(0.04)
        while self.silent.is_set():
            time.sleep(0.005)
        return True, make_test_frame(idx)


def _drive(backend: PhysicalCarBackend, seconds: float, until: Callable[[], bool] = lambda: False) -> None:
    """A control loop that wants to drive with every new picture."""
    last, deadline = -1, time.monotonic() + seconds
    while time.monotonic() < deadline and not until():
        packet = backend.wait_for_new_frame(last, timeout_s=0.02)
        if packet is not None:
            last = packet.frame_idx
            backend.send_command(DRIVE)


@pytest.fixture
def silent_car(default_config: AppConfig) -> Iterator[tuple[PhysicalCarBackend, SilentCamera, list[tuple[float, int]]]]:
    """Backend with the default limits, and a (time, throttle) log of everything it sends."""
    camera, log = SilentCamera(), []
    transport = MockUdpTransport()
    transport.send = lambda payload, _: log.append((time.monotonic(), payload[10]))  # type: ignore[method-assign]
    cfg = replace(default_config, safety=replace(default_config.safety, stop_burst_interval_s=0.0))
    backend = PhysicalCarBackend(
        cfg,
        udp_client=UdpCommandClient(cfg, transport=transport),
        grabber=LatestFrameGrabber("fake", capture_factory=lambda _: camera.capture),
        command_timeout_s=cfg.safety.stall_hold_s,
    )
    backend.open()
    yield backend, camera, log
    camera.silent.clear()
    backend.close()


def test_one_second_without_video_stops_the_car_and_driving_resumes_by_itself(
    silent_car: tuple[PhysicalCarBackend, SilentCamera, list[tuple[float, int]]],
) -> None:
    backend, camera, log = silent_car
    _drive(backend, 0.3)
    camera.silent.set()
    time.sleep(0.05)  # a picture that was already on its way
    last_picture = time.monotonic() - backend.frame_age_ms() / 1000.0
    _drive(backend, 1.0)
    assert backend.stall_cause == "video" and not backend.is_faulted
    held = max(t for t, throttle in log if throttle > 128) - last_picture
    assert 0.2 < held <= 0.31  # the last command is held, but never longer than the hold time
    waiting = [throttle for t, throttle in log if t > last_picture + 0.35]
    assert len(waiting) >= 8 and set(waiting) == {128}  # neutral is repeated

    camera.silent.clear()
    log.clear()
    _drive(backend, 2.0, until=lambda: any(throttle > 128 for _, throttle in log))
    assert log[-1][1] > 128 and backend.stall_cause is None


def test_estop_while_waiting_is_immediate_and_nothing_resumes(
    silent_car: tuple[PhysicalCarBackend, SilentCamera, list[tuple[float, int]]],
) -> None:
    backend, camera, log = silent_car
    _drive(backend, 0.2)
    camera.silent.set()
    assert _wait(lambda: backend.stall_cause == "video")
    started = time.monotonic()
    backend.emergency_stop()
    assert time.monotonic() - started < 0.1 and backend.is_estopped
    camera.silent.clear()
    log.clear()
    _drive(backend, 0.5)
    assert log and all(throttle == 128 for _, throttle in log) and backend.is_estopped


def test_camera_freeze_after_a_dropped_packet_still_stops_the_car(default_config: AppConfig) -> None:
    """One failed heartbeat used to kill the watchdog thread and leave the last throttle active."""
    clock = FakeClock()
    freeze = threading.Event()

    def frame_fn(idx: int):
        if idx == 0:
            return True, make_test_frame(0)
        freeze.wait(timeout=5.0)
        return False, None

    backend, transport = _make_backend(default_config, cap=FakeVideoCapture(frame_fn=frame_fn), clock=clock)
    deliver, failed = transport.send, threading.Event()

    def flaky(payload: bytes, address: tuple[str, int]) -> None:
        if threading.current_thread().name == "PhysicalCarControlLoop" and not failed.is_set():
            failed.set()
            raise OSError("one bad packet")
        deliver(payload, address)

    try:
        backend.open()
        transport.send = flaky  # type: ignore[method-assign]
        backend.send_command(ControlCommand(wheel=50.0, speed=100.0))
        assert failed.wait(1.0) and _wait(lambda: backend.send_failures == 0)
        assert not backend.is_faulted
        clock.advance(3.6)
        assert _wait(lambda: backend.is_faulted) and "timeout" in (backend.fault_reason or "")
        transport.clear()
        assert _wait(lambda: len(transport.snapshot()) >= 3) and _only_neutral(transport)
    finally:
        freeze.set()
        backend.close()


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

        clock.advance(3.4)  # long, but the stream may still come back
        assert _wait(lambda: backend.stall_cause == "video")
        time.sleep(0.05)
        assert not backend.is_faulted

        clock.advance(0.2)  # now past stall_fault_s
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
        assert _only_neutral(transport)

        # The burst may be lost, so neutral is repeated for as long as the fault lasts
        transport.clear()
        time.sleep(0.12)
        assert len(transport.snapshot()) >= 3 and _only_neutral(transport)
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
        time.sleep(0.05)
        assert _only_neutral(transport)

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
