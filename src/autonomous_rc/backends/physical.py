"""Physical Wi-Fi FPV RC car backend with a 20 Hz heartbeat and a two-step fail-safe watchdog.

Silence means no new picture, or no packet that could be sent.
1. Silent for safety.stall_hold_s: WAITING. The heartbeat repeats neutral, everything stays open, and
   the backend accepts commands again by itself once pictures and sends are back.
2. Silent for safety.stall_fault_s without a break: FAULTED_STOPPED, latched until a new backend.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
import logging
import threading
import time

from autonomous_rc.config import AppConfig
from autonomous_rc.core.interfaces import CarBackend
from autonomous_rc.core.types import (
    BatteryLevel,
    ControlCommand,
    FramePacket,
    VideoMetadata,
)
from autonomous_rc.hardware.battery import BatteryMonitor
from autonomous_rc.hardware.protocol import RawDriveCommand, UdpCommandClient
from autonomous_rc.hardware.rtsp_reader import LatestFrameGrabber


LOG = logging.getLogger(__name__)
SEND_ERROR_LOG_INTERVAL_S = 2.0


class _BackendState(str, Enum):
    CLOSED = "CLOSED"
    OPEN_ARMED = "OPEN_ARMED"
    WAITING = "WAITING"
    ESTOPPED = "ESTOPPED"
    FAULTED_STOPPED = "FAULTED_STOPPED"


class PhysicalCarBackend(CarBackend):
    """CarBackend adapter composing UdpCommandClient, LatestFrameGrabber, and BatteryMonitor."""

    def __init__(
        self,
        config: AppConfig,
        udp_client: UdpCommandClient | None = None,
        grabber: LatestFrameGrabber | None = None,
        battery_monitor: BatteryMonitor | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        command_timeout_s: float | None = None,
    ) -> None:
        """Compose the hardware adapters.

        command_timeout_s: if set, the heartbeat stops repeating a command that the control loop
        has not refreshed for this long (e.g. a frozen UI thread while video keeps arriving) and
        sends neutral instead. None keeps the last command alive indefinitely.
        """
        if command_timeout_s is not None and command_timeout_s <= 0.0:
            raise ValueError("command_timeout_s must be > 0 or None")
        self._command_timeout_s = command_timeout_s
        self._command_time = float("-inf")
        self._config = config
        self._clock = clock
        self._sleep_fn = sleep_fn

        self._udp = (
            udp_client
            if udp_client is not None
            else UdpCommandClient(config, sleep_fn=sleep_fn)
        )
        self._grabber = (
            grabber
            if grabber is not None
            else LatestFrameGrabber(
                source=config.car.rtsp_url,
                clock=clock,
                connect_timeout_s=config.car.connect_timeout_s,
                rtsp_transport=config.car.rtsp_transport,
                ffmpeg_options=config.car.rtsp_ffmpeg_options,
                buffer_size=config.car.rtsp_buffer_size,
                decoder_threads=config.car.rtsp_decoder_threads,
                reopen_s=config.safety.stream_reopen_s,
                give_up_s=config.safety.stall_fault_s,
            )
        )
        self._battery = (
            battery_monitor
            if battery_monitor is not None
            else BatteryMonitor(config.battery, clock=clock)
        )

        self._lock = threading.Lock()  # state fields
        # Held around "check state + transmit", so no motion packet can follow a stop packet.
        # Lock order: _send_lock, then _lock.
        self._send_lock = threading.Lock()
        self._link_ok = True
        self._send_failures = 0  # in a row; any successful send resets it
        self._send_failures_total = 0
        self._send_error = ""
        self._last_send_ok = clock()
        self._released = False
        self._last_error_log = float("-inf")
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._state = _BackendState.CLOSED
        self._fault_reason: str | None = None
        self._stall_cause: str | None = None
        self._desired_command = ControlCommand.stop()
        self._desired_raw = self._udp.neutral_raw

    @property
    def is_faulted(self) -> bool:
        with self._lock:
            return self._state == _BackendState.FAULTED_STOPPED

    @property
    def is_estopped(self) -> bool:
        with self._lock:
            return self._state == _BackendState.ESTOPPED

    @property
    def fault_reason(self) -> str | None:
        with self._lock:
            return self._fault_reason

    @property
    def stall_cause(self) -> str | None:
        """Why the car is held in neutral until video and link are back ("video" / "link"), or None."""
        self._update_stall()
        with self._lock:
            return self._stall_cause if self._state == _BackendState.WAITING else None

    @property
    def armed(self) -> bool:
        """True while motion commands are accepted."""
        with self._lock:
            return self._state == _BackendState.OPEN_ARMED

    @property
    def link_ok(self) -> bool:
        """False if the newest packet could not be handed to the network (or the link is closed).

        True is not proof of arrival: UDP gives no acknowledgement.
        """
        with self._lock:
            return self._link_ok and not self._released

    @property
    def send_failures(self) -> int:
        """Failed sends in a row, up to now."""
        with self._lock:
            return self._send_failures

    @property
    def send_failures_total(self) -> int:
        """All failed sends since this backend was created."""
        with self._lock:
            return self._send_failures_total

    @property
    def last_command(self) -> ControlCommand:
        with self._lock:
            return self._desired_command

    @property
    def last_raw_command(self) -> RawDriveCommand:
        with self._lock:
            return self._desired_raw

    def open(self) -> None:
        """Start low-latency RTSP grabber, battery monitor, and 20 Hz control loop."""
        with self._lock:
            if self._state != _BackendState.CLOSED:
                return

        self._grabber.start()
        self._battery.start()
        self._stop_event.clear()

        neutral = self._udp.neutral_raw
        with self._lock:
            self._state = _BackendState.OPEN_ARMED
            self._fault_reason = None
            self._send_failures = 0
            self._last_send_ok = self._clock()
            self._desired_command = ControlCommand.stop()
            self._desired_raw = neutral

        self._thread = threading.Thread(
            target=self._control_loop,
            name="PhysicalCarControlLoop",
            daemon=True,
        )
        self._thread.start()

    def _control_loop(self) -> None:
        interval = self._config.safety.heartbeat_interval_s
        while not self._stop_event.is_set():
            wait_s = interval
            try:
                self._control_tick()
                wait_s = min(interval, self._hold_left_s() or interval)
            except Exception as exc:  # this thread is the watchdog: it must outlive any error
                LOG.exception("heartbeat tick failed")
                self._enter_fault(f"heartbeat error: {exc}")
            self._stop_event.wait(timeout=wait_s)

    def _hold_left_s(self) -> float:
        """Time until the newest picture is too old to drive on, so neutral is sent right then. 0: it is."""
        left = self._config.safety.stall_hold_s - self._grabber.frame_age_ms() / 1000.0
        return left + 0.001 if left > 0.0 else 0.0

    def _update_stall(self) -> None:
        """Enter WAITING when pictures or sends stopped, leave it when both are back."""
        hold_s = self._config.safety.stall_hold_s
        with self._lock:
            if self._state == _BackendState.OPEN_ARMED:
                if self._grabber.frame_age_ms() > hold_s * 1000.0:
                    self._stall_cause = "video"
                elif self._send_failures and self._clock() - self._last_send_ok > hold_s:
                    self._stall_cause = "link"
                else:
                    return
                self._state = _BackendState.WAITING
                self._desired_command = ControlCommand.stop()
                self._desired_raw = self._udp.neutral_raw
            elif self._state == _BackendState.WAITING:
                if self._send_failures == 0 and self._grabber.is_live(hold_s):
                    self._state = _BackendState.OPEN_ARMED  # still neutral until the next command

    def _silence_reason(self) -> str | None:
        """The reason for a FAULT if video or link have been silent for longer than stall_fault_s."""
        limit_s = self._config.safety.stall_fault_s
        age_ms = self._grabber.frame_age_ms()
        if age_ms > limit_s * 1000.0:
            error = self._grabber.last_error
            return f"video frame timeout ({age_ms:.0f} ms > {limit_s * 1000.0:.0f} ms)" + (f": {error}" if error else "")
        with self._lock:
            silence_s = self._clock() - self._last_send_ok
            if self._send_failures and silence_s > limit_s:
                return (
                    f"command link failed ({self._send_failures} in a row, {silence_s:.2f} s without a sent packet): "
                    f"{self._send_error}"
                )
        return None

    def _control_tick(self) -> None:
        with self._lock:
            state = self._state

        if state == _BackendState.CLOSED:
            return
        if state == _BackendState.FAULTED_STOPPED:
            self._send_neutral()  # the burst may have been lost: repeat until close()
            return

        reason = self._silence_reason()
        if reason is not None:
            self._trigger_fault(reason)
            return
        self._update_stall()

        with self._send_lock:
            with self._lock:
                if self._state == _BackendState.CLOSED:
                    return
                raw = self._desired_raw
                stale = (
                    self._command_timeout_s is not None
                    and self._clock() - self._command_time > self._command_timeout_s
                )
                if stale or self._state != _BackendState.OPEN_ARMED:
                    raw = self._udp.neutral_raw
            self._transmit(raw)

    def _transmit(self, raw: RawDriveCommand) -> bool:
        """Send one packet with _send_lock held. A network error never raises, it is only counted here."""
        try:
            self._udp.send_raw(raw.steering, raw.throttle)
        except OSError as exc:
            with self._lock:
                self._link_ok = False
                self._send_failures += 1
                self._send_failures_total += 1
                self._send_error = str(exc)
            now = time.monotonic()
            if now - self._last_error_log >= SEND_ERROR_LOG_INTERVAL_S:
                self._last_error_log = now
                LOG.warning("command packet was not sent: %s", exc)
            return False
        with self._lock:
            self._link_ok = True
            self._send_failures = 0
            self._last_send_ok = self._clock()
        return True

    def _send_neutral(self) -> bool:
        with self._send_lock:
            return self._transmit(self._udp.neutral_raw)

    def _stop_burst(self) -> None:
        """Repeated neutral packets; one failed packet does not cancel the rest."""
        safety = self._config.safety
        for idx in range(safety.stop_burst_count):
            self._send_neutral()
            if idx < safety.stop_burst_count - 1 and safety.stop_burst_interval_s > 0:
                self._sleep_fn(safety.stop_burst_interval_s)

    def _enter_fault(self, reason: str) -> bool:
        """Latch FAULTED_STOPPED. The heartbeat then repeats neutral until close()."""
        with self._lock:
            if self._state in {_BackendState.CLOSED, _BackendState.FAULTED_STOPPED}:
                return False
            self._state = _BackendState.FAULTED_STOPPED
            self._fault_reason = reason
            self._desired_command = ControlCommand.stop()
            self._desired_raw = self._udp.neutral_raw
            return True

    def _trigger_fault(self, reason: str) -> None:
        if self._enter_fault(reason):
            self._stop_burst()

    def read_frame(self) -> FramePacket | None:
        """Return the single freshest FramePacket from LatestFrameGrabber."""
        return self._grabber.get_latest()

    def wait_for_new_frame(self, last_frame_idx: int, timeout_s: float = 0.02) -> FramePacket | None:
        """Return a frame strictly newer than last_frame_idx, or None after timeout_s."""
        return self._grabber.wait_for_new_frame(last_frame_idx, timeout_s=timeout_s)

    def get_metadata(self) -> VideoMetadata:
        return self._grabber.get_metadata()

    def frame_age_ms(self) -> float:
        return self._grabber.frame_age_ms()

    def send_command(self, command: ControlCommand) -> None:
        """Clamp and transmit a canonical ControlCommand if OPEN_ARMED (ignored while WAITING).

        A send failure does not raise: see stall_cause, then is_faulted / fault_reason.
        """
        safe = command.clamped()
        raw = RawDriveCommand(
            steering=self._udp.map_steering(safe.wheel),
            throttle=self._udp.map_throttle(safe.speed),
        )
        self._send_if_armed(safe, raw)

    def _send_if_armed(self, command: ControlCommand, raw: RawDriveCommand) -> None:
        self._update_stall()
        with self._send_lock:
            with self._lock:
                if self._state != _BackendState.OPEN_ARMED:
                    return
                self._desired_command = command
                self._desired_raw = raw
                self._command_time = self._clock()
            self._transmit(raw)

    def send_reverse_smoke_test(self, wheel: float = 50.0) -> None:
        """Manual smoke-test reverse command; ignored when faulted, estopped, or closed."""
        safe_wheel = ControlCommand(wheel=wheel, speed=0.0).clamped().wheel
        raw = RawDriveCommand(
            steering=self._udp.map_steering(safe_wheel),
            throttle=self._udp.map_reverse_smoke_test(),
        )
        self._send_if_armed(ControlCommand(wheel=safe_wheel, speed=0.0), raw)

    def emergency_stop(self) -> None:
        """Immediately halt the car with repeated neutral-stop packets.

        Never raises on a network error; link_ok tells whether the last packet left this computer.
        """
        neutral = self._udp.neutral_raw
        with self._lock:
            if self._state != _BackendState.CLOSED:
                self._state = _BackendState.ESTOPPED
            self._desired_command = ControlCommand.stop()
            self._desired_raw = neutral
        self._stop_burst()

    def clear_emergency_stop(self) -> bool:
        """Re-arm from ESTOPPED to OPEN_ARMED only if the video stream is healthy."""
        with self._lock:
            if self._state != _BackendState.ESTOPPED:
                return False
            if (
                not self._grabber.is_connected
                or self._grabber.frame_age_ms() > self._config.safety.watchdog_timeout_ms
            ):
                return False
            self._state = _BackendState.OPEN_ARMED
            self._desired_command = ControlCommand.stop()
            self._desired_raw = self._udp.neutral_raw
            return True

    def get_battery_status(self) -> BatteryLevel:
        return self._battery.status()

    def reset_battery(self) -> None:
        self._battery.reset()

    def close(self) -> None:
        """Idempotently stop threads, dispatch safe stop burst, and release all resources."""
        with self._lock:
            already_closed = self._state == _BackendState.CLOSED
            self._state = _BackendState.CLOSED
            self._desired_command = ControlCommand.stop()
            self._desired_raw = self._udp.neutral_raw

        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

        if not already_closed:
            try:
                self._stop_burst()
            except Exception:
                LOG.exception("stop burst on close failed")
        with self._lock:
            self._released = True  # from here on nothing can reach the car

        try:
            self._battery.pause()
        except Exception:
            pass
        try:
            self._grabber.stop()
        except Exception:
            pass
        try:
            self._udp.close()
        except Exception:
            pass
