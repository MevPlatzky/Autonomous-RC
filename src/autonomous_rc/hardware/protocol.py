"""Isolated UDP control protocol for the Tech FPV Wi-Fi RC car."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import socket
import threading
import time
from typing import Protocol

from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import ControlCommand


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


@dataclass(frozen=True)
class RawDriveCommand:
    """Encoded wire-level byte values for steering and throttle."""

    steering: int
    throttle: int


class UdpTransport(Protocol):
    """Minimal UDP transport seam enabling offline mock testing."""

    def send(self, payload: bytes, address: tuple[str, int]) -> None:
        """Send raw bytes to (ip, port)."""

    def close(self) -> None:
        """Idempotently close the underlying transport."""


class SocketUdpTransport:
    """Production UDP transport backed by a standard IPv4 datagram socket."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._closed = False

    def send(self, payload: bytes, address: tuple[str, int]) -> None:
        if not self._closed:
            self._sock.sendto(payload, address)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._sock.close()


class UdpCommandClient:
    """Encodes canonical ControlCommand values into 16-byte XOR-checksummed UDP packets."""

    def __init__(
        self,
        config: AppConfig,
        transport: UdpTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._address = (config.car.ip, config.car.control_port)
        self._base_packet = config.protocol.base_packet_bytes
        self._transport: UdpTransport = (
            transport if transport is not None else SocketUdpTransport()
        )
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._closed = False

    @property
    def neutral_raw(self) -> RawDriveCommand:
        return RawDriveCommand(
            steering=self._config.steering.center_byte,
            throttle=self._config.throttle.stop_byte,
        )

    def map_steering(self, wheel: float) -> int:
        """Map canonical wheel [0.0, 100.0] using center_byte trim and [min_byte, max_byte] stops."""
        cfg = self._config.steering
        clamped = max(0.0, min(100.0, float(wheel)))
        norm = (clamped - 50.0) / 50.0  # [-1.0 (left) .. 0.0 (straight) .. +1.0 (right)]
        sign = -1 if cfg.invert else 1
        max_offset = cfg.left_max_offset if norm < 0.0 else cfg.right_max_offset
        raw = round(cfg.center_byte + sign * norm * max_offset)
        return _clamp_int(int(raw), cfg.min_byte, cfg.max_byte)

    def map_throttle(self, speed: float) -> int:
        """Map canonical speed [0.0, 100.0] using stop_byte, min_effective_byte, and max_effective_byte."""
        cfg = self._config.throttle
        clamped = max(0.0, min(100.0, float(speed)))
        if clamped == 0.0:
            return cfg.stop_byte
        sign = -1 if cfg.invert else 1
        min_off = cfg.min_effective_byte - cfg.stop_byte
        max_off = cfg.max_effective_byte - cfg.stop_byte
        offset = min_off + (clamped / 100.0) * (max_off - min_off)
        return _clamp_int(int(round(cfg.stop_byte + sign * offset)), 0, 255)

    def map_reverse(self, speed: float) -> int:
        """Map [0, 100] to a reverse byte. The stop byte unless throttle.allow_reverse is set."""
        cfg = self._config.throttle
        clamped = max(0.0, min(100.0, float(speed)))
        if clamped == 0.0 or not cfg.allow_reverse:
            return cfg.stop_byte
        slow, fast = cfg.stop_byte - cfg.reverse_min_byte, cfg.stop_byte - cfg.reverse_max_byte
        sign = -1 if cfg.invert else 1
        return _clamp_int(int(round(cfg.stop_byte - sign * (slow + clamped / 100.0 * (fast - slow)))), 0, 255)

    def map_reverse_smoke_test(self) -> int:
        """Return the configured gentle reverse byte for manual smoke testing only."""
        cfg = self._config.throttle
        sign = -1 if cfg.invert else 1
        return _clamp_int(int(round(cfg.stop_byte - sign * cfg.reverse_test_offset)), 0, 255)

    def encode(self, command: ControlCommand) -> RawDriveCommand:
        """The bytes of a command. Everything that sends must use this, so that reverse is never read as forward."""
        safe = command.clamped()
        throttle = self.map_reverse(safe.speed) if safe.reverse else self.map_throttle(safe.speed)
        return RawDriveCommand(steering=self.map_steering(safe.wheel), throttle=throttle)

    def build_packet(self, steering: int, throttle: int) -> bytes:
        """Build a 16-byte UDP control packet with recomputed XOR checksum."""
        proto = self._config.protocol
        packet = bytearray(self._base_packet)
        packet[proto.steering_offset] = _clamp_int(int(steering), 0, 255)
        packet[proto.throttle_offset] = _clamp_int(int(throttle), 0, 255)
        checksum = 0
        for offset in proto.checksum_input_offsets:
            checksum ^= packet[offset]
        packet[proto.checksum_offset] = checksum
        return bytes(packet)

    def send_raw(self, steering: int, throttle: int) -> bytes:
        """Build and transmit a raw steering/throttle packet over UDP."""
        payload = self.build_packet(steering, throttle)
        with self._lock:
            if not self._closed:
                self._transport.send(payload, self._address)
        return payload

    def send_command(self, command: ControlCommand) -> tuple[RawDriveCommand, bytes]:
        """Clamp, map, and transmit a canonical ControlCommand."""
        raw = self.encode(command)
        payload = self.send_raw(raw.steering, raw.throttle)
        return raw, payload

    def send_stop_burst(self) -> list[bytes]:
        """Send repeated neutral-stop packets to survive UDP packet loss."""
        safety = self._config.safety
        neutral = self.neutral_raw
        sent: list[bytes] = []
        for idx in range(safety.stop_burst_count):
            sent.append(self.send_raw(neutral.steering, neutral.throttle))
            if idx < safety.stop_burst_count - 1 and safety.stop_burst_interval_s > 0:
                self._sleep_fn(safety.stop_burst_interval_s)
        return sent

    def close(self) -> None:
        """Idempotently close the underlying UDP transport."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._transport.close()
