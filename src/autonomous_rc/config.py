"""Typed YAML configuration loader with strict validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CarConfig:
    ip: str
    control_port: int
    rtsp_url: str
    rtsp_substream_candidates: tuple[str, ...]
    rtsp_transport: str
    rtsp_ffmpeg_options: str
    rtsp_buffer_size: int
    connect_timeout_s: float


@dataclass(frozen=True)
class ProtocolConfig:
    base_packet_hex: str
    steering_offset: int
    throttle_offset: int
    checksum_offset: int
    checksum_input_offsets: tuple[int, ...]

    @property
    def base_packet_bytes(self) -> bytes:
        return bytes.fromhex(self.base_packet_hex)


@dataclass(frozen=True)
class SteeringConfig:
    center_byte: int
    left_max_offset: int
    right_max_offset: int
    step_percent: float
    invert: bool


@dataclass(frozen=True)
class ThrottleConfig:
    stop_byte: int
    forward_min_offset: int
    forward_max_offset: int
    reverse_test_offset: int
    invert: bool


@dataclass(frozen=True)
class SafetyConfig:
    heartbeat_interval_s: float
    watchdog_timeout_ms: float
    stop_burst_count: int
    stop_burst_interval_s: float


@dataclass(frozen=True)
class BatteryConfig:
    full_until_minutes: float
    medium_until_minutes: float


@dataclass(frozen=True)
class SmokeTestConfig:
    default_clip_duration_s: float
    output_dir: str
    display_width: int
    display_height: int
    default_forward_speed: float


@dataclass(frozen=True)
class VideoFileConfig:
    fallback_fps: float


@dataclass(frozen=True)
class AppConfig:
    car: CarConfig
    protocol: ProtocolConfig
    steering: SteeringConfig
    throttle: ThrottleConfig
    safety: SafetyConfig
    battery: BatteryConfig
    smoke_test: SmokeTestConfig
    video_file: VideoFileConfig


def _require_section(data: dict[str, Any], name: str) -> dict[str, Any]:
    section = data.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid config section '{name}'")
    return section


def _require_non_empty_str(section: dict[str, Any], key: str, section_name: str) -> str:
    val = section.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"'{section_name}.{key}' must be a non-empty string")
    return val.strip()


def _require_int(section: dict[str, Any], key: str, section_name: str) -> int:
    val = section.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"'{section_name}.{key}' must be an integer")
    return val


def _require_float(section: dict[str, Any], key: str, section_name: str) -> float:
    val = section.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"'{section_name}.{key}' must be a number")
    return float(val)


def _require_bool(section: dict[str, Any], key: str, section_name: str) -> bool:
    val = section.get(key)
    if not isinstance(val, bool):
        raise ValueError(f"'{section_name}.{key}' must be a boolean")
    return val


def _parse_car(raw: dict[str, Any]) -> CarConfig:
    sec = _require_section(raw, "car")
    ip = _require_non_empty_str(sec, "ip", "car")
    control_port = _require_int(sec, "control_port", "car")
    if not (1 <= control_port <= 65535):
        raise ValueError("'car.control_port' must be in range 1..65535")

    rtsp_url = _require_non_empty_str(sec, "rtsp_url", "car")
    candidates_raw = sec.get("rtsp_substream_candidates")
    if (
        not isinstance(candidates_raw, list)
        or not candidates_raw
        or not all(isinstance(u, str) and u.strip() for u in candidates_raw)
    ):
        raise ValueError(
            "'car.rtsp_substream_candidates' must be a non-empty list of non-empty strings"
        )
    candidates = tuple(u.strip() for u in candidates_raw)

    rtsp_transport = _require_non_empty_str(sec, "rtsp_transport", "car").lower()
    if rtsp_transport not in {"udp", "tcp"}:
        raise ValueError("'car.rtsp_transport' must be 'udp' or 'tcp'")

    rtsp_ffmpeg_options = sec.get("rtsp_ffmpeg_options", "")
    if not isinstance(rtsp_ffmpeg_options, str):
        raise ValueError("'car.rtsp_ffmpeg_options' must be a string")

    rtsp_buffer_size = _require_int(sec, "rtsp_buffer_size", "car")
    if rtsp_buffer_size < 1:
        raise ValueError("'car.rtsp_buffer_size' must be >= 1")

    connect_timeout_s = _require_float(sec, "connect_timeout_s", "car")
    if connect_timeout_s <= 0:
        raise ValueError("'car.connect_timeout_s' must be > 0")

    return CarConfig(
        ip=ip,
        control_port=control_port,
        rtsp_url=rtsp_url,
        rtsp_substream_candidates=candidates,
        rtsp_transport=rtsp_transport,
        rtsp_ffmpeg_options=rtsp_ffmpeg_options,
        rtsp_buffer_size=rtsp_buffer_size,
        connect_timeout_s=connect_timeout_s,
    )


def _parse_protocol(raw: dict[str, Any]) -> ProtocolConfig:
    sec = _require_section(raw, "protocol")
    base_packet_hex = _require_non_empty_str(sec, "base_packet_hex", "protocol")
    try:
        packet_bytes = bytes.fromhex(base_packet_hex)
    except ValueError as exc:
        raise ValueError(f"'protocol.base_packet_hex' is invalid hex: {exc}") from exc
    if len(packet_bytes) != 16:
        raise ValueError(
            f"'protocol.base_packet_hex' must decode to exactly 16 bytes (got {len(packet_bytes)})"
        )

    steering_offset = _require_int(sec, "steering_offset", "protocol")
    throttle_offset = _require_int(sec, "throttle_offset", "protocol")
    checksum_offset = _require_int(sec, "checksum_offset", "protocol")
    for name, off in (
        ("steering_offset", steering_offset),
        ("throttle_offset", throttle_offset),
        ("checksum_offset", checksum_offset),
    ):
        if not (0 <= off <= 15):
            raise ValueError(f"'protocol.{name}' must be in range 0..15")

    cs_raw = sec.get("checksum_input_offsets")
    if (
        not isinstance(cs_raw, list)
        or not cs_raw
        or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i <= 15 for i in cs_raw)
    ):
        raise ValueError(
            "'protocol.checksum_input_offsets' must be a non-empty list of integers in 0..15"
        )

    return ProtocolConfig(
        base_packet_hex=base_packet_hex,
        steering_offset=steering_offset,
        throttle_offset=throttle_offset,
        checksum_offset=checksum_offset,
        checksum_input_offsets=tuple(cs_raw),
    )


def _parse_steering(raw: dict[str, Any]) -> SteeringConfig:
    sec = _require_section(raw, "steering")
    center_byte = _require_int(sec, "center_byte", "steering")
    if not (0 <= center_byte <= 255):
        raise ValueError("'steering.center_byte' must be in range 0..255")

    left_max_offset = _require_int(sec, "left_max_offset", "steering")
    right_max_offset = _require_int(sec, "right_max_offset", "steering")
    if not (1 <= left_max_offset <= 127):
        raise ValueError("'steering.left_max_offset' must be in range 1..127")
    if not (1 <= right_max_offset <= 127):
        raise ValueError("'steering.right_max_offset' must be in range 1..127")

    for label, candidate in (
        ("center_byte - left_max_offset", center_byte - left_max_offset),
        ("center_byte + left_max_offset", center_byte + left_max_offset),
        ("center_byte - right_max_offset", center_byte - right_max_offset),
        ("center_byte + right_max_offset", center_byte + right_max_offset),
    ):
        if not (0 <= candidate <= 255):
            raise ValueError(f"'steering' {label} ({candidate}) must remain in range 0..255")

    step_percent = _require_float(sec, "step_percent", "steering")
    if not (0.0 < step_percent <= 50.0):
        raise ValueError("'steering.step_percent' must be in range (0, 50]")

    invert = _require_bool(sec, "invert", "steering")
    return SteeringConfig(
        center_byte=center_byte,
        left_max_offset=left_max_offset,
        right_max_offset=right_max_offset,
        step_percent=step_percent,
        invert=invert,
    )


def _parse_throttle(raw: dict[str, Any]) -> ThrottleConfig:
    sec = _require_section(raw, "throttle")
    stop_byte = _require_int(sec, "stop_byte", "throttle")
    if not (0 <= stop_byte <= 255):
        raise ValueError("'throttle.stop_byte' must be in range 0..255")

    fwd_min = _require_int(sec, "forward_min_offset", "throttle")
    fwd_max = _require_int(sec, "forward_max_offset", "throttle")
    rev_off = _require_int(sec, "reverse_test_offset", "throttle")
    if not (0 <= fwd_min <= fwd_max <= 127):
        raise ValueError(
            "'throttle' forward offsets must satisfy 0 <= forward_min_offset <= forward_max_offset <= 127"
        )
    if not (0 <= rev_off <= 127):
        raise ValueError("'throttle.reverse_test_offset' must be in range 0..127")

    for label, candidate in (
        ("stop_byte + forward_max_offset", stop_byte + fwd_max),
        ("stop_byte - forward_max_offset", stop_byte - fwd_max),
        ("stop_byte + reverse_test_offset", stop_byte + rev_off),
        ("stop_byte - reverse_test_offset", stop_byte - rev_off),
    ):
        if not (0 <= candidate <= 255):
            raise ValueError(f"'throttle' {label} ({candidate}) must remain in range 0..255")

    invert = _require_bool(sec, "invert", "throttle")
    return ThrottleConfig(
        stop_byte=stop_byte,
        forward_min_offset=fwd_min,
        forward_max_offset=fwd_max,
        reverse_test_offset=rev_off,
        invert=invert,
    )


def _parse_safety(raw: dict[str, Any]) -> SafetyConfig:
    sec = _require_section(raw, "safety")
    heartbeat = _require_float(sec, "heartbeat_interval_s", "safety")
    watchdog = _require_float(sec, "watchdog_timeout_ms", "safety")
    burst_count = _require_int(sec, "stop_burst_count", "safety")
    burst_interval = _require_float(sec, "stop_burst_interval_s", "safety")
    if heartbeat <= 0:
        raise ValueError("'safety.heartbeat_interval_s' must be > 0")
    if watchdog <= 0:
        raise ValueError("'safety.watchdog_timeout_ms' must be > 0")
    if burst_count < 1:
        raise ValueError("'safety.stop_burst_count' must be >= 1")
    if burst_interval < 0:
        raise ValueError("'safety.stop_burst_interval_s' must be >= 0")

    return SafetyConfig(
        heartbeat_interval_s=heartbeat,
        watchdog_timeout_ms=watchdog,
        stop_burst_count=burst_count,
        stop_burst_interval_s=burst_interval,
    )


def _parse_battery(raw: dict[str, Any]) -> BatteryConfig:
    sec = _require_section(raw, "battery")
    full_min = _require_float(sec, "full_until_minutes", "battery")
    med_min = _require_float(sec, "medium_until_minutes", "battery")
    if not (0.0 < full_min < med_min):
        raise ValueError(
            "'battery' thresholds must satisfy 0 < full_until_minutes < medium_until_minutes"
        )
    return BatteryConfig(full_until_minutes=full_min, medium_until_minutes=med_min)


def _parse_smoke_test(raw: dict[str, Any]) -> SmokeTestConfig:
    sec = _require_section(raw, "smoke_test")
    clip_dur = _require_float(sec, "default_clip_duration_s", "smoke_test")
    output_dir = _require_non_empty_str(sec, "output_dir", "smoke_test")
    disp_w = _require_int(sec, "display_width", "smoke_test")
    disp_h = _require_int(sec, "display_height", "smoke_test")
    fwd_speed = _require_float(sec, "default_forward_speed", "smoke_test")
    if clip_dur <= 0:
        raise ValueError("'smoke_test.default_clip_duration_s' must be > 0")
    if disp_w <= 0 or disp_h <= 0:
        raise ValueError("'smoke_test.display_width' and 'display_height' must be > 0")
    if not (0.0 < fwd_speed <= 100.0):
        raise ValueError("'smoke_test.default_forward_speed' must be in range (0, 100]")

    return SmokeTestConfig(
        default_clip_duration_s=clip_dur,
        output_dir=output_dir,
        display_width=disp_w,
        display_height=disp_h,
        default_forward_speed=fwd_speed,
    )


def _parse_video_file(raw: dict[str, Any]) -> VideoFileConfig:
    sec = _require_section(raw, "video_file")
    fallback_fps = _require_float(sec, "fallback_fps", "video_file")
    if fallback_fps <= 0:
        raise ValueError("'video_file.fallback_fps' must be > 0")
    return VideoFileConfig(fallback_fps=fallback_fps)


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Load and strictly validate AppConfig from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root in '{cfg_path}' must be a YAML mapping")

    return AppConfig(
        car=_parse_car(raw),
        protocol=_parse_protocol(raw),
        steering=_parse_steering(raw),
        throttle=_parse_throttle(raw),
        safety=_parse_safety(raw),
        battery=_parse_battery(raw),
        smoke_test=_parse_smoke_test(raw),
        video_file=_parse_video_file(raw),
    )
