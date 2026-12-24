"""Unit tests for config.yaml loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from autonomous_rc.config import load_config


def _read_raw_yaml(repo_root: Path) -> dict:
    return yaml.safe_load((repo_root / "config.yaml").read_text(encoding="utf-8"))


def _write_yaml(tmp_path: Path, data: dict) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(data), encoding="utf-8")
    return cfg


def test_load_default_config(repo_root: Path) -> None:
    cfg = load_config(repo_root / "config.yaml")
    assert cfg.car.ip == "172.16.11.1"
    assert cfg.car.control_port == 23458
    assert cfg.car.rtsp_transport == "udp"
    assert cfg.car.rtsp_buffer_size == 1
    assert len(cfg.protocol.base_packet_bytes) == 16
    assert cfg.steering.center_byte == 128
    assert cfg.steering.left_max_offset == 64
    assert cfg.steering.right_max_offset == 64
    assert cfg.steering.invert is False
    assert cfg.throttle.stop_byte == 128
    assert cfg.safety.watchdog_timeout_ms == 500.0
    assert cfg.battery.full_until_minutes < cfg.battery.medium_until_minutes


def test_missing_config_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("car", "ip", "   "),
        ("car", "control_port", 70000),
        ("car", "rtsp_transport", "http"),
        ("car", "rtsp_buffer_size", 0),
        ("car", "rtsp_substream_candidates", []),
        ("car", "connect_timeout_s", -1.0),
        ("protocol", "base_packet_hex", "ca 47 d5"),
        ("protocol", "steering_offset", 16),
        ("protocol", "checksum_input_offsets", [9, 20]),
        ("steering", "left_max_offset", 0),
        ("steering", "right_max_offset", 130),
        ("steering", "step_percent", 0.0),
        ("throttle", "stop_byte", 256),
        ("throttle", "forward_min_offset", 20),
        ("throttle", "reverse_test_offset", 130),
        ("safety", "heartbeat_interval_s", 0.0),
        ("safety", "watchdog_timeout_ms", -10.0),
        ("safety", "stop_burst_count", 0),
        ("safety", "stop_burst_interval_s", -0.1),
        ("battery", "medium_until_minutes", 8.0),
        ("smoke_test", "default_forward_speed", 101.0),
        ("smoke_test", "display_width", 0),
        ("video_file", "fallback_fps", 0.0),
    ],
)
def test_invalid_config_values_rejected(
    repo_root: Path,
    tmp_path: Path,
    section: str,
    key: str,
    bad_value: object,
) -> None:
    raw = _read_raw_yaml(repo_root)
    raw[section][key] = bad_value
    with pytest.raises(ValueError):
        load_config(_write_yaml(tmp_path, raw))
