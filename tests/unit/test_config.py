"""Unit tests for config.yaml loading and validation."""

from __future__ import annotations

from dataclasses import fields, replace
import math
from pathlib import Path

import pytest
import yaml

from autonomous_rc.config import AppConfig, load_config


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
    assert cfg.steering.center_byte == 113
    assert cfg.steering.left_max_offset == 60
    assert cfg.steering.right_max_offset == 85
    assert cfg.steering.invert is False
    assert cfg.throttle.stop_byte == 128
    assert cfg.throttle.min_effective_byte == 138
    assert cfg.throttle.max_effective_byte == 155
    assert cfg.safety.watchdog_timeout_ms == 500.0
    assert cfg.battery.full_until_minutes < cfg.battery.medium_until_minutes

    assert cfg.perception.working_width == 360
    assert cfg.perception.resize_interpolation == "area"
    assert cfg.perception.max_err_jump == 0.30
    assert cfg.perception.reacquire_confirm_frames == 3
    assert cfg.perception.default_profile == "white_board_black_dash"
    assert set(cfg.perception.profiles.keys()) == {
        "dark_mat_white_dash",
        "white_board_black_dash",
        "pink_board_black_dash",
        "light_on_dark",
        "dark_on_light",
    }
    assert cfg.perception.profiles["white_board_black_dash"].filter_solid_borders is True
    assert cfg.perception.profiles["pink_board_black_dash"].road_color_bgr is None
    assert cfg.control.min_speed < cfg.control.max_speed
    assert cfg.overlay.centerline_color_bgr == (0, 255, 255)
    assert cfg.recorder.mode == "offline_lossless"


def test_border_and_preview_keys_are_optional_with_defaults(repo_root: Path, tmp_path: Path) -> None:
    raw = _read_raw_yaml(repo_root)
    assert "border_tracking" not in raw["perception"]
    cfg = load_config(repo_root / "config.yaml")
    assert cfg.perception.border_tracking is True
    assert cfg.perception.profiles["pink_board_black_dash"].max_chroma_residual == 50.0
    assert cfg.control.derivative_dt_min_s == 0.02

    # The tuned file spells the same values out, so both files behave alike.
    tuned = load_config(repo_root / "config.tuned.yaml")
    assert tuned.control.preview_speed_weight == cfg.control.preview_speed_weight
    assert tuned.perception.edge_bias_max == cfg.perception.edge_bias_max
    assert tuned.overlay.border_color_bgr == cfg.overlay.border_color_bgr

    raw["perception"]["profiles"]["white_board_black_dash"]["max_chroma_residual"] = None
    assert load_config(_write_yaml(tmp_path, raw)).perception.profiles[
        "white_board_black_dash"
    ].max_chroma_residual is None


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("perception", "border_kernel_height", 4),
        ("perception", "horizon_ratio", 0.9),
        ("perception", "edge_bias_max", 0.9),
        ("control", "preview_speed_weight", -1.0),
        ("control", "derivative_dt_min_s", 0.0),
        ("overlay", "border_color_bgr", [0, 300, 0]),
    ],
)
def test_invalid_optional_keys_rejected(
    repo_root: Path, tmp_path: Path, section: str, key: str, bad_value: object
) -> None:
    raw = _read_raw_yaml(repo_root)
    raw[section][key] = bad_value
    with pytest.raises(ValueError):
        load_config(_write_yaml(tmp_path, raw))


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
        ("throttle", "min_effective_byte", 128),
        ("throttle", "max_effective_byte", 130),
        ("throttle", "reverse_test_offset", 130),
        ("safety", "heartbeat_interval_s", 0.0),
        ("safety", "watchdog_timeout_ms", -10.0),
        ("safety", "stop_burst_count", 0),
        ("safety", "stop_burst_interval_s", -0.1),
        ("battery", "medium_until_minutes", 8.0),
        ("smoke_test", "default_forward_speed", 101.0),
        ("smoke_test", "display_width", 0),
        ("video_file", "fallback_fps", 0.0),
        ("perception", "working_width", 100),
        ("perception", "roi_top_ratio", 0.99),
        ("perception", "roi_top_width_ratio", 0.0),
        ("perception", "lookahead_ratio", 1.5),
        ("perception", "blur_kernel_size", 4),
        ("perception", "num_scanlines", 1),
        ("perception", "fit_degree", 3),
        ("perception", "ema_alpha", 0.0),
        ("perception", "min_confidence", 1.2),
        ("perception", "max_coast_frames", -1),
        ("perception", "coast_decay", 0.0),
        ("perception", "lost_decay", -0.1),
        ("perception", "gating_width_ratio", 0.01),
        ("perception", "resize_interpolation", "cubic"),
        ("perception", "max_err_jump", 0.01),
        ("perception", "reacquire_confirm_frames", 0),
        ("perception", "default_profile", "missing_profile"),
        ("perception", "profiles", {}),
        ("control", "kp", -1.0),
        ("control", "integral_limit", -0.5),
        ("control", "derivative_alpha", 0.0),
        ("control", "dt_min_s", 0.5),
        ("control", "lost_integral_decay", 1.5),
        ("control", "max_wheel_step", 0.0),
        ("control", "min_speed", 80.0),
        ("control", "lost_lane_speed", 90.0),
        ("control", "curvature_speed_weight", -1.0),
        ("control", "speed_curve_power", 0.0),
        ("overlay", "centerline_color_bgr", [0, 255]),
        ("overlay", "centerline_thickness", 0),
        ("overlay", "lookahead_radius", 0),
        ("overlay", "hud_alpha", 1.5),
        ("recorder", "output_dir", "  "),
        ("recorder", "codec", "mp4"),
        ("recorder", "queue_size", 0),
        ("recorder", "mode", "invalid_mode"),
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


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("polarity", "blue_on_red"),
        ("morph_kernel_width", 20),
        ("contrast_threshold", 300),
        ("max_marking_saturation", 256),
        ("min_component_area", 0),
        ("max_component_area", 5),
        ("max_stroke_width_ratio", 0.0),
        ("max_dash_height_ratio", 1.2),
        ("max_row_fill_ratio", 0.0),
        ("min_lane_width_ratio", 0.9),
        ("road_color_bgr", [10, 20, 300]),
        ("road_color_tolerance", 0.0),
    ],
)
def test_invalid_track_profile_values_rejected(
    repo_root: Path,
    tmp_path: Path,
    key: str,
    bad_value: object,
) -> None:
    raw = _read_raw_yaml(repo_root)
    raw["perception"]["profiles"]["dark_mat_white_dash"][key] = bad_value
    with pytest.raises(ValueError):
        load_config(_write_yaml(tmp_path, raw))


def test_new_driving_fields_default_to_previous_behaviour(default_config: AppConfig) -> None:
    control, perception = default_config.control, default_config.perception
    assert (control.left_steer_gain, control.preview_steer_gain, control.lane_bias) == (1.0, 0.0, 0.0)
    assert (control.speed_deadband, control.lost_hold_s) == (0.0, 0.0)
    assert (perception.turn_in_bias, perception.dash_chain_z, perception.wide_entry_bias) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("control", "left_steer_gain", 0.1),
        ("control", "preview_steer_gain", -1.0),
        ("control", "lane_bias", 0.9),
        ("control", "speed_deadband", 1.0),
        ("control", "lost_hold_s", 1.5),
        ("control", "lost_hold_decay", 0.0),
        ("control", "lost_hold_speed", 101.0),
        ("control", "lost_hold_min_turn", 0.0),
        ("safety", "stall_hold_s", 0.0),
        ("safety", "stall_hold_s", 1.5),
        ("safety", "stall_fault_s", 0.2),
        ("safety", "stream_reopen_s", 0.1),
        ("safety", "stream_reopen_s", 4.0),
        ("car", "rtsp_decoder_threads", 0),
        ("perception", "turn_in_bias", 2.0),
        ("perception", "turn_in_full_z", 4.5),
        ("perception", "turn_in_left_extra_z", -0.1),
        ("perception", "dash_chain_z", 11.0),
        ("perception", "wide_entry_bias", 0.8),
        ("perception", "wide_entry_z", 0.0),
    ],
)
def test_invalid_driving_fields_rejected(
    repo_root: Path, tmp_path: Path, section: str, key: str, bad_value: float
) -> None:
    raw = _read_raw_yaml(repo_root)
    raw[section][key] = bad_value
    with pytest.raises(ValueError):
        load_config(_write_yaml(tmp_path, raw))


@pytest.mark.parametrize("name", ["config.live_v1.yaml", "config.live_v2.yaml", "config.live_v3.yaml"])
def test_live_profile_loads_with_the_measured_car_and_untouched_calibration(repo_root: Path, name: str) -> None:
    live, base = load_config(repo_root / name), load_config(repo_root / "config.tuned.yaml")
    assert (live.steering, live.throttle, live.safety, live.protocol) == (
        base.steering, base.throttle, base.safety, base.protocol,
    )
    assert (live.steering.center_byte, live.throttle.stop_byte) == (113, 128)
    assert 0.3 <= live.control.lost_hold_s <= 0.6
    assert live.control.delay_comp > 0.0 and live.control.turn_throttle_boost > 0.0
    assert base.control.delay_comp == 0.0  # older configs drive exactly as before
    # The simulated car and the car model inside the controller must describe the same vehicle.
    lag_s = live.simulation.latency_frames / live.simulation.fps
    # v2 expects a little more delay than its simulated car has: overestimating it is the safe side.
    assert -0.03 < live.control.plant_delay_s - lag_s < (0.1 if name == "config.live_v2.yaml" else 0.03)
    assert live.simulation.steer_response_tau_s == live.control.plant_steer_tau_s
    assert live.simulation.max_speed_mps == live.control.plant_speed_mps


def test_out_of_range_delay_compensation_is_rejected(repo_root: Path, tmp_path: Path) -> None:
    text = (repo_root / "config.live_v1.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("  plant_delay_s: 0.26", "  plant_delay_s: 9.0"), encoding="utf-8")
    with pytest.raises(ValueError, match="plant_delay_s"):
        load_config(bad)


@pytest.mark.parametrize(
    "name",
    [
        "config.yaml", "config.tuned.yaml",
        "config.live_v1.yaml", "config.live_v2.yaml", "config.live_v3.yaml",
    ],
)
def test_old_files_get_the_stall_rules_and_single_thread_decoding(repo_root: Path, name: str) -> None:
    cfg = load_config(repo_root / name)
    assert (cfg.safety.stall_hold_s, cfg.safety.stall_fault_s, cfg.safety.stream_reopen_s) == (0.3, 3.5, 1.2)
    assert cfg.car.rtsp_decoder_threads == 1


def _byte(cfg: AppConfig, percent: float) -> float:
    low, high = cfg.throttle.min_effective_byte, cfg.throttle.max_effective_byte
    return low + percent / 100.0 * (high - low)


def test_live_v4_keeps_the_turn_throttle_bytes_and_the_car_of_v3(repo_root: Path) -> None:
    v3, v4 = (load_config(repo_root / f"config.live_{v}.yaml") for v in ("v3", "v4"))
    assert (v3.throttle.max_effective_byte, v4.throttle.max_effective_byte) == (155, 175)
    for key in ("min_speed", "lost_lane_speed", "lost_hold_speed"):
        assert _byte(v4, getattr(v4.control, key)) == pytest.approx(_byte(v3, getattr(v3.control, key)), abs=0.05)
    full_lock = [_byte(c, c.control.min_speed + c.control.turn_throttle_boost) for c in (v3, v4)]
    assert full_lock[1] == pytest.approx(full_lock[0], abs=0.05)
    assert _byte(v4, v4.mapping.max_throttle) == pytest.approx(_byte(v3, v3.mapping.max_throttle), abs=0.05)
    assert _byte(v4, v4.smoke_test.default_forward_speed) == pytest.approx(
        _byte(v3, v3.smoke_test.default_forward_speed), abs=0.05
    )
    # A share of the turn demand, not a throttle percentage: it must not be converted.
    assert v4.control.speed_deadband == v3.control.speed_deadband
    assert (v4.simulation, v4.steering, v4.safety, v4.perception) == (
        v3.simulation, v3.steering, v3.safety, v3.perception,
    )
    assert v4.simulation.steer_center_error_pct == -3.2 and v4.mapping.enabled is False
    assert v3.control.plant_speed_curve == () and v3.throttle.speed_curve == ()  # v3 drives as before


def test_live_v5_changes_the_line_but_no_speed_or_byte_of_v3(repo_root: Path) -> None:
    v3, v5 = (load_config(repo_root / f"config.live_{v}.yaml") for v in ("v3", "v5"))
    assert (v5.steering, v5.throttle, v5.safety, v5.protocol) == (v3.steering, v3.throttle, v3.safety, v3.protocol)
    changed = {f.name for f in fields(v3.control) if getattr(v3.control, f.name) != getattr(v5.control, f.name)}
    assert all(name.startswith("plant_") for name in changed)  # the car model only: no gain and no speed
    sim, control = v5.simulation, v5.control
    assert (sim.max_speed_mps, sim.static_drag_mps, sim.steer_drag_mps, sim.throttle_response_tau_s) == (
        control.plant_speed_mps, control.plant_static_drag_mps, control.plant_steer_drag_mps, control.plant_speed_tau_s,
    )
    for degrees, bend in ((sim.left_max_steer_deg, control.plant_curvature_left), (sim.right_max_steer_deg, control.plant_curvature_right)):
        assert math.tan(math.radians(degrees)) / sim.wheelbase_m == pytest.approx(bend, rel=0.01)
    assert sim.steer_center_error_pct == -3.2 and v5.mapping.enabled is False and v5.mapping.visual_odometry
    assert not v3.mapping.visual_odometry and v3.simulation.camera_forward_m == 0.0  # v3 drives as before


def test_live_v6_is_faster_but_never_beyond_the_tried_bytes_in_turns(repo_root: Path) -> None:
    v5, v6 = (load_config(repo_root / f"config.live_{v}.yaml") for v in ("v5", "v6"))
    assert (v6.steering, v6.safety, v6.protocol, v6.car) == (v5.steering, v5.safety, v5.protocol, v5.car)
    turn = [_byte(c, c.control.min_speed + c.control.turn_throttle_boost) for c in (v5, v6)]
    assert turn[0] < turn[1] <= 155  # 155 is the fastest byte driven on a track
    assert _byte(v6, v6.control.max_speed) <= 165
    assert v6.control.kp < v5.control.kp and v6.control.left_steer_gain < v5.control.left_steer_gain
    sim, control = v6.simulation, v6.control
    for degrees, bend in ((sim.left_max_steer_deg, control.plant_curvature_left), (sim.right_max_steer_deg, control.plant_curvature_right)):
        assert math.tan(math.radians(degrees)) / sim.wheelbase_m == pytest.approx(bend, rel=0.01)
    assert sim.steer_center_error_pct == -3.2 and v6.mapping.enabled is False


def test_live_v7_is_faster_than_v6_within_the_tried_bytes(repo_root: Path) -> None:
    v6, v7 = (load_config(repo_root / f"config.live_{v}.yaml") for v in ("v6", "v7"))
    assert (v7.steering, v7.safety, v7.protocol, v7.car, v7.mapping) == (v6.steering, v6.safety, v6.protocol, v6.car, v6.mapping)
    turn = [_byte(c, c.control.min_speed + c.control.turn_throttle_boost) for c in (v6, v7)]
    assert turn[0] < turn[1] <= 160  # 160 is the fastest byte driven on a track, and only on straights
    assert _byte(v6, v6.control.max_speed) < _byte(v7, v7.control.max_speed) <= 165
    assert v7.perception.gap_contrast_ratio > 0.0 and v7.perception.confirm_sweep > 0.15
    assert v6.perception.gap_contrast_ratio == 0.0 and v6.perception.confirm_sweep == 0.15  # v6 drives as before
    sim, control = v7.simulation, v7.control
    for degrees, bend in ((sim.left_max_steer_deg, control.plant_curvature_left), (sim.right_max_steer_deg, control.plant_curvature_right)):
        assert math.tan(math.radians(degrees)) / sim.wheelbase_m == pytest.approx(bend, rel=0.01)
    assert sim.steer_center_error_pct == -3.2 and v7.mapping.enabled is False
    assert (v7.control.coast_hold_turn, v7.control.delay_comp_keep_error) == (12.0, 0.7)
    assert (v6.control.coast_hold_turn, v6.control.delay_comp_keep_error) == (0.0, 1.0)  # off: v6 drives as before


def test_live_v8_is_v7_with_a_hairpin_rule_and_a_proven_top_speed(repo_root: Path) -> None:
    v6, v7, v8 = (load_config(repo_root / f"config.live_{v}.yaml") for v in ("v6", "v7", "v8"))
    assert v6.control.long_turn_s == v7.control.long_turn_s == 0.0  # off: v6 and v7 drive as before
    same = replace(v8.control, long_turn_s=0.0, long_turn_speed=0.0, max_speed=v7.control.max_speed)
    assert replace(v8, control=same) == v7
    assert round(_byte(v8, v8.control.max_speed)) <= 160  # the fastest byte driven cleanly on a track
    assert v8.control.long_turn_s > 0.0
    assert _byte(v8, v8.control.long_turn_speed) <= _byte(v6, v6.control.min_speed + v6.control.turn_throttle_boost)


def test_live_v9_turns_in_like_v6_and_ignores_glare(repo_root: Path) -> None:
    v6, v8, v9 = (load_config(repo_root / f"config.live_{v}.yaml") for v in ("v6", "v8", "v9"))
    assert (v9.steering, v9.throttle, v9.safety, v9.protocol, v9.car) == (v8.steering, v8.throttle, v8.safety, v8.protocol, v8.car)
    old, turn_in = v6.perception, v9.perception
    assert (turn_in.wide_entry_bias, turn_in.turn_in_bias) == (old.wide_entry_bias, old.turn_in_bias)
    assert turn_in.glare_clip_ratio > 1.0
    assert old.glare_clip_ratio == v8.perception.glare_clip_ratio == 0.0  # off: older versions see as before
    assert (v9.control.min_speed, v9.control.max_speed) == (v8.control.min_speed, v8.control.max_speed)
    sim, control = v9.simulation, v9.control
    for degrees, bend in ((sim.left_max_steer_deg, control.plant_curvature_left), (sim.right_max_steer_deg, control.plant_curvature_right)):
        assert math.tan(math.radians(degrees)) / sim.wheelbase_m == pytest.approx(bend, rel=0.01)


@pytest.mark.parametrize(
    "curve",
    ["[[138, 0.0], [155, 0.4]]", "[[140, 0.0], [175, 0.7]]", "[[138, 0.0], [150, 0.5], [175, 0.4]]", "[1, 2]", "7"],
)
def test_bad_speed_curve_is_rejected(repo_root: Path, tmp_path: Path, curve: str) -> None:
    raw = yaml.safe_load((repo_root / "config.live_v4.yaml").read_text(encoding="utf-8"))
    raw["throttle"]["speed_curve"] = yaml.safe_load(curve)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="speed_curve"):
        load_config(bad)


def test_speed_planning_needs_the_car_model(repo_root: Path, tmp_path: Path) -> None:
    raw = yaml.safe_load((repo_root / "config.live_v4.yaml").read_text(encoding="utf-8"))
    raw["control"]["delay_comp"] = 0.0
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="delay_comp"):
        load_config(bad)
