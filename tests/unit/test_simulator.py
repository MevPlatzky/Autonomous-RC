"""Unit tests for the Phase 3 closed-loop 3D perspective FPV simulator."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.core.types import BatteryLevel, ControlCommand, FramePacket
from autonomous_rc.perception.lane_detector import LaneDetector
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.pipeline import AutonomousPipeline
from autonomous_rc.simulation import (
    BicycleCarPhysics,
    PerspectiveCameraRenderer,
    SimulatorBackend,
    build_track,
)


def test_simulation_config_defaults_and_backward_compat(repo_root: Path, tmp_path: Path) -> None:
    cfg = load_config(repo_root / "config.yaml")
    assert cfg.simulation.default_track == "white_board"
    assert cfg.simulation.width == 640
    assert cfg.simulation.height == 360
    assert cfg.simulation.fps == pytest.approx(25.3)
    assert cfg.simulation.right_max_steer_deg > cfg.simulation.left_max_steer_deg

    # Omitting 'simulation:' section stays fully backward compatible.
    raw = yaml.safe_load((repo_root / "config.yaml").read_text(encoding="utf-8"))
    raw.pop("simulation", None)
    compat_path = tmp_path / "compat.yaml"
    compat_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    compat = load_config(compat_path)
    assert compat.simulation == cfg.simulation


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("default_track", "checkerboard"),
        ("width", 100),
        ("height", 40),
        ("fps", 0.0),
        ("barrel_k1", -0.9),
        ("latency_frames", -1),
        ("frame_drop_prob", 0.9),
        ("max_speed_mps", 0.0),
    ],
)
def test_invalid_simulation_config_rejected(
    repo_root: Path,
    tmp_path: Path,
    key: str,
    bad_value: object,
) -> None:
    raw = yaml.safe_load((repo_root / "config.yaml").read_text(encoding="utf-8"))
    raw["simulation"][key] = bad_value
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_path)


def test_tracks_and_optional_image_loader(tmp_path: Path) -> None:
    for name in ("white_board", "pink_board", "dark_mat"):
        world = build_track(name, seed=1)
        assert world.board_width_m == pytest.approx(1.00)
        assert world.board_height_m == pytest.approx(0.70)
        assert 1.8 < world.length_m < 3.5
        assert np.all(world.centerline_xy[:, 0] > 0.05)
        assert np.all(world.centerline_xy[:, 0] < 0.95)
        assert np.all(world.centerline_xy[:, 1] > 0.05)
        assert np.all(world.centerline_xy[:, 1] < 0.65)
        x0, y0, yaw0 = world.start_pose()
        proj = world.project_pose(x0, y0, yaw0)
        assert proj.abs_cte_m < 0.005

    custom_img = tmp_path / "board.png"
    cv2.imwrite(str(custom_img), np.full((140, 200, 3), (80, 120, 160), dtype=np.uint8))
    custom_world = build_track("white_board", track_image_path=custom_img)
    assert custom_world.texture_bgr.shape[0] > 700


def test_physics_deadzone_asymmetry_and_latency(default_config: AppConfig) -> None:
    sim_cfg = replace(default_config.simulation, latency_frames=0, throttle_response_tau_s=0.0)
    phys = BicycleCarPhysics(sim_cfg, default_config.steering, default_config.throttle)

    # Zero speed stays stationary.
    phys.reset(0.5, 0.2, 0.0)
    st_stop = phys.step(ControlCommand(wheel=50.0, speed=0.0), 0.04)
    assert st_stop.x_m == pytest.approx(0.5)
    assert st_stop.speed_mps == pytest.approx(0.0)

    # Very tiny speed mapping at or below min_effective_byte stays in deadzone.
    st_dead = phys.step(ControlCommand(wheel=50.0, speed=1.0), 0.04)
    assert st_dead.speed_mps == pytest.approx(0.0)

    # Full forward moves along +X.
    st_fwd = phys.step(ControlCommand(wheel=50.0, speed=100.0), 0.1)
    assert st_fwd.x_m > 0.5
    assert st_fwd.yaw_rad == pytest.approx(0.0, abs=1e-6)

    # Asymmetric steering: right deflection yields sharper yaw change than left.
    phys_left = BicycleCarPhysics(sim_cfg, default_config.steering, default_config.throttle)
    phys_right = BicycleCarPhysics(sim_cfg, default_config.steering, default_config.throttle)
    phys_left.reset(0.5, 0.2, 0.0)
    phys_right.reset(0.5, 0.2, 0.0)
    st_l = phys_left.step(ControlCommand(wheel=0.0, speed=100.0), 0.2)
    st_r = phys_right.step(ControlCommand(wheel=100.0, speed=100.0), 0.2)
    assert st_l.yaw_rad > 0.0   # left turn = CCW (+yaw)
    assert st_r.yaw_rad < 0.0   # right turn = CW (-yaw)
    assert abs(st_r.yaw_rad) > abs(st_l.yaw_rad)

    # Command latency delays motion by latency_frames steps.
    lat_cfg = replace(default_config.simulation, latency_frames=2, throttle_response_tau_s=0.0)
    phys_lat = BicycleCarPhysics(lat_cfg, default_config.steering, default_config.throttle)
    phys_lat.reset(0.5, 0.2, 0.0)
    assert phys_lat.step(ControlCommand(wheel=50.0, speed=100.0), 0.04).speed_mps == 0.0
    assert phys_lat.step(ControlCommand(wheel=50.0, speed=100.0), 0.04).speed_mps == 0.0
    assert phys_lat.step(ControlCommand(wheel=50.0, speed=100.0), 0.04).speed_mps > 0.0


def test_renderer_resolutions_no_mirror_sign_chain_and_barrel(default_config: AppConfig) -> None:
    world = build_track("white_board", seed=0)
    x0, y0, yaw0 = world.start_pose()

    for (w, h), k1 in (((640, 360), -0.10), ((1280, 720), 0.0)):
        ren = PerspectiveCameraRenderer(world, width=w, height=h, barrel_k1=k1)
        frame = ren.render(x0, y0, yaw0)
        assert frame.shape == (h, w, 3)
        assert frame.dtype == np.uint8

    # Sign-chain check (no horizontal mirroring):
    # Offset car LEFT of centerline (+y on bottom straight facing +X).
    # In FPV, centerline must appear to the RIGHT -> lat_err > 0 -> PID wheel > 50 (steer right).
    ren = PerspectiveCameraRenderer(world, width=640, height=360, barrel_k1=-0.10)
    frame_left = ren.render(x0, y0 + 0.03, yaw0)
    det = LaneDetector(default_config.perception, profile_name="white_board_black_dash")
    ctrl = PidSpeedController(default_config.control)
    est = det.detect(FramePacket(timestamp=0.0, frame_idx=0, image=frame_left))
    assert est.valid
    assert est.lateral_error > 0.05
    cmd = ctrl.compute(est, 0.0)
    assert cmd.wheel > 52.0


def test_backend_randomization_determinism_and_frame_drops(default_config: AppConfig) -> None:
    sim_cfg = replace(default_config.simulation, frame_drop_prob=0.35, max_episode_time_s=1.0)
    with SimulatorBackend(default_config, track_name="pink_board", sim_cfg=sim_cfg, seed=7, randomize=True) as b1:
        f0_a = b1.read_frame()
        assert f0_a is not None
        assert b1.get_battery_status() == BatteryLevel.FULL
        b1.send_command(ControlCommand(wheel=50.0, speed=60.0))
        frames_a = [b1.read_frame() for _ in range(12)]
        assert all(f is not None for f in frames_a)
        assert frames_a[-1] is not None
        assert frames_a[-1].timestamp > 0.48

    with SimulatorBackend(default_config, track_name="pink_board", sim_cfg=sim_cfg, seed=7, randomize=True) as b2:
        f0_b = b2.read_frame()
        assert f0_b is not None
        assert np.array_equal(f0_a.image, f0_b.image)


@pytest.mark.parametrize(
    ("track_name", "profile_name"),
    [
        ("white_board", "white_board_black_dash"),
        ("pink_board", "pink_board_black_dash"),
    ],
)
def test_headless_closed_loop_short_episode(
    default_config: AppConfig,
    track_name: str,
    profile_name: str,
) -> None:
    sim_cfg = replace(default_config.simulation, max_episode_time_s=4.0, target_laps=0)
    detector = LaneDetector(default_config.perception, profile_name=profile_name)
    controller = PidSpeedController(default_config.control)
    renderer = OverlayRenderer(default_config.overlay)
    pipeline = AutonomousPipeline(detector, controller, renderer)

    with SimulatorBackend(default_config, track_name=track_name, sim_cfg=sim_cfg, seed=0) as backend:
        summary = pipeline.run(backend, source_path=f"sim://{track_name}")
        report = backend.build_report(pipeline_summary=summary, wall_time_s=0.5)
        assert backend.last_command == ControlCommand.stop()

    assert summary.total_frames >= 90
    assert summary.detection_rate_pct >= 80.0
    assert report.progress_laps > 0.25
    assert report.off_track_events == 0
    assert report.mean_cte_m < 0.04
    d = report.to_dict()
    assert d["track"] == track_name
    assert "score" in d and "steering_zigzag" in d
