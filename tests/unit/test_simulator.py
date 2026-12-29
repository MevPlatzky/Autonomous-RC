"""Unit tests for the Phase 3 closed-loop 3D perspective FPV simulator."""

from __future__ import annotations

from dataclasses import fields, replace
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from autonomous_rc.config import AppConfig, SimulationConfig, load_config
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.core.types import BatteryLevel, ControlCommand, FramePacket
from autonomous_rc.perception.lane_detector import LaneDetector
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.perception.types import TrackingStatus
from autonomous_rc.pipeline import AutonomousPipeline
from autonomous_rc.simulation import (
    BicycleCarPhysics,
    PerspectiveCameraRenderer,
    SimulatorBackend,
    build_track,
    detect_board_corners,
    list_available_tracks,
    rectify_board_image,
)
from autonomous_rc.simulation.physics import CarState


def test_simulation_config_defaults_and_backward_compat(repo_root: Path, tmp_path: Path) -> None:
    cfg = load_config(repo_root / "configs/config.yaml")
    assert cfg.simulation.default_track == "pink_70x100"
    assert cfg.simulation.default_direction == "ccw"
    assert cfg.simulation.duration_s == pytest.approx(60.0)
    assert cfg.simulation.target_laps == 0
    assert cfg.simulation.stop_on_offtrack is False
    assert cfg.simulation.right_max_steer_deg == pytest.approx(22.0)
    assert cfg.simulation.left_max_steer_deg == pytest.approx(13.7)
    assert cfg.simulation.wheelbase_m == pytest.approx(0.040)
    assert cfg.simulation.max_speed_mps == pytest.approx(0.308)
    assert cfg.simulation.ref_throttle_byte == 155
    assert cfg.simulation.latency_frames == 2
    assert cfg.steering.center_byte == 113
    assert cfg.steering.min_byte == 53
    assert cfg.steering.max_byte == 198
    assert cfg.throttle.max_effective_byte == 155
    assert cfg.simulation.right_max_steer_deg > cfg.simulation.left_max_steer_deg

    # Omitting 'simulation:' section stays fully backward compatible.
    raw = yaml.safe_load((repo_root / "configs/config.yaml").read_text(encoding="utf-8"))
    raw.pop("simulation", None)
    compat_path = tmp_path / "compat.yaml"
    compat_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    compat = load_config(compat_path)
    assert compat.simulation == cfg.simulation


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("default_track", "   "),
        ("default_direction", "sideways"),
        ("width", 100),
        ("height", 40),
        ("fps", 0.0),
        ("duration_s", 0.0),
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
    raw = yaml.safe_load((repo_root / "configs/config.yaml").read_text(encoding="utf-8"))
    raw["simulation"][key] = bad_value
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_path)


def test_strict_blindfold_packet_isolation(default_config: AppConfig) -> None:
    field_names = {f.name for f in fields(FramePacket)}
    timings = {"grab_ms", "convert_ms", "queue_ms"}  # filled by the live camera only
    assert field_names == {"timestamp", "frame_idx", "image"} | timings

    with SimulatorBackend(default_config, track_name="dark_mat") as backend:
        pkt = backend.read_frame()
        assert all(getattr(pkt, name) is None for name in timings)
        assert pkt is not None
        assert type(pkt) is FramePacket
        assert set(vars(pkt).keys()) == field_names
        assert not hasattr(pkt, "track")
        assert not hasattr(pkt, "pose")
        assert not hasattr(pkt, "centerline")


def test_strict_blindfold_blackout_and_blank_board(default_config: AppConfig) -> None:
    detector = LaneDetector(default_config.perception, profile_name="white_board_black_dash")
    controller = PidSpeedController(default_config.control)
    renderer = OverlayRenderer(default_config.overlay)
    pipeline = AutonomousPipeline(detector, controller, renderer)

    black = np.zeros((360, 640, 3), dtype=np.uint8)
    blank_white = np.full((360, 640, 3), (235, 235, 235), dtype=np.uint8)
    blank_pink = np.full((360, 640, 3), (155, 130, 195), dtype=np.uint8)

    for idx, img in enumerate((black, blank_white, blank_pink)):
        pipeline.detector.reset()
        pipeline.controller.reset()
        res = pipeline.step(FramePacket(timestamp=float(idx) * 0.04, frame_idx=idx, image=img))
        assert res.lane.status == TrackingStatus.LOST
        assert res.lane.valid is False
        assert res.lane.lateral_error == pytest.approx(0.0)
        assert res.command.wheel == pytest.approx(50.0)
        assert res.command.speed == pytest.approx(default_config.control.lost_lane_speed)


def test_corner_detection_and_rectification_aspect_ratio() -> None:
    # Synthesize an angled white poster board on a dark floor.
    canvas = np.full((900, 900, 3), (55, 60, 68), dtype=np.uint8)
    src_quad = np.array([[220, 160], [660, 190], [700, 790], [180, 760]], dtype=np.int32)
    cv2.fillConvexPoly(canvas, src_quad, (230, 232, 235))
    detected = detect_board_corners(canvas, lab_threshold=25.0)
    assert detected.shape == (4, 2)
    warped = rectify_board_image(canvas, detected, width_cm=70.0, height_cm=100.0, px_per_m=1000.0)
    assert warped.shape == (1000, 700, 3)


def test_physics_deadzone_asymmetry_and_latency(default_config: AppConfig) -> None:
    sim_cfg = replace(default_config.simulation, latency_frames=0, throttle_response_tau_s=0.0)
    phys = BicycleCarPhysics(sim_cfg, default_config.steering, default_config.throttle)

    phys.reset(0.5, 0.2, 0.0)
    st_stop = phys.step(ControlCommand(wheel=50.0, speed=0.0), 0.04)
    assert st_stop.x_m == pytest.approx(0.5)
    assert st_stop.speed_mps == pytest.approx(0.0)

    # Deadzone floor.
    assert phys.step(ControlCommand(wheel=50.0, speed=1.0), 0.04).speed_mps == pytest.approx(0.0)

    # Forward motion calibrated to empirical floor speed (byte 155 -> ~0.308 m/s).
    st_fwd = phys.step(ControlCommand(wheel=50.0, speed=100.0), 0.1)
    assert st_fwd.x_m > 0.5
    assert 0.303 <= st_fwd.speed_mps <= 0.313
    assert st_fwd.speed_mps == pytest.approx(0.308, abs=0.002)
    assert st_fwd.yaw_rad == pytest.approx(0.0, abs=1e-6)
    st_mid = phys.step(ControlCommand(wheel=50.0, speed=50.0), 0.1)
    assert 0.0 < st_mid.speed_mps < st_fwd.speed_mps

    # Asymmetric steering: right sharper than left using mechanical byte stops [53, 198].
    sym_steer = replace(default_config.steering, center_byte=128, min_byte=53, max_byte=198, left_max_offset=120, right_max_offset=120)
    phys_l = BicycleCarPhysics(sim_cfg, sym_steer, default_config.throttle)
    phys_r = BicycleCarPhysics(sim_cfg, sym_steer, default_config.throttle)
    phys_l.reset(0.5, 0.2, 0.0)
    phys_r.reset(0.5, 0.2, 0.0)
    st_l = phys_l.step(ControlCommand(wheel=0.0, speed=100.0), 0.2)
    st_r = phys_r.step(ControlCommand(wheel=100.0, speed=100.0), 0.2)
    assert st_l.yaw_rad > 0.0 and st_r.yaw_rad < 0.0
    assert abs(st_r.yaw_rad) > abs(st_l.yaw_rad)
    # Turning radius sanity: R_right ~ 0.099 m < R_left ~ 0.164 m
    r_left = sim_cfg.wheelbase_m / math.tan(abs(st_l.steer_rad))
    r_right = sim_cfg.wheelbase_m / math.tan(abs(st_r.steer_rad))
    assert 0.09 < r_right < 0.11
    assert 0.15 < r_left < 0.18

    # Non-128 center_byte trim (e.g. 107) tracks straight at wheel=50 and steers both ways.
    trim_steer = replace(sym_steer, center_byte=107)
    phys_t = BicycleCarPhysics(sim_cfg, trim_steer, default_config.throttle)
    phys_t.reset(0.5, 0.2, 0.0)
    assert phys_t.step(ControlCommand(wheel=50.0, speed=100.0), 0.1).yaw_rad == pytest.approx(0.0, abs=1e-6)
    assert phys_t.step(ControlCommand(wheel=0.0, speed=100.0), 0.1).steer_rad == pytest.approx(math.radians(13.7))
    assert phys_t.step(ControlCommand(wheel=100.0, speed=100.0), 0.1).steer_rad == pytest.approx(-math.radians(22.0))

    # Latency FIFO delay.
    lat_cfg = replace(default_config.simulation, latency_frames=2, throttle_response_tau_s=0.0)
    phys_lat = BicycleCarPhysics(lat_cfg, default_config.steering, default_config.throttle)
    phys_lat.reset(0.5, 0.2, 0.0)
    assert phys_lat.step(ControlCommand(wheel=50.0, speed=100.0), 0.04).speed_mps == 0.0
    assert phys_lat.step(ControlCommand(wheel=50.0, speed=100.0), 0.04).speed_mps == 0.0
    assert phys_lat.step(ControlCommand(wheel=50.0, speed=100.0), 0.04).speed_mps > 0.0


def test_direction_cw_vs_ccw_and_non_stopping_multi_lap(default_config: AppConfig) -> None:
    ccw = build_track("dark_mat", direction="ccw")
    cw = build_track("dark_mat", direction="cw")
    _, _, yaw_ccw = ccw.start_pose()
    _, _, yaw_cw = cw.start_pose()
    assert abs(abs((yaw_ccw - yaw_cw + math.pi) % (2 * math.pi) - math.pi) - math.pi) < 0.05

    # Run 22s (target_laps=0, CW): must NOT stop at 1 lap (completes >1 lap on dark_mat).
    sim_cfg = replace(default_config.simulation, duration_s=22.0, target_laps=0, stop_on_offtrack=False)
    detector = LaneDetector(default_config.perception, profile_name="dark_mat_white_dash")
    controller = PidSpeedController(default_config.control)
    renderer = OverlayRenderer(default_config.overlay)
    pipeline = AutonomousPipeline(detector, controller, renderer)
    with SimulatorBackend(default_config, track_name="dark_mat", direction="cw", sim_cfg=sim_cfg, seed=0) as backend:
        summary = pipeline.run(backend, source_path="sim://dark_mat")
        rep = backend.build_report(pipeline_summary=summary, wall_time_s=1.0)
    assert rep.sim_time_s >= 21.9
    assert rep.laps_completed >= 1
    assert rep.progress_laps > 1.2
    assert rep.distance_m > 2.5
    assert rep.tracking_pct is not None and rep.tracking_pct > 90.0


def test_renderer_sign_chain_and_frame_drops(default_config: AppConfig) -> None:
    world = build_track("dark_mat", direction="ccw")
    x0, y0, yaw0 = world.start_pose()
    nx, ny = float(world.left_normals_xy[0, 0]), float(world.left_normals_xy[0, 1])

    ren = PerspectiveCameraRenderer(world, width=640, height=360, barrel_k1=-0.10)
    frame_left = ren.render(x0 + 0.03 * nx, y0 + 0.03 * ny, yaw0)
    det = LaneDetector(default_config.perception, profile_name="dark_mat_white_dash")
    ctrl = PidSpeedController(default_config.control)
    est = det.detect(FramePacket(timestamp=0.0, frame_idx=0, image=frame_left))
    assert est.valid and est.lateral_error > 0.05
    assert ctrl.compute(est, 0.0).wheel > 52.0

    sim_cfg = replace(default_config.simulation, frame_drop_prob=0.35, duration_s=1.0)
    with SimulatorBackend(default_config, track_name="dark_mat", sim_cfg=sim_cfg, seed=7, randomize=True) as b:
        f0 = b.read_frame()
        assert f0 is not None and b.get_battery_status() == BatteryLevel.FULL
        b.send_command(ControlCommand(wheel=50.0, speed=60.0))
        frames = [b.read_frame() for _ in range(10)]
        assert all(f is not None for f in frames)


def test_real_rectified_track_from_manifest(default_config: AppConfig, repo_root: Path) -> None:
    manifest = repo_root / "sim_tracks.yaml"
    entries = list_available_tracks(manifest)
    names = {e.name for e in entries}
    assert {"pink_70x100", "white_70x100_a", "white_70x100_b", "white_45x130", "dark_mat"} <= names

    sample_img = repo_root / "tracks" / "board_4_pink.jpeg"
    if not sample_img.is_file():
        pytest.skip("tracks/board_4_pink.jpeg not available")

    world = build_track("pink_70x100", direction="ccw", manifest_path=manifest)
    assert world.board_width_m == pytest.approx(0.70)
    assert world.board_height_m == pytest.approx(1.00)
    assert world.length_m > 1.5

    sim_cfg = replace(default_config.simulation, duration_s=3.0, target_laps=0, stop_on_offtrack=False)
    detector = LaneDetector(default_config.perception, profile_name=world.default_profile)
    controller = PidSpeedController(default_config.control)
    renderer = OverlayRenderer(default_config.overlay)
    pipeline = AutonomousPipeline(detector, controller, renderer)

    with SimulatorBackend(default_config, track=world, sim_cfg=sim_cfg, seed=0) as backend:
        summary = pipeline.run(backend, source_path="sim://pink_70x100")
        rep = backend.build_report(pipeline_summary=summary, wall_time_s=0.5)
        assert backend.last_command == ControlCommand.stop()

    assert rep.frames >= 60
    assert rep.distance_m > 0.2
    d = rep.to_dict()
    assert d["track"] == "pink_70x100"
    assert "off_track_count" in d and "off_track_seconds" in d and "tracking_pct" in d


def test_shortcut_across_lanes_is_counted_and_not_credited(default_config: AppConfig) -> None:
    with SimulatorBackend(default_config, track_name="dark_mat", direction="ccw", seed=0) as backend:
        track = backend.track
        far = len(track.centerline_xy) // 3
        x, y = (float(v) for v in track.centerline_xy[far])
        backend._physics.reset(x, y, 0.0)
        backend._record_metrics()
        report = backend.build_report()
    assert report.shortcut_events == 1
    assert report.progress_laps == 0.0
    assert report.to_dict()["shortcut_events"] == 1


def test_measured_car_model_adds_friction_steering_lag_and_trim_error(default_config: AppConfig) -> None:
    base = replace(default_config.simulation, latency_frames=0, throttle_response_tau_s=0.0)
    real = replace(
        base, steer_response_tau_s=0.25, static_drag_mps=0.05, steer_drag_mps=0.09, steer_center_error_pct=5.0
    )

    def settle(sim_cfg: SimulationConfig, wheel: float, steps: int = 60) -> CarState:
        phys = BicycleCarPhysics(sim_cfg, default_config.steering, default_config.throttle)
        for _ in range(steps):
            phys.step(ControlCommand(wheel=wheel, speed=50.0), 0.04)
        return phys.state

    straight, turning = settle(real, 55.0), settle(real, 100.0)
    assert abs(straight.steer_rad) < 1e-9  # 55 % is the true centre of this car
    assert settle(base, 55.0).speed_mps - straight.speed_mps == pytest.approx(0.05)
    assert turning.speed_mps < straight.speed_mps - 0.07  # scrubbing tyres slow the car in a turn
    assert abs(settle(real, 100.0, steps=3).steer_rad) < 0.5 * abs(turning.steer_rad)
    phys = BicycleCarPhysics(real, default_config.steering, default_config.throttle)
    for _ in range(20):
        phys.step(ControlCommand(wheel=100.0, speed=0.0), 0.04)
    assert phys.state.speed_mps == 0.0  # friction never pushes the car backwards


def test_throttle_curve_leaves_bytes_up_to_155_as_in_live_v3(repo_root: Path) -> None:
    v3, v4 = (load_config(repo_root / f"configs/config.live_{v}.yaml") for v in ("v3", "v4"))

    def cruise(cfg: AppConfig, byte: int) -> float:
        low, high = cfg.throttle.min_effective_byte, cfg.throttle.max_effective_byte
        sim = replace(cfg.simulation, latency_frames=0, throttle_response_tau_s=0.0, steer_center_error_pct=0.0)
        phys = BicycleCarPhysics(sim, cfg.steering, cfg.throttle)
        return phys.step(ControlCommand(wheel=50.0, speed=100.0 * (byte - low) / (high - low)), 0.04).speed_mps

    for byte in range(139, 156):
        assert cruise(v4, byte) == pytest.approx(cruise(v3, byte), abs=1e-9)
    speeds = [cruise(v4, byte) for byte in (155, 165, 175)]
    assert speeds == pytest.approx([0.36, 0.512, 0.664], abs=0.001)  # not cut off at 1.25 x byte 155


def test_a_wheel_over_the_line_is_counted_before_the_car_leaves_the_lane(default_config: AppConfig) -> None:
    sim = replace(default_config.simulation, body_width_m=0.034, camera_forward_m=0.0)
    backend = SimulatorBackend(replace(default_config, simulation=sim), track_name="white_45x130", direction="cw")
    backend.open()
    x, y, yaw = backend.track.start_pose()
    half = float(backend.track.local_half_width_m[0])
    for inside_m, over in ((0.025, False), (0.010, True)):  # middle of the car to the line; half a car is 17 mm
        side = half - inside_m
        backend._physics.reset(x + side * backend.track.left_normals_xy[0, 0], y + side * backend.track.left_normals_xy[0, 1], yaw)
        backend._record_metrics()
        report = backend.build_report()
        assert report.off_track_events == 0
        assert report.wheel_over_line_events == int(over)
        assert report.min_wheel_clearance_m == pytest.approx(inside_m - 0.017, abs=0.002)


def test_the_camera_sits_in_front_of_the_axle(default_config: AppConfig) -> None:
    pictures = []
    for forward_m, ahead_m in ((0.0, 0.025), (0.025, 0.0)):
        sim = replace(default_config.simulation, camera_forward_m=forward_m)
        backend = SimulatorBackend(replace(default_config, simulation=sim), track_name="white_45x130", direction="cw")
        backend.open()
        x, y, yaw = backend.track.start_pose()
        backend._physics.reset(x + ahead_m * math.cos(yaw), y + ahead_m * math.sin(yaw), yaw)
        packet = backend.read_frame()
        assert packet is not None
        pictures.append(packet.image)
    assert np.array_equal(*pictures)
