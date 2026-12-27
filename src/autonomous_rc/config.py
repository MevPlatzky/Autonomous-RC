"""Typed YAML configuration loader with strict validation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CarConfig:
    """Addresses and video options of the car."""

    ip: str
    control_port: int
    rtsp_url: str
    rtsp_substream_candidates: tuple[str, ...]
    rtsp_transport: str
    rtsp_ffmpeg_options: str
    rtsp_buffer_size: int
    connect_timeout_s: float
    rtsp_decoder_threads: int = 1  # each extra H.264 decoder thread holds back one more picture


@dataclass(frozen=True)
class ProtocolConfig:
    """Layout and timing of the control packets."""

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
    """Steering bytes: straight ahead, and the limit to each side."""

    center_byte: int
    left_max_offset: int
    right_max_offset: int
    step_percent: float
    invert: bool
    min_byte: int = 0
    max_byte: int = 255


@dataclass(frozen=True)
class ThrottleConfig:
    """Throttle bytes: stop, the slowest one that moves the car, and the upper limit."""

    stop_byte: int
    min_effective_byte: int
    max_effective_byte: int
    reverse_test_offset: int
    invert: bool
    # Measured (byte, m/s) points: the speed a throttle byte stands for on a straight, before friction.
    # Shared by the simulator and the car model in the controller. Empty = one straight line through
    # simulation.max_speed_mps / control.plant_speed_mps, as in the configs up to live_v3.
    speed_curve: tuple[tuple[float, float], ...] = ()
    # Driving backwards. Off by default: a reverse command then stops the car instead.
    allow_reverse: bool = False
    reverse_min_byte: int = 118  # slowest byte that should roll backwards (mirror of 138, not measured)
    reverse_max_byte: int = 92  # fastest one used; a course mate backs up with it on the same car model


@dataclass(frozen=True)
class SafetyConfig:
    """Time limits after which the car is stopped."""

    heartbeat_interval_s: float
    watchdog_timeout_ms: float  # an emergency stop can be released only with a picture younger than this
    stop_burst_count: int
    stop_burst_interval_s: float
    stall_hold_s: float = 0.3  # no picture / no sent packet for this long: neutral, wait, resume by itself
    stall_fault_s: float = 3.5  # silence for this long: FAULT, the user has to reconnect
    stream_reopen_s: float = 1.2  # no picture for this long: reopen the video stream (a 1 s stall heals faster alone)


@dataclass(frozen=True)
class BatteryConfig:
    """Driving minutes at which the battery estimate changes. Not measured."""

    full_until_minutes: float
    medium_until_minutes: float


@dataclass(frozen=True)
class SmokeTestConfig:
    """Speeds and clip settings of scripts/hardware_smoke_test.py."""

    default_clip_duration_s: float
    output_dir: str
    display_width: int
    display_height: int
    default_forward_speed: float


@dataclass(frozen=True)
class VideoFileConfig:
    """Playback of recorded videos."""

    fallback_fps: float


@dataclass(frozen=True)
class TrackProfileConfig:
    """One kind of board: dark lines on a light surface, or the opposite."""

    polarity: str
    morph_kernel_width: int
    contrast_threshold: int
    max_marking_saturation: int | None
    min_component_area: int
    max_component_area: int
    max_stroke_width_ratio: float
    max_dash_height_ratio: float
    max_row_fill_ratio: float
    filter_solid_borders: bool
    use_border_midpoint_fallback: bool
    min_lane_width_ratio: float
    max_lane_width_ratio: float
    road_color_bgr: tuple[int, int, int] | None
    road_color_tolerance: float
    max_chroma_residual: float | None = 50.0


@dataclass(frozen=True)
class PerceptionConfig:
    """Lane detection: picture size, region of interest, thresholds, smoothing."""

    working_width: int
    resize_interpolation: str
    roi_top_ratio: float
    roi_bottom_ratio: float
    roi_top_width_ratio: float
    roi_bottom_width_ratio: float
    lookahead_ratio: float
    blur_kernel_size: int
    num_scanlines: int
    fit_degree: int
    ema_alpha: float
    min_confidence: float
    max_coast_frames: int
    coast_decay: float
    lost_decay: float
    gating_width_ratio: float
    max_err_jump: float
    reacquire_confirm_frames: int
    default_profile: str
    profiles: dict[str, TrackProfileConfig]
    border_tracking: bool = True
    border_kernel_height: int = 15
    border_min_width_ratio: float = 0.20
    single_border_fallback: bool = True
    horizon_ratio: float = 0.47
    focal_ratio: float = 0.383
    edge_margin_ratio: float = 0.55
    edge_bias_max: float = 0.15
    # Early turn-in when the outer border crosses ahead; distances are in camera heights (~5.2 cm).
    turn_in_bias: float = 0.0
    turn_in_start_z: float = 4.0
    turn_in_full_z: float = 2.5
    turn_in_left_extra_z: float = 0.0
    # Follow the dash sequence on the ground plane to this path length for preview_heading (0 = off).
    dash_chain_z: float = 0.0
    # Wide entry: shift outward while the turn is only visible at this longer path length.
    wide_entry_bias: float = 0.0
    wide_entry_z: float = 5.5
    max_err_rate: float = 0.0  # largest change of lateral_error per second passed to the controller; 0 = no limit
    gap_contrast_ratio: float = 0.0  # ink must have this share of the contrast beside it, so gaps stay gaps; 0 = off
    confirm_sweep: float = 0.15  # a jump that moves on by up to this much per picture still counts as confirmed


@dataclass(frozen=True)
class ControlConfig:
    """PID gains, braking before turns, and compensation of the car's delay."""

    kp: float
    ki: float
    kd: float
    integral_limit: float
    derivative_alpha: float
    dt_min_s: float
    dt_max_s: float
    nominal_dt_s: float
    lost_integral_decay: float
    max_wheel_step: float
    min_speed: float
    max_speed: float
    lost_lane_speed: float
    curvature_speed_weight: float
    speed_curve_power: float
    preview_speed_weight: float = 0.5
    derivative_dt_min_s: float = 0.02
    # Defaults below reproduce the plain PID behaviour for configs that do not set them.
    left_steer_gain: float = 1.0
    preview_steer_gain: float = 0.0
    lane_bias: float = 0.0
    speed_deadband: float = 0.0
    lost_hold_s: float = 0.0
    lost_hold_decay: float = 1.0
    lost_hold_speed: float = 0.0
    lost_hold_min_turn: float = 40.0
    # While coasting, keep the last seen turn of at least this many wheel percent, also when the fading
    # error and the delay compensation ask for the opposite side. 0 = off.
    coast_hold_turn: float = 0.0
    # With the line farther than this to one side, delay compensation may straighten the wheel but not steer
    # away from the line. Error and heading are clipped, so the pending yaw can outweigh them. 1 = off.
    delay_comp_keep_error: float = 1.0
    # Delay compensation: subtracts the yaw that commands already sent will still produce.
    # 0 = off. The plant_* values describe the car (measured from an overhead video).
    delay_comp: float = 0.0
    plant_delay_s: float = 0.26  # command -> first visible reaction in the video
    plant_steer_tau_s: float = 0.25  # first-order lag of the front wheels
    plant_speed_tau_s: float = 0.32  # first-order lag of the speed
    plant_speed_mps: float = 0.439  # speed per 100% throttle before friction
    plant_static_drag_mps: float = 0.067
    plant_steer_drag_mps: float = 0.094  # speed lost at full steering lock
    plant_curvature_left: float = 5.6  # 1/m at full lock
    plant_curvature_right: float = 11.3
    turn_throttle_boost: float = 0.0  # extra throttle percent at full lock, against tyre drag
    # (throttle percent, m/s) points derived from throttle.speed_curve by load_config; replaces plant_speed_mps.
    plant_speed_curve: tuple[tuple[float, float], ...] = ()
    # Speed limit from the free road the camera sees: the car must still be able to slow down to
    # sight_turn_speed_mps where the road ends in a turn. 0 = off.
    sight_turn_speed_mps: float = 0.0
    sight_margin_m: float = 0.0  # of the seen distance, this much is kept in reserve
    sight_camera_height_m: float = 0.052  # turns the detector's camera heights into metres
    # Throttle for the speed wanted this much later, given the modelled speed now. 0 = off.
    speed_lead_s: float = 0.0
    speed_lead_floor: float = 0.0  # lowest throttle percent it may ask for while slowing down
    # Hairpins: once the wheel has been near full lock for long_turn_s, the throttle falls to long_turn_speed percent
    # (over the same time again), because the car runs wide at the end of a long turn. Short turns keep their speed.
    long_turn_s: float = 0.0  # 0 = off
    long_turn_speed: float = 0.0


@dataclass(frozen=True)
class OverlayConfig:
    """Look of the line and gauges drawn on the video."""

    centerline_color_bgr: tuple[int, int, int]
    centerline_thickness: int
    lookahead_radius: int
    show_roi_guide: bool
    hud_alpha: float
    border_color_bgr: tuple[int, int, int] = (255, 255, 0)


@dataclass(frozen=True)
class RecorderConfig:
    """Files and queue of the race recorder."""

    output_dir: str
    codec: str
    queue_size: int
    mode: str


@dataclass(frozen=True)
class SimulationConfig:
    """Model of the car and its camera in the simulator."""

    default_track: str = "pink_70x100"
    tracks_manifest: str = "sim_tracks.yaml"
    default_direction: str = "ccw"
    width: int = 640
    height: int = 360
    fps: float = 25.3
    duration_s: float = 60.0
    target_laps: int = 0
    stop_on_offtrack: bool = False
    camera_height_m: float = 0.052
    camera_pitch_deg: float = 2.5
    camera_hfov_deg: float = 105.0
    barrel_k1: float = -0.10
    wheelbase_m: float = 0.040
    max_speed_mps: float = 0.308
    ref_throttle_byte: int = 155
    left_max_steer_deg: float = 13.7
    right_max_steer_deg: float = 22.0
    throttle_response_tau_s: float = 0.08
    latency_frames: int = 2
    frame_drop_prob: float = 0.0
    brightness_jitter: float = 0.12
    contrast_jitter: float = 0.08
    shadow_strength: float = 0.15
    noise_std: float = 4.0
    start_lateral_jitter_m: float = 0.015
    start_yaw_jitter_deg: float = 6.0
    # Measured on the real car; 0 keeps the ideal car of the older configs.
    steer_response_tau_s: float = 0.0
    static_drag_mps: float = 0.0
    steer_drag_mps: float = 0.0
    # Wheel offset (percent) at which the car really goes straight while steering.center_byte is sent for
    # 50 %; < 0: it needs a little left. Also the first guess of the track map, which keeps learning it.
    steer_center_error_pct: float = 0.0
    # The camera sits this far in front of the point the car turns about (its rear axle). In a turn it
    # reaches the bend before the body does, so steering at the right moment for the camera is too early.
    camera_forward_m: float = 0.0
    body_width_m: float = 0.034  # tyre to tyre; only for counting wheels over a lane line
    # Backwards: speed compared with forwards at the mirrored byte, and the time constant while the motor
    # brakes the rolling car. From a course mate's 41 brakings on the same model; not measured on ours yet.
    reverse_speed_share: float = 0.55
    reverse_brake_tau_s: float = 0.20

    @property
    def max_episode_time_s(self) -> float:
        return self.duration_s

    @property
    def terminate_on_off_track(self) -> bool:
        return self.stop_on_offtrack


@dataclass(frozen=True)
class MappingConfig:
    """Track map learned while driving, and the racing line used from the second lap on."""

    enabled: bool = False  # learn the map and show it
    assist: bool = True  # also let it slow the car before turns and use the road width
    # Car model used when the control section holds no measured car (control.delay_comp = 0).
    use_measured_car: bool = True
    speed_mps: float = 0.308  # at full throttle (byte 155)
    wheelbase_m: float = 0.040
    left_max_steer_deg: float = 13.7  # turning radius about 16.4 cm
    right_max_steer_deg: float = 22.0  # about 9.9 cm
    # Camera geometry for measuring on the ground. 0 = the values the detector and the simulator use.
    # On a real car take the horizon from a straight: it is the row where both borders would meet.
    horizon_ratio: float = 0.0
    focal_ratio: float = 0.0
    camera_height_m: float = 0.0
    barrel_k1: float = 0.0  # > 0: the edges of the picture are squeezed (wide-angle lens)
    # Measure turning and distance in the pictures instead of computing them from the commands. The two
    # factors correct what the measurement misses; they were found with a film taken from above.
    visual_odometry: bool = False
    visual_yaw_scale: float = 1.0
    visual_forward_scale: float = 1.0
    # Virtual road.
    car_width_m: float = 0.045
    safety_margin_m: float = 0.010
    bin_m: float = 0.015
    max_range_m: float = 0.20  # border points farther ahead than this are too inaccurate
    min_lap_m: float = 1.2
    # Racing plan.
    max_throttle: float = 75.0  # percent
    max_speed_mps: float = 0.22
    lateral_accel_mps2: float = 0.30  # curve speed = sqrt(this / curvature)
    brake_mps2: float = 0.12
    accel_mps2: float = 0.25
    line_lead_m: float = 0.10  # lean toward the racing line this far ahead of the car
    line_gain: float = 3.0  # wheel percent per centimetre between the racing line and the lane centre
    wheel_authority: float = 8.0  # largest wheel percent the map may add
    brake_lead_m: float = 0.0  # ask for the planned throttle this much earlier
    # Share of the planned slowdown before a turn that is applied. The camera already brakes, so in
    # simulation more than this only costs lap time; raise it if the real car enters turns too fast.
    brake_share: float = 0.3
    # A lap whose closing error is larger than any of these gives a distorted map: draw it, never use it.
    max_closure_angle_deg: float = 25.0
    max_closure_pos_cm: float = 12.0  # about one lane width
    max_closure_scale_error: float = 0.10  # share by which the distances had to be stretched or shrunk


@dataclass(frozen=True)
class BehaviorConfig:
    """Traffic rules above lane keeping (behavior.CityDriver). They act only where a program hands a CityDriver to the pipeline;
    today that is scripts/run_city.py, never the real car."""

    lane_offset_m: float = 0.0  # where to drive, from the middle line; > 0 is the right lane
    half_road_m: float = 0.10  # middle line to the solid line
    car_width_m: float = 0.04
    camera_height_m: float = 0.039
    may_cross_line: bool = True  # drive around things over the middle line
    # Distances are from the camera, whose lens is about 3 cm behind the front bumper.
    sight_m: float = 0.80  # sightings farther away are ignored
    blind_m: float = 0.12  # closer things may be out of the picture and are remembered instead
    gap_m: float = 0.10  # rest this far before an obstacle or a car
    car_gap_m: float = 0.34  # behind a car: far enough to pull out if it stays there
    person_gap_m: float = 0.12
    sign_gap_m: float = 0.08
    light_gap_m: float = 0.18  # the light stands this far behind its stop line, so that a waiting car sees it
    side_margin_m: float = 0.015  # least free space beside an obstacle while passing it
    extra_side_m: float = 0.015  # and this much more where the road is wide enough
    border_margin_m: float = 0.005
    back_up_m: float = 0.25  # longest way driven backwards to get room, if throttle.allow_reverse
    back_up_speed: float = 45.0  # percent of the reverse range
    avoid_from_m: float = 0.55  # start driving around this far ahead
    passed_m: float = 0.08  # a thing this far behind the camera is behind the whole car
    offset_step: float = 0.5  # sideways metres per driven metre
    # Speeds. The real car cannot hold much less than about 0.1 m/s.
    top_mps: float = 0.25  # on a free road; faster, the car cannot stop for what it sees late
    crawl_mps: float = 0.08
    careful_mps: float = 0.13
    mps_per_sign_unit: float = 0.005  # a "30" sign means 0.15 m/s
    limit_length_m: float = 1.0
    warning_length_m: float = 0.40
    stop_wait_s: float = 1.0
    parked_after_s: float = 1.5
    min_sightings: int = 2  # a single wrong detection must not stop the car
    memory_s: float = 0.6
    person_memory_s: float = 1.5
    red_timeout_s: float = 20.0


@dataclass(frozen=True)
class AppConfig:
    """All sections of one YAML file."""

    car: CarConfig
    protocol: ProtocolConfig
    steering: SteeringConfig
    throttle: ThrottleConfig
    safety: SafetyConfig
    battery: BatteryConfig
    smoke_test: SmokeTestConfig
    video_file: VideoFileConfig
    perception: PerceptionConfig
    control: ControlConfig
    overlay: OverlayConfig
    recorder: RecorderConfig
    simulation: SimulationConfig = SimulationConfig()
    mapping: MappingConfig = MappingConfig()
    behavior: BehaviorConfig = BehaviorConfig()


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


def _optional_float(section: dict[str, Any], key: str, section_name: str, default: float) -> float:
    return _require_float(section, key, section_name) if key in section else default


def _optional_int(section: dict[str, Any], key: str, section_name: str, default: int) -> int:
    return _require_int(section, key, section_name) if key in section else default


def _optional_bool(section: dict[str, Any], key: str, section_name: str, default: bool) -> bool:
    return _require_bool(section, key, section_name) if key in section else default


def _require_bgr_tuple(
    section: dict[str, Any],
    key: str,
    section_name: str,
    *,
    allow_none: bool = False,
) -> tuple[int, int, int] | None:
    val = section.get(key)
    if val is None and allow_none:
        return None
    if (
        not isinstance(val, list)
        or len(val) != 3
        or not all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in val)
    ):
        suffix = " or null" if allow_none else ""
        raise ValueError(
            f"'{section_name}.{key}' must be a list of 3 integers in 0..255{suffix}"
        )
    return (val[0], val[1], val[2])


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

    decoder_threads = _optional_int(sec, "rtsp_decoder_threads", "car", CarConfig.rtsp_decoder_threads)
    if decoder_threads < 1:
        raise ValueError("'car.rtsp_decoder_threads' must be >= 1")

    return CarConfig(
        ip=ip,
        control_port=control_port,
        rtsp_url=rtsp_url,
        rtsp_substream_candidates=candidates,
        rtsp_transport=rtsp_transport,
        rtsp_ffmpeg_options=rtsp_ffmpeg_options,
        rtsp_buffer_size=rtsp_buffer_size,
        connect_timeout_s=connect_timeout_s,
        rtsp_decoder_threads=decoder_threads,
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
    min_byte = _require_int(sec, "min_byte", "steering") if "min_byte" in sec else 0
    max_byte = _require_int(sec, "max_byte", "steering") if "max_byte" in sec else 255
    if not (0 <= min_byte < center_byte < max_byte <= 255):
        raise ValueError("'steering' must satisfy 0 <= min_byte < center_byte < max_byte <= 255")

    left_max_offset = _require_int(sec, "left_max_offset", "steering")
    right_max_offset = _require_int(sec, "right_max_offset", "steering")
    if not (1 <= left_max_offset <= 127):
        raise ValueError("'steering.left_max_offset' must be in range 1..127")
    if not (1 <= right_max_offset <= 127):
        raise ValueError("'steering.right_max_offset' must be in range 1..127")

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
        min_byte=min_byte,
        max_byte=max_byte,
    )


def _parse_throttle(raw: dict[str, Any]) -> ThrottleConfig:
    sec = _require_section(raw, "throttle")
    stop_byte = _require_int(sec, "stop_byte", "throttle")
    min_eff = _require_int(sec, "min_effective_byte", "throttle")
    max_eff = _require_int(sec, "max_effective_byte", "throttle")
    rev_off = _require_int(sec, "reverse_test_offset", "throttle")

    if not (0 <= stop_byte < min_eff <= max_eff <= 255):
        raise ValueError(
            "'throttle' must satisfy 0 <= stop_byte < min_effective_byte <= max_effective_byte <= 255"
        )
    if not (0 <= rev_off <= 127):
        raise ValueError("'throttle.reverse_test_offset' must be in range 0..127")

    max_fwd_offset = max_eff - stop_byte
    for label, candidate in (
        ("stop_byte - (max_effective_byte - stop_byte)", stop_byte - max_fwd_offset),
        ("stop_byte + reverse_test_offset", stop_byte + rev_off),
        ("stop_byte - reverse_test_offset", stop_byte - rev_off),
    ):
        if not (0 <= candidate <= 255):
            raise ValueError(f"'throttle' {label} ({candidate}) must remain in range 0..255")

    invert = _require_bool(sec, "invert", "throttle")
    allow_reverse = _optional_bool(sec, "allow_reverse", "throttle", ThrottleConfig.allow_reverse)
    rev_min = _require_int(sec, "reverse_min_byte", "throttle") if "reverse_min_byte" in sec else ThrottleConfig.reverse_min_byte
    rev_max = _require_int(sec, "reverse_max_byte", "throttle") if "reverse_max_byte" in sec else ThrottleConfig.reverse_max_byte
    if allow_reverse and not (0 <= rev_max <= rev_min < stop_byte):
        raise ValueError("'throttle' must satisfy 0 <= reverse_max_byte <= reverse_min_byte < stop_byte")
    return ThrottleConfig(
        stop_byte=stop_byte,
        min_effective_byte=min_eff,
        max_effective_byte=max_eff,
        reverse_test_offset=rev_off,
        invert=invert,
        speed_curve=_parse_speed_curve(sec, min_eff, max_eff),
        allow_reverse=allow_reverse,
        reverse_min_byte=rev_min,
        reverse_max_byte=rev_max,
    )


def _parse_speed_curve(sec: dict[str, Any], min_byte: int, max_byte: int) -> tuple[tuple[float, float], ...]:
    raw = sec.get("speed_curve")
    if raw is None:
        return ()
    try:
        curve = tuple((float(byte), float(speed)) for byte, speed in raw)
    except (TypeError, ValueError):
        raise ValueError("'throttle.speed_curve' must be a list of [byte, m/s] pairs") from None
    rising = all(a[0] < b[0] and a[1] < b[1] for a, b in zip(curve, curve[1:]))
    if len(curve) < 2 or not rising or curve[0] != (float(min_byte), 0.0) or curve[-1][0] < max_byte:
        raise ValueError(
            "'throttle.speed_curve' must rise from [min_effective_byte, 0] and reach max_effective_byte"
        )
    return curve


def _with_speed_curve(control: ControlConfig, throttle: ThrottleConfig) -> ControlConfig:
    """Express the measured byte curve in the throttle percent that the controller works with."""
    span = throttle.max_effective_byte - throttle.min_effective_byte
    if not throttle.speed_curve or span <= 0:
        return control
    points = tuple(
        (100.0 * (byte - throttle.min_effective_byte) / span, speed) for byte, speed in throttle.speed_curve
    )
    return replace(control, plant_speed_curve=points)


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
    hold = _optional_float(sec, "stall_hold_s", "safety", SafetyConfig.stall_hold_s)
    fault = _optional_float(sec, "stall_fault_s", "safety", SafetyConfig.stall_fault_s)
    reopen = _optional_float(sec, "stream_reopen_s", "safety", SafetyConfig.stream_reopen_s)
    if not 0 < hold <= 1.0:  # the car drives blind during this time
        raise ValueError("'safety.stall_hold_s' must be in (0, 1]")
    if not hold < fault:
        raise ValueError("'safety.stall_fault_s' must be > stall_hold_s")
    if not hold <= reopen < fault:  # an interrupted read may still return one old picture
        raise ValueError("'safety.stream_reopen_s' must be >= stall_hold_s and < stall_fault_s")

    return SafetyConfig(
        heartbeat_interval_s=heartbeat,
        watchdog_timeout_ms=watchdog,
        stop_burst_count=burst_count,
        stop_burst_interval_s=burst_interval,
        stall_hold_s=hold,
        stall_fault_s=fault,
        stream_reopen_s=reopen,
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


def _parse_track_profile(name: str, sec: Any) -> TrackProfileConfig:
    ctx = f"perception.profiles.{name}"
    if not isinstance(sec, dict):
        raise ValueError(f"'{ctx}' must be a mapping")

    polarity = _require_non_empty_str(sec, "polarity", ctx)
    if polarity not in {"light_on_dark", "dark_on_light"}:
        raise ValueError(f"'{ctx}.polarity' must be 'light_on_dark' or 'dark_on_light'")

    morph_kernel_width = _require_int(sec, "morph_kernel_width", ctx)
    if morph_kernel_width < 3 or morph_kernel_width % 2 == 0:
        raise ValueError(f"'{ctx}.morph_kernel_width' must be an odd integer >= 3")

    contrast_threshold = _require_int(sec, "contrast_threshold", ctx)
    if not (0 <= contrast_threshold <= 255):
        raise ValueError(f"'{ctx}.contrast_threshold' must be in range 0..255")

    max_sat_raw = sec.get("max_marking_saturation")
    if max_sat_raw is None:
        max_marking_saturation: int | None = None
    elif isinstance(max_sat_raw, bool) or not isinstance(max_sat_raw, int) or not (0 <= max_sat_raw <= 255):
        raise ValueError(f"'{ctx}.max_marking_saturation' must be null or an integer in 0..255")
    else:
        max_marking_saturation = max_sat_raw

    min_area = _require_int(sec, "min_component_area", ctx)
    max_area = _require_int(sec, "max_component_area", ctx)
    if not (1 <= min_area < max_area):
        raise ValueError(f"'{ctx}' must satisfy 1 <= min_component_area < max_component_area")

    max_stroke_w = _require_float(sec, "max_stroke_width_ratio", ctx)
    max_dash_h = _require_float(sec, "max_dash_height_ratio", ctx)
    max_row_fill = _require_float(sec, "max_row_fill_ratio", ctx)
    for key, val in (
        ("max_stroke_width_ratio", max_stroke_w),
        ("max_dash_height_ratio", max_dash_h),
        ("max_row_fill_ratio", max_row_fill),
    ):
        if not (0.0 < val <= 1.0):
            raise ValueError(f"'{ctx}.{key}' must be in range (0, 1]")

    filter_solid_borders = _require_bool(sec, "filter_solid_borders", ctx)
    use_border_midpoint_fallback = _require_bool(sec, "use_border_midpoint_fallback", ctx)

    min_lane_w = _require_float(sec, "min_lane_width_ratio", ctx)
    max_lane_w = _require_float(sec, "max_lane_width_ratio", ctx)
    if not (0.0 < min_lane_w < max_lane_w <= 1.0):
        raise ValueError(
            f"'{ctx}' must satisfy 0 < min_lane_width_ratio < max_lane_width_ratio <= 1"
        )

    road_color_bgr = _require_bgr_tuple(sec, "road_color_bgr", ctx, allow_none=True)
    road_color_tolerance = _require_float(sec, "road_color_tolerance", ctx)
    if road_color_tolerance <= 0.0:
        raise ValueError(f"'{ctx}.road_color_tolerance' must be > 0")

    residual_raw = sec.get("max_chroma_residual", 50.0)
    max_chroma_residual = (
        None if residual_raw is None else _require_float({"max_chroma_residual": residual_raw}, "max_chroma_residual", ctx)
    )
    if max_chroma_residual is not None and max_chroma_residual <= 0.0:
        raise ValueError(f"'{ctx}.max_chroma_residual' must be null or > 0")

    return TrackProfileConfig(
        polarity=polarity,
        morph_kernel_width=morph_kernel_width,
        contrast_threshold=contrast_threshold,
        max_marking_saturation=max_marking_saturation,
        min_component_area=min_area,
        max_component_area=max_area,
        max_stroke_width_ratio=max_stroke_w,
        max_dash_height_ratio=max_dash_h,
        max_row_fill_ratio=max_row_fill,
        filter_solid_borders=filter_solid_borders,
        use_border_midpoint_fallback=use_border_midpoint_fallback,
        min_lane_width_ratio=min_lane_w,
        max_lane_width_ratio=max_lane_w,
        road_color_bgr=road_color_bgr,
        road_color_tolerance=road_color_tolerance,
        max_chroma_residual=max_chroma_residual,
    )


def _parse_perception(raw: dict[str, Any]) -> PerceptionConfig:
    sec = _require_section(raw, "perception")
    working_width = _require_int(sec, "working_width", "perception")
    if not (160 <= working_width <= 640):
        raise ValueError("'perception.working_width' must be in range 160..640")

    resize_interpolation = _require_non_empty_str(sec, "resize_interpolation", "perception").lower()
    if resize_interpolation not in {"area", "linear"}:
        raise ValueError("'perception.resize_interpolation' must be 'area' or 'linear'")

    roi_top = _require_float(sec, "roi_top_ratio", "perception")
    roi_bottom = _require_float(sec, "roi_bottom_ratio", "perception")
    if not (0.0 <= roi_top < roi_bottom <= 1.0):
        raise ValueError("'perception' must satisfy 0 <= roi_top_ratio < roi_bottom_ratio <= 1")

    roi_top_w = _require_float(sec, "roi_top_width_ratio", "perception")
    roi_bottom_w = _require_float(sec, "roi_bottom_width_ratio", "perception")
    if not (0.1 <= roi_top_w <= 1.0) or not (0.1 <= roi_bottom_w <= 1.0):
        raise ValueError("'perception' ROI width ratios must be in range [0.1, 1.0]")

    lookahead = _require_float(sec, "lookahead_ratio", "perception")
    if not (0.0 <= lookahead <= 1.0):
        raise ValueError("'perception.lookahead_ratio' must be in range [0.0, 1.0]")

    blur_k = _require_int(sec, "blur_kernel_size", "perception")
    if blur_k < 1 or blur_k % 2 == 0:
        raise ValueError("'perception.blur_kernel_size' must be an odd integer >= 1")

    num_scanlines = _require_int(sec, "num_scanlines", "perception")
    if num_scanlines < 2:
        raise ValueError("'perception.num_scanlines' must be >= 2")

    fit_degree = _require_int(sec, "fit_degree", "perception")
    if fit_degree not in {1, 2}:
        raise ValueError("'perception.fit_degree' must be 1 or 2")

    ema_alpha = _require_float(sec, "ema_alpha", "perception")
    if not (0.0 < ema_alpha <= 1.0):
        raise ValueError("'perception.ema_alpha' must be in range (0, 1]")

    min_conf = _require_float(sec, "min_confidence", "perception")
    if not (0.0 <= min_conf <= 1.0):
        raise ValueError("'perception.min_confidence' must be in range [0, 1]")

    max_coast = _require_int(sec, "max_coast_frames", "perception")
    if max_coast < 0:
        raise ValueError("'perception.max_coast_frames' must be >= 0")

    coast_decay = _require_float(sec, "coast_decay", "perception")
    if not (0.0 < coast_decay <= 1.0):
        raise ValueError("'perception.coast_decay' must be in range (0, 1]")

    lost_decay = _require_float(sec, "lost_decay", "perception")
    if not (0.0 <= lost_decay <= 1.0):
        raise ValueError("'perception.lost_decay' must be in range [0, 1]")

    gating_w = _require_float(sec, "gating_width_ratio", "perception")
    if not (0.02 < gating_w <= 1.0):
        raise ValueError("'perception.gating_width_ratio' must be in range (0.02, 1.0]")

    max_err_jump = _require_float(sec, "max_err_jump", "perception")
    if not (0.05 <= max_err_jump <= 2.0):
        raise ValueError("'perception.max_err_jump' must be in range [0.05, 2.0]")

    reacquire_confirm_frames = _require_int(sec, "reacquire_confirm_frames", "perception")
    if reacquire_confirm_frames < 1:
        raise ValueError("'perception.reacquire_confirm_frames' must be >= 1")

    profiles_raw = sec.get("profiles")
    if not isinstance(profiles_raw, dict) or not profiles_raw:
        raise ValueError("'perception.profiles' must be a non-empty mapping")

    profiles: dict[str, TrackProfileConfig] = {}
    for name, profile_data in profiles_raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("'perception.profiles' keys must be non-empty strings")
        profiles[name.strip()] = _parse_track_profile(name.strip(), profile_data)

    default_profile = _require_non_empty_str(sec, "default_profile", "perception")
    if default_profile not in profiles:
        raise ValueError(
            f"'perception.default_profile' ('{default_profile}') not found in perception.profiles"
        )

    border_kernel_height = (
        _require_int(sec, "border_kernel_height", "perception") if "border_kernel_height" in sec else 15
    )
    if border_kernel_height < 3 or border_kernel_height % 2 == 0:
        raise ValueError("'perception.border_kernel_height' must be an odd integer >= 3")
    border_min_width = _optional_float(sec, "border_min_width_ratio", "perception", 0.20)
    if not (0.05 <= border_min_width <= 1.0):
        raise ValueError("'perception.border_min_width_ratio' must be in range [0.05, 1.0]")
    horizon_ratio = _optional_float(sec, "horizon_ratio", "perception", 0.47)
    if not (0.0 <= horizon_ratio < roi_top):
        raise ValueError("'perception.horizon_ratio' must be >= 0 and above roi_top_ratio")
    focal_ratio = _optional_float(sec, "focal_ratio", "perception", 0.383)
    if focal_ratio <= 0.0:
        raise ValueError("'perception.focal_ratio' must be > 0")
    edge_margin = _optional_float(sec, "edge_margin_ratio", "perception", 0.55)
    if not (0.0 < edge_margin <= 1.0):
        raise ValueError("'perception.edge_margin_ratio' must be in range (0, 1]")
    edge_bias_max = _optional_float(sec, "edge_bias_max", "perception", 0.15)
    if not (0.0 <= edge_bias_max <= 0.5):
        raise ValueError("'perception.edge_bias_max' must be in range [0, 0.5]")
    turn_in_bias = _optional_float(sec, "turn_in_bias", "perception", 0.0)
    if not (0.0 <= turn_in_bias <= 1.0):
        raise ValueError("'perception.turn_in_bias' must be in range [0, 1]")
    turn_in_start = _optional_float(sec, "turn_in_start_z", "perception", 4.0)
    turn_in_full = _optional_float(sec, "turn_in_full_z", "perception", 2.5)
    if not (0.0 < turn_in_full < turn_in_start <= 10.0):
        raise ValueError("'perception' must satisfy 0 < turn_in_full_z < turn_in_start_z <= 10")
    turn_in_left = _optional_float(sec, "turn_in_left_extra_z", "perception", 0.0)
    if not (0.0 <= turn_in_left <= 5.0):
        raise ValueError("'perception.turn_in_left_extra_z' must be in range [0, 5]")
    chain_z = _optional_float(sec, "dash_chain_z", "perception", 0.0)
    if not (0.0 <= chain_z <= 10.0):
        raise ValueError("'perception.dash_chain_z' must be in range [0, 10]")
    wide_bias = _optional_float(sec, "wide_entry_bias", "perception", 0.0)
    if not (0.0 <= wide_bias <= 0.5):
        raise ValueError("'perception.wide_entry_bias' must be in range [0, 0.5]")
    wide_z = _optional_float(sec, "wide_entry_z", "perception", 5.5)
    if not (0.0 < wide_z <= 10.0):
        raise ValueError("'perception.wide_entry_z' must be in range (0, 10]")
    max_err_rate = _optional_float(sec, "max_err_rate", "perception", 0.0)
    if max_err_rate < 0.0:
        raise ValueError("'perception.max_err_rate' must be >= 0")
    gap_contrast = _optional_float(sec, "gap_contrast_ratio", "perception", 0.0)
    if not (0.0 <= gap_contrast < 1.0):
        raise ValueError("'perception.gap_contrast_ratio' must be in range [0, 1)")
    confirm_sweep = _optional_float(sec, "confirm_sweep", "perception", 0.15)
    if not (0.15 <= confirm_sweep <= 1.0):
        raise ValueError("'perception.confirm_sweep' must be in range [0.15, 1]")

    return PerceptionConfig(
        working_width=working_width,
        resize_interpolation=resize_interpolation,
        roi_top_ratio=roi_top,
        roi_bottom_ratio=roi_bottom,
        roi_top_width_ratio=roi_top_w,
        roi_bottom_width_ratio=roi_bottom_w,
        lookahead_ratio=lookahead,
        blur_kernel_size=blur_k,
        num_scanlines=num_scanlines,
        fit_degree=fit_degree,
        ema_alpha=ema_alpha,
        min_confidence=min_conf,
        max_coast_frames=max_coast,
        coast_decay=coast_decay,
        lost_decay=lost_decay,
        gating_width_ratio=gating_w,
        max_err_jump=max_err_jump,
        reacquire_confirm_frames=reacquire_confirm_frames,
        default_profile=default_profile,
        profiles=profiles,
        border_tracking=_optional_bool(sec, "border_tracking", "perception", True),
        border_kernel_height=border_kernel_height,
        border_min_width_ratio=border_min_width,
        single_border_fallback=_optional_bool(sec, "single_border_fallback", "perception", True),
        horizon_ratio=horizon_ratio,
        focal_ratio=focal_ratio,
        edge_margin_ratio=edge_margin,
        edge_bias_max=edge_bias_max,
        turn_in_bias=turn_in_bias,
        turn_in_start_z=turn_in_start,
        turn_in_full_z=turn_in_full,
        turn_in_left_extra_z=turn_in_left,
        dash_chain_z=chain_z,
        wide_entry_bias=wide_bias,
        wide_entry_z=wide_z,
        max_err_rate=max_err_rate,
        gap_contrast_ratio=gap_contrast,
        confirm_sweep=confirm_sweep,
    )


def _parse_control(raw: dict[str, Any]) -> ControlConfig:
    sec = _require_section(raw, "control")
    kp = _require_float(sec, "kp", "control")
    ki = _require_float(sec, "ki", "control")
    kd = _require_float(sec, "kd", "control")
    if kp < 0.0 or ki < 0.0 or kd < 0.0:
        raise ValueError("'control' PID gains (kp, ki, kd) must be >= 0")

    integral_limit = _require_float(sec, "integral_limit", "control")
    if integral_limit < 0.0:
        raise ValueError("'control.integral_limit' must be >= 0")

    derivative_alpha = _require_float(sec, "derivative_alpha", "control")
    if not (0.0 < derivative_alpha <= 1.0):
        raise ValueError("'control.derivative_alpha' must be in range (0, 1]")

    dt_min = _require_float(sec, "dt_min_s", "control")
    nominal_dt = _require_float(sec, "nominal_dt_s", "control")
    dt_max = _require_float(sec, "dt_max_s", "control")
    if not (0.0 < dt_min <= nominal_dt <= dt_max):
        raise ValueError("'control' must satisfy 0 < dt_min_s <= nominal_dt_s <= dt_max_s")

    lost_i_decay = _require_float(sec, "lost_integral_decay", "control")
    if not (0.0 <= lost_i_decay <= 1.0):
        raise ValueError("'control.lost_integral_decay' must be in range [0, 1]")

    max_wheel_step = _require_float(sec, "max_wheel_step", "control")
    if not (0.0 < max_wheel_step <= 100.0):
        raise ValueError("'control.max_wheel_step' must be in range (0, 100]")

    min_speed = _require_float(sec, "min_speed", "control")
    max_speed = _require_float(sec, "max_speed", "control")
    lost_speed = _require_float(sec, "lost_lane_speed", "control")
    if not (0.0 <= min_speed <= max_speed <= 100.0):
        raise ValueError("'control' must satisfy 0 <= min_speed <= max_speed <= 100")
    if not (0.0 <= lost_speed <= max_speed):
        raise ValueError("'control' must satisfy 0 <= lost_lane_speed <= max_speed")

    curvature_weight = _require_float(sec, "curvature_speed_weight", "control")
    if curvature_weight < 0.0:
        raise ValueError("'control.curvature_speed_weight' must be >= 0")

    speed_curve_power = _require_float(sec, "speed_curve_power", "control")
    if speed_curve_power <= 0.0:
        raise ValueError("'control.speed_curve_power' must be > 0")

    preview_weight = _optional_float(sec, "preview_speed_weight", "control", 0.5)
    if preview_weight < 0.0:
        raise ValueError("'control.preview_speed_weight' must be >= 0")
    deriv_dt_min = _optional_float(sec, "derivative_dt_min_s", "control", 0.02)
    if deriv_dt_min <= 0.0:
        raise ValueError("'control.derivative_dt_min_s' must be > 0")
    left_gain = _optional_float(sec, "left_steer_gain", "control", 1.0)
    if not (0.5 <= left_gain <= 3.0):
        raise ValueError("'control.left_steer_gain' must be in range [0.5, 3]")
    preview_steer = _optional_float(sec, "preview_steer_gain", "control", 0.0)
    if not (0.0 <= preview_steer <= 100.0):
        raise ValueError("'control.preview_steer_gain' must be in range [0, 100]")
    lane_bias = _optional_float(sec, "lane_bias", "control", 0.0)
    if not (-0.4 <= lane_bias <= 0.4):
        raise ValueError("'control.lane_bias' must be in range [-0.4, 0.4]")
    speed_deadband = _optional_float(sec, "speed_deadband", "control", 0.0)
    if not (0.0 <= speed_deadband < 1.0):
        raise ValueError("'control.speed_deadband' must be in range [0, 1)")
    hold_s = _optional_float(sec, "lost_hold_s", "control", 0.0)
    if not (0.0 <= hold_s <= 1.0):
        raise ValueError("'control.lost_hold_s' must be in range [0, 1]")
    hold_decay = _optional_float(sec, "lost_hold_decay", "control", 1.0)
    if not (0.0 < hold_decay <= 1.0):
        raise ValueError("'control.lost_hold_decay' must be in range (0, 1]")
    hold_speed = _optional_float(sec, "lost_hold_speed", "control", 0.0)
    if not (0.0 <= hold_speed <= 100.0):
        raise ValueError("'control.lost_hold_speed' must be in range [0, 100]")
    hold_min_turn = _optional_float(sec, "lost_hold_min_turn", "control", 40.0)
    if not (0.0 < hold_min_turn <= 100.0):
        raise ValueError("'control.lost_hold_min_turn' must be in range (0, 100]")

    plant: dict[str, float] = {}
    for key, low, high in (
        ("delay_comp", 0.0, 1.5),
        ("coast_hold_turn", 0.0, 50.0),
        ("delay_comp_keep_error", 0.0, 1.0),
        ("plant_delay_s", 0.0, 1.0),
        ("plant_steer_tau_s", 0.0, 1.0),
        ("plant_speed_tau_s", 0.0, 3.0),
        ("plant_speed_mps", 0.0, 3.0),
        ("plant_static_drag_mps", 0.0, 1.0),
        ("plant_steer_drag_mps", 0.0, 1.0),
        ("plant_curvature_left", 0.0, 40.0),
        ("plant_curvature_right", 0.0, 40.0),
        ("turn_throttle_boost", 0.0, 60.0),
        ("sight_turn_speed_mps", 0.0, 3.0),
        ("sight_margin_m", 0.0, 1.0),
        ("sight_camera_height_m", 0.01, 0.5),
        ("speed_lead_s", 0.0, 2.0),
        ("speed_lead_floor", 0.0, 100.0),
        ("long_turn_s", 0.0, 5.0),
        ("long_turn_speed", 0.0, 100.0),
    ):
        value = _optional_float(sec, key, "control", getattr(ControlConfig, key))
        if not (low <= value <= high):
            raise ValueError(f"'control.{key}' must be in range [{low:g}, {high:g}]")
        plant[key] = value
    if plant["delay_comp"] <= 0.0 and max(plant["sight_turn_speed_mps"], plant["speed_lead_s"]) > 0.0:
        raise ValueError("'control.sight_turn_speed_mps' and 'speed_lead_s' need the car model: set delay_comp > 0")

    return ControlConfig(
        kp=kp,
        ki=ki,
        kd=kd,
        integral_limit=integral_limit,
        derivative_alpha=derivative_alpha,
        dt_min_s=dt_min,
        dt_max_s=dt_max,
        nominal_dt_s=nominal_dt,
        lost_integral_decay=lost_i_decay,
        max_wheel_step=max_wheel_step,
        min_speed=min_speed,
        max_speed=max_speed,
        lost_lane_speed=lost_speed,
        curvature_speed_weight=curvature_weight,
        speed_curve_power=speed_curve_power,
        preview_speed_weight=preview_weight,
        derivative_dt_min_s=deriv_dt_min,
        left_steer_gain=left_gain,
        preview_steer_gain=preview_steer,
        lane_bias=lane_bias,
        speed_deadband=speed_deadband,
        lost_hold_s=hold_s,
        lost_hold_decay=hold_decay,
        lost_hold_speed=hold_speed,
        lost_hold_min_turn=hold_min_turn,
        **plant,
    )


def _parse_overlay(raw: dict[str, Any]) -> OverlayConfig:
    sec = _require_section(raw, "overlay")
    color = _require_bgr_tuple(sec, "centerline_color_bgr", "overlay", allow_none=False)
    assert color is not None
    thickness = _require_int(sec, "centerline_thickness", "overlay")
    radius = _require_int(sec, "lookahead_radius", "overlay")
    show_roi = _require_bool(sec, "show_roi_guide", "overlay")
    hud_alpha = _require_float(sec, "hud_alpha", "overlay")
    if thickness < 1:
        raise ValueError("'overlay.centerline_thickness' must be >= 1")
    if radius < 1:
        raise ValueError("'overlay.lookahead_radius' must be >= 1")
    if not (0.0 <= hud_alpha <= 1.0):
        raise ValueError("'overlay.hud_alpha' must be in range [0, 1]")

    border_color = (
        _require_bgr_tuple(sec, "border_color_bgr", "overlay") if "border_color_bgr" in sec else (255, 255, 0)
    )
    assert border_color is not None

    return OverlayConfig(
        centerline_color_bgr=color,
        centerline_thickness=thickness,
        lookahead_radius=radius,
        show_roi_guide=show_roi,
        hud_alpha=hud_alpha,
        border_color_bgr=border_color,
    )


def _parse_recorder(raw: dict[str, Any]) -> RecorderConfig:
    sec = _require_section(raw, "recorder")
    output_dir = _require_non_empty_str(sec, "output_dir", "recorder")
    codec = _require_non_empty_str(sec, "codec", "recorder")
    if len(codec) != 4:
        raise ValueError("'recorder.codec' must be a 4-character FourCC string")
    queue_size = _require_int(sec, "queue_size", "recorder")
    if queue_size < 1:
        raise ValueError("'recorder.queue_size' must be >= 1")
    mode = _require_non_empty_str(sec, "mode", "recorder")
    if mode not in {"offline_lossless", "live_drop_oldest"}:
        raise ValueError("'recorder.mode' must be 'offline_lossless' or 'live_drop_oldest'")

    return RecorderConfig(
        output_dir=output_dir,
        codec=codec,
        queue_size=queue_size,
        mode=mode,
    )


VALID_SIMULATION_DIRECTIONS = frozenset({"cw", "ccw"})


def _parse_simulation(raw: dict[str, Any]) -> SimulationConfig:
    if "simulation" not in raw:
        return SimulationConfig()
    sec = _require_section(raw, "simulation")
    defaults = SimulationConfig()

    def _str(key: str, default: str) -> str:
        return _require_non_empty_str(sec, key, "simulation") if key in sec else default

    def _int(key: str, default: int) -> int:
        return _require_int(sec, key, "simulation") if key in sec else default

    def _float(key: str, default: float) -> float:
        return _require_float(sec, key, "simulation") if key in sec else default

    def _bool(key: str, default: bool) -> bool:
        return _require_bool(sec, key, "simulation") if key in sec else default

    default_track = _str("default_track", defaults.default_track)
    tracks_manifest = _str("tracks_manifest", defaults.tracks_manifest)
    default_direction = _str("default_direction", defaults.default_direction).lower()
    if default_direction not in VALID_SIMULATION_DIRECTIONS:
        raise ValueError("'simulation.default_direction' must be 'cw' or 'ccw'")

    width = _int("width", defaults.width)
    height = _int("height", defaults.height)
    if width < 160:
        raise ValueError("'simulation.width' must be >= 160")
    if height < 90:
        raise ValueError("'simulation.height' must be >= 90")

    fps = _float("fps", defaults.fps)
    if fps <= 0.0:
        raise ValueError("'simulation.fps' must be > 0")

    if "duration_s" in sec:
        duration_s = _require_float(sec, "duration_s", "simulation")
    elif "max_episode_time_s" in sec:
        duration_s = _require_float(sec, "max_episode_time_s", "simulation")
    else:
        duration_s = defaults.duration_s
    if duration_s <= 0.0:
        raise ValueError("'simulation.duration_s' must be > 0")

    target_laps = _int("target_laps", defaults.target_laps)
    if target_laps < 0:
        raise ValueError("'simulation.target_laps' must be >= 0")

    if "stop_on_offtrack" in sec:
        stop_on_offtrack = _require_bool(sec, "stop_on_offtrack", "simulation")
    elif "terminate_on_off_track" in sec:
        stop_on_offtrack = _require_bool(sec, "terminate_on_off_track", "simulation")
    else:
        stop_on_offtrack = defaults.stop_on_offtrack

    camera_height_m = _float("camera_height_m", defaults.camera_height_m)
    if camera_height_m <= 0.0:
        raise ValueError("'simulation.camera_height_m' must be > 0")

    camera_pitch_deg = _float("camera_pitch_deg", defaults.camera_pitch_deg)
    if not (-20.0 <= camera_pitch_deg <= 45.0):
        raise ValueError("'simulation.camera_pitch_deg' must be in range [-20, 45]")

    camera_hfov_deg = _float("camera_hfov_deg", defaults.camera_hfov_deg)
    if not (30.0 <= camera_hfov_deg <= 160.0):
        raise ValueError("'simulation.camera_hfov_deg' must be in range [30, 160]")

    barrel_k1 = _float("barrel_k1", defaults.barrel_k1)
    if not (-0.6 <= barrel_k1 <= 0.6):
        raise ValueError("'simulation.barrel_k1' must be in range [-0.6, 0.6]")

    wheelbase_m = _float("wheelbase_m", defaults.wheelbase_m)
    if wheelbase_m <= 0.0:
        raise ValueError("'simulation.wheelbase_m' must be > 0")

    max_speed_mps = _float("max_speed_mps", defaults.max_speed_mps)
    if max_speed_mps <= 0.0:
        raise ValueError("'simulation.max_speed_mps' must be > 0")

    ref_throttle_byte = _int("ref_throttle_byte", defaults.ref_throttle_byte)
    if not (129 <= ref_throttle_byte <= 255):
        raise ValueError("'simulation.ref_throttle_byte' must be in range 129..255")

    left_max_steer_deg = _float("left_max_steer_deg", defaults.left_max_steer_deg)
    right_max_steer_deg = _float("right_max_steer_deg", defaults.right_max_steer_deg)
    if not (1.0 <= left_max_steer_deg <= 60.0):
        raise ValueError("'simulation.left_max_steer_deg' must be in range [1, 60]")
    if not (1.0 <= right_max_steer_deg <= 60.0):
        raise ValueError("'simulation.right_max_steer_deg' must be in range [1, 60]")

    throttle_response_tau_s = _float("throttle_response_tau_s", defaults.throttle_response_tau_s)
    if throttle_response_tau_s < 0.0:
        raise ValueError("'simulation.throttle_response_tau_s' must be >= 0")

    latency_frames = _int("latency_frames", defaults.latency_frames)
    if latency_frames < 0:
        raise ValueError("'simulation.latency_frames' must be >= 0")

    frame_drop_prob = _float("frame_drop_prob", defaults.frame_drop_prob)
    if not (0.0 <= frame_drop_prob < 0.8):
        raise ValueError("'simulation.frame_drop_prob' must be in range [0.0, 0.8)")

    brightness_jitter = _float("brightness_jitter", defaults.brightness_jitter)
    contrast_jitter = _float("contrast_jitter", defaults.contrast_jitter)
    shadow_strength = _float("shadow_strength", defaults.shadow_strength)
    noise_std = _float("noise_std", defaults.noise_std)
    start_lateral_jitter_m = _float("start_lateral_jitter_m", defaults.start_lateral_jitter_m)
    start_yaw_jitter_deg = _float("start_yaw_jitter_deg", defaults.start_yaw_jitter_deg)
    for key, val in (
        ("brightness_jitter", brightness_jitter),
        ("contrast_jitter", contrast_jitter),
        ("shadow_strength", shadow_strength),
        ("noise_std", noise_std),
        ("start_lateral_jitter_m", start_lateral_jitter_m),
        ("start_yaw_jitter_deg", start_yaw_jitter_deg),
    ):
        if val < 0.0:
            raise ValueError(f"'simulation.{key}' must be >= 0")

    steer_response_tau_s = _float("steer_response_tau_s", defaults.steer_response_tau_s)
    static_drag_mps = _float("static_drag_mps", defaults.static_drag_mps)
    steer_drag_mps = _float("steer_drag_mps", defaults.steer_drag_mps)
    if min(steer_response_tau_s, static_drag_mps, steer_drag_mps) < 0.0:
        raise ValueError("'simulation' steer_response_tau_s, static_drag_mps and steer_drag_mps must be >= 0")
    steer_center_error_pct = _float("steer_center_error_pct", defaults.steer_center_error_pct)
    if not (-25.0 <= steer_center_error_pct <= 25.0):
        raise ValueError("'simulation.steer_center_error_pct' must be in range [-25, 25]")
    camera_forward_m = _float("camera_forward_m", defaults.camera_forward_m)
    if not (-0.2 <= camera_forward_m <= 0.2):
        raise ValueError("'simulation.camera_forward_m' must be in range [-0.2, 0.2]")
    body_width_m = _float("body_width_m", defaults.body_width_m)
    if not (0.0 <= body_width_m <= 0.3):
        raise ValueError("'simulation.body_width_m' must be in range [0, 0.3]")

    reverse_speed_share = _float("reverse_speed_share", defaults.reverse_speed_share)
    if not (0.0 < reverse_speed_share <= 2.0):
        raise ValueError("'simulation.reverse_speed_share' must be in range (0, 2]")
    reverse_brake_tau_s = _float("reverse_brake_tau_s", defaults.reverse_brake_tau_s)
    if not (0.0 <= reverse_brake_tau_s <= 5.0):
        raise ValueError("'simulation.reverse_brake_tau_s' must be in range [0, 5]")

    return SimulationConfig(
        default_track=default_track,
        tracks_manifest=tracks_manifest,
        default_direction=default_direction,
        width=width,
        height=height,
        fps=fps,
        duration_s=duration_s,
        target_laps=target_laps,
        stop_on_offtrack=stop_on_offtrack,
        camera_height_m=camera_height_m,
        camera_pitch_deg=camera_pitch_deg,
        camera_hfov_deg=camera_hfov_deg,
        barrel_k1=barrel_k1,
        wheelbase_m=wheelbase_m,
        max_speed_mps=max_speed_mps,
        ref_throttle_byte=ref_throttle_byte,
        left_max_steer_deg=left_max_steer_deg,
        right_max_steer_deg=right_max_steer_deg,
        throttle_response_tau_s=throttle_response_tau_s,
        latency_frames=latency_frames,
        frame_drop_prob=frame_drop_prob,
        brightness_jitter=brightness_jitter,
        contrast_jitter=contrast_jitter,
        shadow_strength=shadow_strength,
        noise_std=noise_std,
        start_lateral_jitter_m=start_lateral_jitter_m,
        start_yaw_jitter_deg=start_yaw_jitter_deg,
        steer_response_tau_s=steer_response_tau_s,
        static_drag_mps=static_drag_mps,
        steer_drag_mps=steer_drag_mps,
        steer_center_error_pct=steer_center_error_pct,
        camera_forward_m=camera_forward_m,
        body_width_m=body_width_m,
        reverse_speed_share=reverse_speed_share,
        reverse_brake_tau_s=reverse_brake_tau_s,
    )


def _parse_mapping(raw: dict[str, Any]) -> MappingConfig:
    if "mapping" not in raw:
        return MappingConfig()
    sec = _require_section(raw, "mapping")
    values: dict[str, Any] = {
        key: _optional_bool(sec, key, "mapping", getattr(MappingConfig, key))
        for key in ("enabled", "assist", "use_measured_car", "visual_odometry")
    }
    for key, low, high in (
        ("speed_mps", 0.01, 3.0),
        ("wheelbase_m", 0.01, 0.5),
        ("left_max_steer_deg", 1.0, 60.0),
        ("right_max_steer_deg", 1.0, 60.0),
        ("horizon_ratio", 0.0, 0.9),
        ("focal_ratio", 0.0, 2.0),
        ("camera_height_m", 0.0, 0.5),
        ("barrel_k1", -1.0, 1.0),
        ("visual_yaw_scale", 0.5, 2.0),
        ("visual_forward_scale", 0.5, 2.0),
        ("car_width_m", 0.0, 0.3),
        ("safety_margin_m", 0.0, 0.1),
        ("bin_m", 0.005, 0.05),
        ("max_range_m", 0.08, 0.5),
        ("min_lap_m", 0.5, 50.0),
        ("max_throttle", 1.0, 100.0),
        ("max_speed_mps", 0.02, 3.0),
        ("lateral_accel_mps2", 0.01, 10.0),
        ("brake_mps2", 0.01, 10.0),
        ("accel_mps2", 0.01, 10.0),
        ("line_lead_m", 0.0, 1.0),
        ("line_gain", 0.0, 30.0),
        ("brake_lead_m", 0.0, 0.5),
        ("brake_share", 0.0, 1.0),
        ("wheel_authority", 0.0, 100.0),
        ("max_closure_angle_deg", 0.0, 180.0),
        ("max_closure_pos_cm", 0.0, 500.0),
        ("max_closure_scale_error", 0.0, 1.0),
    ):
        value = _optional_float(sec, key, "mapping", getattr(MappingConfig, key))
        if not (low <= value <= high):
            raise ValueError(f"'mapping.{key}' must be in range [{low:g}, {high:g}]")
        values[key] = value
    return MappingConfig(**values)


def _parse_behavior(raw: dict[str, Any]) -> BehaviorConfig:
    if "behavior" not in raw:
        return BehaviorConfig()
    sec = _require_section(raw, "behavior")
    defaults = BehaviorConfig()
    unknown = set(sec) - set(vars(defaults))
    if unknown:
        raise ValueError(f"Unknown keys in 'behavior': {', '.join(sorted(map(str, unknown)))}")
    values: dict[str, Any] = {}
    for key in sec:
        default = getattr(defaults, key)
        if isinstance(default, bool):
            values[key] = _require_bool(sec, key, "behavior")
            continue
        number = _require_int(sec, key, "behavior") if isinstance(default, int) else _require_float(sec, key, "behavior")
        if number < 0 and key != "lane_offset_m":
            raise ValueError(f"'behavior.{key}' must not be negative")
        values[key] = number
    cfg = BehaviorConfig(**values)
    if abs(cfg.lane_offset_m) + 0.5 * cfg.car_width_m > cfg.half_road_m:
        raise ValueError("'behavior.lane_offset_m' puts the car over the border of the road")
    if cfg.camera_height_m <= 0.0 or cfg.crawl_mps <= 0.0:
        raise ValueError("'behavior.camera_height_m' and 'behavior.crawl_mps' must be positive")
    return cfg


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Load and strictly validate AppConfig from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root in '{cfg_path}' must be a YAML mapping")

    throttle = _parse_throttle(raw)
    return AppConfig(
        car=_parse_car(raw),
        protocol=_parse_protocol(raw),
        steering=_parse_steering(raw),
        throttle=throttle,
        safety=_parse_safety(raw),
        battery=_parse_battery(raw),
        smoke_test=_parse_smoke_test(raw),
        video_file=_parse_video_file(raw),
        perception=_parse_perception(raw),
        control=_with_speed_curve(_parse_control(raw), throttle),
        overlay=_parse_overlay(raw),
        recorder=_parse_recorder(raw),
        simulation=_parse_simulation(raw),
        mapping=_parse_mapping(raw),
        behavior=_parse_behavior(raw),
    )
