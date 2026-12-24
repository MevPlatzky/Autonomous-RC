# Data Model & Configuration Schema: CV Lane Perception, PID Controller, Overlay & Race Recorder

**Feature**: `002-cv-pid-overlay-recorder`  
**Date**: 2026-12-24  
**Spec**: [spec.md](./spec.md)

---

## 1. Perception Domain Entities (`src/autonomous_rc/perception/types.py`)

### `TrackingStatus`
String-backed enum (`class TrackingStatus(str, Enum)`).

| Member | Value | Meaning |
|--------|-------|---------|
| `TRACKING` | `"TRACKING"` | Current frame matched enough scanlines (`confidence >= min_confidence`). |
| `COASTING` | `"COASTING"` | Temporary gap/dropout (`1 <= lost_frames <= max_coast_frames`); holding decayed smoothed estimate. |
| `LOST` | `"LOST"` | Prolonged loss (`lost_frames > max_coast_frames`); decaying safely toward neutral `lateral_error = 0.0`. |

### `LaneEstimate`
Frozen dataclass emitted by `LaneDetector.detect(packet)` for every frame.

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `status` | `TrackingStatus` | `TRACKING`, `COASTING`, or `LOST`. |
| `valid` | `bool` | `True` when `status` is `TRACKING` or `COASTING`, `False` when `LOST`. |
| `lateral_error` | `float` | Normalized offset in `[-1.0, +1.0]` (`+` = centerline right of center → `wheel > 50`, `-` = left → `wheel < 50`). |
| `curvature` | `float` | Normalized signed curvature estimate (finite float). |
| `confidence` | `float` | Raw detection confidence in `[0.0, 1.0]`. |
| `lookahead_point` | `tuple[int, int] \| None` | Full-frame `(x, y)` coordinates of lookahead target (`None` when `LOST`). |
| `centerline_points` | `tuple[tuple[int, int], ...]` | Full-frame `(x, y)` polyline points for overlay drawing (empty when `LOST`). |
| `roi_box` | `tuple[int, int, int, int]` | Full-frame `(x1, y1, x2, y2)` ROI rectangle. |
| `matched_scanlines` | `int` | Count of scanline bands with a valid matched anchor (`>= 0`). |
| `total_scanlines` | `int` | Configured scanline band count (`> 0`). |
| `profile_name` | `str` | Active track profile identifier used for detection. |
| `used_border_fallback` | `bool` | `True` if at least one scanline anchor came from dual-border midpoint fallback. |

### `ColorSample`
Frozen dataclass returned by `sample_track_colors()` for fast Track-Color-Agnostic calibration.

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `road_color_bgr` | `tuple[int, int, int]` | Median BGR color sampled from road patch (`0..255` each). |
| `marking_color_bgr` | `tuple[int, int, int]` | Median BGR color sampled from marking/dash patch (`0..255` each). |
| `suggested_polarity` | `str` | `"light_on_dark"` if marking luminance > road luminance, else `"dark_on_light"`. |

---

## 2. Control Domain Entities (`src/autonomous_rc/control/pid_controller.py`)

### `SteeringControllerState`
Mutable dataclass persisted inside `PidSpeedController` (cleared via `reset()`).

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `prev_error` | `float` | Previous frame `lateral_error` (default `0.0`). |
| `integral` | `float` | Accumulated error integral clamped to `[-integral_limit, +integral_limit]`. |
| `prev_derivative` | `float` | Low-pass filtered derivative state (default `0.0`). |
| `last_timestamp` | `float \| None` | Previous `FramePacket.timestamp` used to compute real `dt`. |
| `last_wheel` | `float` | Previous steering output in `[0.0, 100.0]` (default `50.0`). |

### `ControllerDebug`
Frozen dataclass exposing the most recent PID calculation step for unit tests and diagnostics.

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `dt` | `float` | Clamped elapsed time in seconds (`[dt_min_s, dt_max_s]`). |
| `p_term` | `float` | Proportional steering delta. |
| `i_term` | `float` | Integral steering delta. |
| `d_term` | `float` | Filtered derivative steering delta. |
| `turn_factor` | `float` | Normalized cornering intensity in `[0.0, 1.0]`. |

---

## 3. Recording & Pipeline Entities

### `TelemetryRecord` (`src/autonomous_rc/recording/race_recorder.py`)
Frozen dataclass matching the mandatory `telemetry.csv` row schema exactly.

| Field | Type | CSV Column | Constraints |
|-------|------|------------|-------------|
| `time` | `float` | `time` | Source frame timestamp in seconds (`>= 0.0`, formatted e.g. `:.6f`). |
| `frame` | `int` | `frame` | Sequential 0-based frame index (`>= 0`). |
| `wheel` | `float` | `wheel` | Clamped canonical steering `[0.0, 100.0]`. |
| `speed` | `float` | `speed` | Clamped canonical speed `[0.0, 100.0]`. |

### `RaceRecordingBundle` (`src/autonomous_rc/recording/race_recorder.py`)

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `run_dir` | `Path` | Timestamped directory under `recorder.output_dir`. |
| `original_video_path` | `Path` | `<run_dir>/original.mp4` |
| `overlay_video_path` | `Path` | `<run_dir>/overlay.mp4` |
| `telemetry_csv_path` | `Path` | `<run_dir>/telemetry.csv` |
| `frames_written` | `int` | Total synchronized frames persisted to all 3 artifacts. |
| `dropped_frames` | `int` | Synchronized tuples dropped (`0` guaranteed in `offline_lossless` mode). |
| `fps` | `float` | Video output FPS matching the source video FPS. |

### `StepResult` (`src/autonomous_rc/pipeline.py`)

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `lane` | `LaneEstimate` | Perception result for the current frame. |
| `command` | `ControlCommand` | Clamped canonical steering/speed output. |
| `overlay_image` | `np.ndarray` | Annotated full-resolution BGR copy (input untouched). |
| `processing_ms` | `float` | Per-frame compute duration (perception + PID + overlay) in milliseconds. |

### `PipelineRunSummary` (`src/autonomous_rc/pipeline.py`)

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `source_path` | `str` | Input video path or identifier. |
| `profile_name` | `str` | Track profile active during the run. |
| `total_frames` | `int` | Total frames processed (`>= 0`). |
| `tracked_frames` | `int` | Frames with `status == TRACKING`. |
| `coasting_frames` | `int` | Frames with `status == COASTING`. |
| `lost_frames` | `int` | Frames with `status == LOST`. |
| `detection_rate_pct` | `float` | Percentage of frames with `valid == True` (`TRACKING` or `COASTING`). |
| `avg_fps` | `float` | Effective end-to-end average processing FPS. |
| `avg_latency_ms` | `float` | Mean per-frame processing latency in ms. |
| `max_latency_ms` | `float` | Maximum per-frame processing latency in ms. |
| `wheel_min` / `wheel_max` | `float` | Observed steering bounds in `[0.0, 100.0]`. |
| `speed_min` / `speed_max` | `float` | Observed speed bounds in `[0.0, 100.0]`. |
| `bundle` | `RaceRecordingBundle \| None` | Finalized 3-artifact recording metadata if recording was enabled. |

---

## 4. Updated & Extended `config.yaml` Schema (`src/autonomous_rc/config.py`)

Existing sections (`car`, `protocol`, `steering`, `safety`, `smoke_test`, `video_file`) remain intact. Below are the updated and newly added sections:

```yaml
throttle:
  stop_byte: 128
  min_effective_byte: 138   # 0x8A verified slow-motion deadzone threshold (Phase 1 test)
  max_effective_byte: 152   # Safe bounded upper cap for autonomous driving (tune empirically)
  reverse_test_offset: 10
  invert: false

battery:
  # PROVISIONAL UNMEASURED ESTIMATES for LiPo 3.7V 100mAh — recalibrate after timed discharge
  full_until_minutes: 8.0
  medium_until_minutes: 14.0

perception:
  working_width: 360
  resize_interpolation: "area"
  roi_top_ratio: 0.56
  roi_bottom_ratio: 0.98
  roi_top_width_ratio: 0.85
  roi_bottom_width_ratio: 1.0
  lookahead_ratio: 0.45
  blur_kernel_size: 5
  num_scanlines: 8
  fit_degree: 2
  ema_alpha: 0.40
  min_confidence: 0.25
  max_coast_frames: 6
  coast_decay: 0.92
  lost_decay: 0.80
  gating_width_ratio: 0.22
  max_err_jump: 0.30
  reacquire_confirm_frames: 3
  default_profile: "white_board_black_dash"
  profiles:
    dark_mat_white_dash:
      polarity: "light_on_dark"
      morph_kernel_width: 21
      contrast_threshold: 30
      max_marking_saturation: 85
      min_component_area: 12
      max_component_area: 2500
      max_stroke_width_ratio: 0.16
      max_dash_height_ratio: 0.65
      max_row_fill_ratio: 0.35
      filter_solid_borders: false
      use_border_midpoint_fallback: false
      min_lane_width_ratio: 0.18
      max_lane_width_ratio: 0.85
      road_color_bgr: null
      road_color_tolerance: 45.0

    white_board_black_dash:
      polarity: "dark_on_light"
      morph_kernel_width: 19
      contrast_threshold: 25
      max_marking_saturation: null
      min_component_area: 10
      max_component_area: 1800
      max_stroke_width_ratio: 0.14
      max_dash_height_ratio: 0.48
      max_row_fill_ratio: 0.40
      filter_solid_borders: true
      use_border_midpoint_fallback: true
      min_lane_width_ratio: 0.18
      max_lane_width_ratio: 0.78
      road_color_bgr: null
      road_color_tolerance: 45.0

    pink_board_black_dash:
      polarity: "dark_on_light"
      morph_kernel_width: 19
      contrast_threshold: 23
      max_marking_saturation: null
      min_component_area: 10
      max_component_area: 1800
      max_stroke_width_ratio: 0.14
      max_dash_height_ratio: 0.48
      max_row_fill_ratio: 0.40
      filter_solid_borders: true
      use_border_midpoint_fallback: true
      min_lane_width_ratio: 0.18
      max_lane_width_ratio: 0.78
      road_color_bgr: null
      road_color_tolerance: 55.0

    light_on_dark:
      polarity: "light_on_dark"
      morph_kernel_width: 21
      contrast_threshold: 26
      max_marking_saturation: null
      min_component_area: 12
      max_component_area: 2500
      max_stroke_width_ratio: 0.18
      max_dash_height_ratio: 0.65
      max_row_fill_ratio: 0.40
      filter_solid_borders: false
      use_border_midpoint_fallback: false
      min_lane_width_ratio: 0.18
      max_lane_width_ratio: 0.85
      road_color_bgr: null
      road_color_tolerance: 45.0

    dark_on_light:
      polarity: "dark_on_light"
      morph_kernel_width: 19
      contrast_threshold: 24
      max_marking_saturation: null
      min_component_area: 10
      max_component_area: 2000
      max_stroke_width_ratio: 0.16
      max_dash_height_ratio: 0.50
      max_row_fill_ratio: 0.40
      filter_solid_borders: true
      use_border_midpoint_fallback: true
      min_lane_width_ratio: 0.18
      max_lane_width_ratio: 0.80
      road_color_bgr: null
      road_color_tolerance: 45.0

control:
  kp: 38.0
  ki: 1.5
  kd: 6.0
  integral_limit: 15.0
  derivative_alpha: 0.35
  dt_min_s: 0.005
  dt_max_s: 0.25
  nominal_dt_s: 0.04
  lost_integral_decay: 0.5
  max_wheel_step: 25.0
  min_speed: 25.0
  max_speed: 75.0
  lost_lane_speed: 15.0
  curvature_speed_weight: 0.8
  speed_curve_power: 1.0

overlay:
  centerline_color_bgr: [0, 255, 255]
  centerline_thickness: 4
  lookahead_radius: 7
  show_roi_guide: true
  hud_alpha: 0.55

recorder:
  output_dir: "runs"
  codec: "mp4v"
  queue_size: 120
  mode: "offline_lossless"   # "offline_lossless" | "live_drop_oldest"
```

### Strict Load-Time Validation Rules (`src/autonomous_rc/config.py`)
- `throttle`: `0 <= stop_byte < min_effective_byte <= max_effective_byte <= 255`; inverted counterpart `stop_byte - (max_effective_byte - stop_byte)` and `stop_byte ± reverse_test_offset` remain in `[0, 255]`.
- `perception`: `160 <= working_width <= 640`; `0.0 <= roi_top_ratio < roi_bottom_ratio <= 1.0`; `0.1 <= roi_top_width_ratio <= 1.0`; `0.1 <= roi_bottom_width_ratio <= 1.0`; `0.0 <= lookahead_ratio <= 1.0`; odd `blur_kernel_size >= 1`; `num_scanlines >= 2`; `fit_degree in {1, 2}`; `0.0 < ema_alpha <= 1.0`; `0.0 <= min_confidence <= 1.0`; `max_coast_frames >= 0`; `0.0 < coast_decay <= 1.0`; `0.0 <= lost_decay <= 1.0`; `0.02 < gating_width_ratio <= 1.0`; `default_profile` exists in `profiles`.
- Each `TrackProfileConfig`: `polarity in {"light_on_dark", "dark_on_light"}`; odd `morph_kernel_width >= 3`; `0 <= contrast_threshold <= 255`; `max_marking_saturation` is `None` or in `0..255`; `1 <= min_component_area < max_component_area`; ratios in `(0.0, 1.0]`; `min_lane_width_ratio < max_lane_width_ratio`; `road_color_bgr` is `None` or 3 ints in `0..255`; `road_color_tolerance > 0.0`.
- `control`: `kp >= 0`, `ki >= 0`, `kd >= 0`; `integral_limit >= 0`; `0 < derivative_alpha <= 1`; `0 < dt_min_s <= nominal_dt_s <= dt_max_s`; `0 <= lost_integral_decay <= 1`; `0 < max_wheel_step <= 100`; `0 <= min_speed <= max_speed <= 100`; `0 <= lost_lane_speed <= max_speed`; `curvature_speed_weight >= 0`; `speed_curve_power > 0`.
- `overlay`: `centerline_color_bgr` is 3 ints in `0..255`; `centerline_thickness >= 1`; `lookahead_radius >= 1`; `0.0 <= hud_alpha <= 1.0`.
- `recorder`: non-empty `output_dir`; 4-character `codec`; `queue_size >= 1`; `mode in {"offline_lossless", "live_drop_oldest"}`.

---

## 5. State Machines

### Perception Tracking State (`LaneDetector`)
| Current State | Condition | Next State | Action |
|---------------|-----------|------------|--------|
| Any | `confidence >= min_confidence` | `TRACKING` | Update EMA state, reset `lost_frames = 0`, `valid = True`. |
| `TRACKING` / `COASTING` | `confidence < min_confidence` and `lost_frames < max_coast_frames` | `COASTING` | Increment `lost_frames`, decay smoothed error by `coast_decay`, retain centerline, `valid = True`. |
| `COASTING` / `LOST` | `confidence < min_confidence` and `lost_frames >= max_coast_frames` | `LOST` | Decay error by `lost_decay` toward `0.0`, clear centerline/lookahead points, `valid = False`. |

### Recorder Lifecycle (`RaceRecorder`)
| State | Trigger | Next State | Behavior |
|-------|---------|------------|----------|
| `IDLE` | `start()` / `__enter__()` | `RECORDING` | Create timestamped `run_dir`, open `original.mp4`, `overlay.mp4`, `telemetry.csv` (write header), start writer thread. |
| `RECORDING` | `record(packet, overlay, cmd)` | `RECORDING` | Enqueue synchronized tuple (blocking in `offline_lossless`, drop-oldest in `live_drop_oldest`). |
| `RECORDING` | `close()` / `__exit__()` | `DRAINING` | Push stop sentinel, join writer thread until queue drains completely. |
| `DRAINING` | Writer thread finished | `CLOSED` | Flush/close CSV, release both video writers, return `RaceRecordingBundle`. |
