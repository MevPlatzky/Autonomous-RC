# Phase 2 Interface Contracts: Perception, Control, Overlay, Recorder & CLI

**Feature**: `002-cv-pid-overlay-recorder`  
**Date**: 2026-12-24  
**Spec**: [spec.md](../spec.md) | **Data Model**: [data-model.md](../data-model.md)

---

## 1. `LaneDetector` (`src/autonomous_rc/perception/lane_detector.py`)

```python
class LaneDetector:
    def __init__(
        self,
        perception_cfg: PerceptionConfig,
        profile_name: str | None = None,
    ) -> None: ...

    @property
    def profile_name(self) -> str: ...

    def set_profile(self, profile_name: str) -> None: ...
    def set_custom_profile(self, profile: TrackProfileConfig, name: str = "custom") -> None: ...
    def detect(self, packet: FramePacket) -> LaneEstimate: ...
    def reset(self) -> None: ...
```

### Invariants
- Never mutates `packet.image` and never flips frames horizontally (`flip_horizontal` is not supported).
- Always downscales to `perception_cfg.working_width` (preserving aspect ratio) before ROI cropping and segmentation.
- Returns full-resolution coordinates for `lookahead_point`, `centerline_points`, and `roi_box`.
- `lateral_error` is finite and bounded in `[-1.0, +1.0]` (`+` = centerline right of center).
- Raises `KeyError` / `ValueError` if `profile_name` is unknown.

### Color-Sampling Calibration Helpers (same module)
```python
def sample_track_colors(
    image: np.ndarray,
    road_patch: tuple[int, int, int, int],     # (x, y, w, h)
    marking_patch: tuple[int, int, int, int],  # (x, y, w, h)
) -> ColorSample: ...

def profile_from_color_sample(
    sample: ColorSample,
    base_profile: TrackProfileConfig,
    road_color_tolerance: float = 55.0,
) -> TrackProfileConfig: ...
```

---

## 2. `PidSpeedController` (`src/autonomous_rc/control/pid_controller.py`)

```python
class PidSpeedController:
    def __init__(self, control_cfg: ControlConfig) -> None: ...

    @property
    def last_debug(self) -> ControllerDebug | None: ...

    def compute(self, lane: LaneEstimate, timestamp: float) -> ControlCommand: ...
    def reset(self) -> None: ...
```

### Invariants
- Output `ControlCommand` is always finite and clamped to `wheel ∈ [0.0, 100.0]`, `speed ∈ [0.0, 100.0]` (never negative / zero reverse).
- Positive `lane.lateral_error` produces `wheel > 50.0` (steer right); negative produces `wheel < 50.0` (steer left).
- `dt` is derived from `timestamp - last_timestamp`, clamped to `[dt_min_s, dt_max_s]` (uses `nominal_dt_s` on first call / after `reset()`).
- Integral accumulator is strictly clamped to `[-integral_limit, +integral_limit]` and decayed by `lost_integral_decay` when `lane.status == TrackingStatus.LOST`.
- When `lane.status == TrackingStatus.LOST`, `speed` equals `control_cfg.lost_lane_speed`.

---

## 3. `OverlayRenderer` (`src/autonomous_rc/perception/overlay.py`)

```python
class OverlayRenderer:
    def __init__(self, overlay_cfg: OverlayConfig) -> None: ...

    def render(
        self,
        image: np.ndarray,
        lane: LaneEstimate,
        command: ControlCommand,
        fps: float,
        profile_name: str,
    ) -> np.ndarray: ...
```

### Invariants
- Returns a **new** full-resolution BGR image; input `image` is NEVER mutated.
- When `lane.valid` is `True`, draws the centerline prominently in `overlay_cfg.centerline_color_bgr` (default yellow `[0, 255, 255]`), lookahead circle, vehicle center tick, and lateral error line.
- Always renders top HUD readouts: `Wheel %` (left/right centered bar), `Speed %` (progress bar), `FPS`, active `profile_name`, and tracking status badge (`TRACKING` / `COASTING` / `LOST`).

---

## 4. `RaceRecorder` (`src/autonomous_rc/recording/race_recorder.py`)

```python
class RaceRecorder:
    def __init__(
        self,
        recorder_cfg: RecorderConfig,
        width: int,
        height: int,
        fps: float,
        run_name: str | None = None,
    ) -> None: ...

    def start(self) -> Path: ...
    def record(
        self,
        packet: FramePacket,
        overlay_image: np.ndarray,
        command: ControlCommand,
    ) -> bool: ...
    def close(self) -> RaceRecordingBundle: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, exc_type, exc_val, exc_tb) -> None: ...
```

### Artifact Guarantees
- Creates timestamped directory `<output_dir>/<run_name>_<YYYYMMDD_HHMMSS>` (disambiguated if already exists).
- Always produces exactly three synchronized files at native `(width, height)` and `fps`:
  1. `original.mp4` — unmodified `packet.image`.
  2. `overlay.mp4` — annotated `overlay_image`.
  3. `telemetry.csv` — exact header `time,frame,wheel,speed`, one row per persisted frame.
- `offline_lossless` mode: `record()` blocks only when the bounded queue is full and **never drops frames** (`dropped_frames == 0`, 1:1 count parity across all 3 artifacts).
- `live_drop_oldest` mode: `record()` is strictly non-blocking; when full, drops the oldest queued tuple and increments `dropped_frames`, keeping remaining persisted frames 1:1 synchronized across all 3 artifacts.
- `close()` is idempotent and safely drains queued items, flushes CSV, and releases both video writers even on exceptions or `KeyboardInterrupt`.

---

## 5. `AutonomousPipeline` (`src/autonomous_rc/pipeline.py`)

```python
class AutonomousPipeline:
    def __init__(
        self,
        detector: LaneDetector,
        controller: PidSpeedController,
        renderer: OverlayRenderer,
    ) -> None: ...

    def step(self, packet: FramePacket, fps: float = 0.0) -> StepResult: ...

    def run(
        self,
        backend: CarBackend,
        recorder: RaceRecorder | None = None,
        on_step: Callable[[FramePacket, StepResult], bool] | None = None,
    ) -> PipelineRunSummary: ...
```

### Invariants
- Strictly backend-agnostic: interacts only through `CarBackend` (`read_frame`, `get_metadata`, `send_command`, `emergency_stop`).
- On `run()` completion (or exception / early stop from `on_step`), calls `backend.emergency_stop()` and finalizes `recorder` cleanly if provided.
- Never mutates `packet.image` before forwarding it to `recorder.record()`.

---

## 6. Updated Throttle Mapping (`src/autonomous_rc/hardware/protocol.py`)

```python
def map_throttle(self, speed: float) -> int:
    """Map canonical speed [0.0, 100.0] using stop_byte, min_effective_byte, and max_effective_byte."""
```

- `speed <= 0.0` (after clamping to `[0.0, 100.0]`) → returns `throttle.stop_byte` (`128`).
- `speed in (0.0, 100.0]`:
  - `min_off = min_effective_byte - stop_byte`
  - `max_off = max_effective_byte - stop_byte`
  - `offset = min_off + (clamped / 100.0) * (max_off - min_off)`
  - returns `_clamp_int(round(stop_byte + sign * offset), 0, 255)` where `sign = -1 if invert else 1`.
- Monotonic across `(0.0, 100.0]` within `[min_effective_byte, max_effective_byte]` when `invert=False` (and mirrored symmetrically below `stop_byte` when `invert=True`).

---

## 7. CLI Contract (`scripts/run_video_pipeline.py`)

| Argument | Description |
|----------|-------------|
| `--video PATH` | Process a single `.mp4` video via `VideoFileBackend`. |
| `--dir PATH` | Batch-process all `.mp4` files inside directory (non-recursive). |
| `--image PATH` | Run `LaneDetector` + `PidSpeedController` + `OverlayRenderer` on a still image (e.g., `reference/images/1.jpeg`) and save `<run_dir>/overlay.png`. |
| `--profile NAME` | Select a track profile from `config.yaml` (defaults to `perception.default_profile`). |
| `--config PATH` | Path to YAML configuration (default `config.yaml`). |
| `--output-dir PATH` | Override `recorder.output_dir` (default from config). |
| `--mode offline_lossless\|live_drop_oldest` | Override `recorder.mode`. |
| `--show` | Display live OpenCV preview window (`q` or `ESC` stops cleanly). |
| `--no-record` | Run perception/control/summary without writing `runs/` artifacts. |
| `--list-profiles` | Print configured track profile names and exit `0`. |

- Exit codes: `0` on success; `1` on missing file, unknown profile, or invalid arguments.
- Stdout prints a concise per-file summary: video name, active profile, frames processed, `TRACKING`/`COASTING`/`LOST` counts, detection rate `%`, average processing `FPS`, avg/max latency `ms`, `wheel` range, `speed` range, and finalized output folder path (with frame/row parity check).
