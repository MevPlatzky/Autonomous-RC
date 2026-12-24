# Phase 0 Research & Technical Decisions: CV Lane Perception, PID Controller, Overlay & Race Recorder

**Feature**: `002-cv-pid-overlay-recorder`  
**Date**: 2026-12-24  
**Spec**: [spec.md](./spec.md)

All technical decisions below are grounded in empirical measurements captured from `reference/videos/` and `reference/images/` (2026-12-24) and verified Phase 1 hardware findings (`1280×720`, `~25.3 FPS`, no horizontal mirroring, bottom 40–45% road area, wide-angle barrel distortion, `0x8A` slow-motion throttle deadzone).

---

## 1. Early Downscaling & Proportional Lower ROI (Native Orientation)

- **Decision**: Preserve native frame orientation (zero horizontal flipping; verified directly on `runs/smoke_test_20261224_172830/sample.mp4` in VLC). Immediately downscale every incoming frame to `working_width = 360` px (configurable within `320–480` px, preserving aspect ratio: `360×202` for 16:9 inputs), then crop the lower road band `[roi_top_ratio = 0.56, roi_bottom_ratio = 0.98]` (~42% of frame height) with an optional trapezoid horizontal mask (`roi_top_width_ratio = 0.85`, `roi_bottom_width_ratio = 1.0`). Retain `(scale_x, scale_y)` to project fitted centerline and lookahead coordinates back onto the original full-resolution frame for sharp overlay drawing.
- **Rationale**: Reduces per-frame pixel count by ~12.6× on `720p` and ~28.4× on `1080p`, keeping CPU perception within ~3–6 ms/frame (`>= 50–100+ FPS` perception headroom, comfortably exceeding the `>= 25 FPS` end-to-end target) while leaving `original.mp4` and `overlay.mp4` at native full resolution. Proportional ratios adapt consistently across `848×478`, `1280×720`, and `1920×1080`.
- **Alternatives considered**:
  - *Full-resolution processing*: Too slow on `1920×1080` Track A videos (`20261108*.mp4`).
  - *Fixed pixel ROI bounds*: Breaks across mixed reference video resolutions and aspect ratios.

---

## 2. Track-Color-Agnostic Segmentation (Local Morphological Contrast + Optional Color Sampling)

- **Decision**: Implement a single unified segmentation stage parameterized solely by named `TrackProfile` entries in `config.yaml`: `dark_mat_white_dash` (Track A), `white_board_black_dash` (Track B), `pink_board_black_dash` (Track C), plus generic `light_on_dark` and `dark_on_light` polarity profiles and a `sample_track_colors()` helper for quick BGR road/marking calibration.
  - Convert the downscaled ROI to grayscale `L` and HSV saturation `S` (plus CIE Lab when `road_color_bgr` is configured).
  - Apply horizontal morphological **Top-Hat** (`cv2.MORPH_TOPHAT`) for `light_on_dark` or **Black-Hat** (`cv2.MORPH_BLACKHAT`) for `dark_on_light` with a horizontal structuring element wider than a dash stroke (e.g., `21×3` px at `360` px working width).
  - Threshold by `contrast_threshold` and optionally gate out high-saturation distractors with `max_marking_saturation` (rejects Track A red/yellow curbs and green grass where empirical ROI median saturation `S_med = 91`, while white dashes have low saturation).
  - When `road_color_bgr` is configured (e.g., Track C pink board, empirically `H_med = 168, S_med = 91, V_med = 201`, or a user-sampled race-day color), intersect the candidate mask with a morphologically closed CIE Lab distance `road_mask` (radius `road_color_tolerance`) to restrict detections strictly to the road interior.
- **Rationale**: Black-Hat responds **only** to thin dark strokes flanked by a lighter surface, automatically suppressing the large dark classroom floor visible outside the `70×100 cm` white and pink poster boards (`4.mp4`–`8.mp4`, `reference/images/1.jpeg`) without hardcoding any color ranges, while remaining robust to uneven indoor lighting and shadows.
- **Alternatives considered**:
  - *Hardcoded HSV/RGB color thresholds*: Violates Constitution Principle II (Track-Color Agnosticism).
  - *Global / Otsu thresholding*: Fails catastrophically on Track B when dark floor outside the poster board occupies a large portion of the lower ROI.

---

## 3. Dashed Centerline Isolation vs. Solid Borders & Checkered Finish Rejection

- **Decision**: Filter candidate markings inside the ROI using four lightweight deterministic steps (`< 1 ms` at `360×85`):
  1. **Checkered-row rejection**: Zero out any ROI row whose marking pixel density exceeds `max_row_fill_ratio` (e.g., `0.35` on Track A) to neutralize the checkered start/finish strip seen in `2026110811270800.mp4`.
  2. **Connected-component shape filter**: Via `cv2.connectedComponentsWithStats`, reject speckles (`area < min_component_area`), oversized blobs (`area > max_component_area` or `bbox_w > max_stroke_width_ratio * roi_w`), and tall continuous solid lane edges (`bbox_h > max_dash_height_ratio * roi_h` when `filter_solid_borders: true` on Tracks B & C).
  3. **Temporal & spatial horizontal gating**: Divide the ROI into `num_scanlines` horizontal bands (default `8`, bottom-to-top) and keep only candidate centroids within `±gating_width_ratio * roi_w` of the previously tracked centerline `x_prev(y)` (widened smoothly when recovering from coasting/initial lock; initialized at `roi_w / 2`).
  4. **Optional dual-border midpoint fallback**: When `use_border_midpoint_fallback: true` (enabled on Tracks B & C for tight corners / wide inter-dash gaps), if no compact dash is found in a scanline band but two solid border lines clearly straddle `x_prev` at a plausible lane width (`[min_lane_width_ratio, max_lane_width_ratio]`), use `(x_left + x_right) / 2` as a secondary anchor.
- **Rationale**: Directly solves the two hardest failure modes found in `reference/videos/`: (a) three parallel black lines visible simultaneously on `70×100 cm` white/pink boards (`4.mp4`–`8.mp4`, `1.jpeg`), and (b) high-contrast checkered bar and colored curbs on `2026110811270800.mp4`.
- **Alternatives considered**:
  - *Probabilistic `HoughLinesP`*: Fragments short hand-drawn dashes and biases strongly toward long continuous solid borders.
  - *Bird's-eye homography warp*: Requires per-track camera calibration and amplifies wide-angle barrel distortion noise near frame borders.

---

## 4. Gap Bridging, Polynomial Fit & Temporal Smoothing (`EMA` + Coasting + Safe Fallback)

- **Decision**: Fit a weighted 1st-degree or 2nd-degree polynomial `x(y)` across matched scanline centroids (`fit_degree = 2`, automatically falling back to linear when `< 4` bands match, with curvature clamped). Evaluate `x(y)` at `lookahead_ratio` inside the ROI to obtain:
  - `lateral_error ∈ [-1.0, +1.0]` (`+` = centerline right of frame center → `wheel > 50`, `-` = left → `wheel < 50`).
  - Normalized `curvature` estimate.
  - `confidence ∈ [0.0, 1.0]` based on fraction of matched scanlines (discounted slightly if relying solely on border midpoint fallback).
  Apply Exponential Moving Average (`ema_alpha`) smoothing to `(lateral_error, curvature, fitted_x_samples)`.
  - When `confidence >= min_confidence`: `status = TRACKING`, `valid = True`, `lost_frames = 0`.
  - When `confidence < min_confidence` and `1 <= lost_frames <= max_coast_frames` (e.g., `6` frames ≈ `0.24 s` at `25 FPS`): `status = COASTING`, `valid = True`, persisting the smoothed centerline with gentle `coast_decay` across inter-dash gaps.
  - When `lost_frames > max_coast_frames`: `status = LOST`, `valid = False`, decaying `lateral_error` smoothly toward `0.0` (`lost_decay`) so steering returns gently to neutral `50.0`.
- **Rationale**: Simple, interpretable, zero covariance-matrix tuning fragility compared to a full Kalman filter, easily bridges multi-frame inter-dash gaps, and degrades cleanly on non-track clips (`sample.mp4`, `20260629103348.mp4`).
- **Alternatives considered**:
  - *Full 2D Kalman filter*: Adds tuning complexity and state fragility for little gain over gated scanlines + EMA + bounded coasting.
  - *Raw per-frame polynomial without persistence*: Flickers and drops out whenever the lookahead row lands inside a dash gap.

---

## 5. Discrete PID Steering with Real `dt` Clamping & Adaptive Cornering Speed

- **Decision**: Compute real elapsed time from `FramePacket.timestamp`: `dt = clamp(timestamp - last_timestamp, dt_min_s, dt_max_s)` (using `nominal_dt_s = 0.04` on the first frame or after `reset()`).
  - Steering (wheel-percent delta around `50.0`):
    - `p_term = kp * e`
    - `integral` accumulated while tracking/coasting and clamped to `[-integral_limit, +integral_limit]`; multiplied by `lost_integral_decay` when `status == LOST` to avoid stale windup.
    - `d_raw = (e - prev_error) / dt`, low-pass filtered via `derivative_alpha` (`d_filtered`).
    - Raw command `50.0 + p_term + i_term + d_term`, optionally slew-limited by `max_wheel_step` per step, then clamped to `[0.0, 100.0]`.
  - Adaptive forward speed (never negative / zero reverse):
    - `turn_factor = min(1.0, max(abs(wheel - 50.0) / 50.0, curvature_speed_weight * abs(curvature)))`
    - `speed = max_speed - (max_speed - min_speed) * (turn_factor ** speed_curve_power)` during `TRACKING`/`COASTING`; `lost_lane_speed` when `status == LOST`.
- **Rationale**: Using true `dt` keeps controller dynamics consistent across `25 FPS` videos, `~25.3 FPS` live RTSP streams, and future simulator step intervals. Clamping `dt` prevents derivative spikes on stream jitter or frame pauses. Exponential speed shaping (`speed_curve_power`) allows aggressive slowdown into tight `70×100 cm` hairpin corners while maintaining pace on straights.
- **Alternatives considered**:
  - *Assumed constant `dt`*: Misbehaves when live RTSP frame pacing varies.
  - *Constant forward speed*: Overshoots narrow `70×100 cm` turns.

---

## 6. Throttle Deadzone (`min_effective_byte`) & Safe Effective Upper Cap

- **Decision**: Replace `throttle.forward_min_offset` / `throttle.forward_max_offset` in `config.yaml`, `ThrottleConfig`, and `UdpCommandClient.map_throttle()` with explicit wire-level bytes:
  - `stop_byte: 128` (`0x80`)
  - `min_effective_byte: 138` (`0x8A`, empirically verified slow-motion threshold from Phase 1 hardware test)
  - `max_effective_byte: 152` (conservative safe upper cap; tunable after physical track trials)
  - Validation enforces `0 <= stop_byte < min_effective_byte <= max_effective_byte <= 255` and checks mirrored inverted values stay in `[0, 255]`.
  - Mapping: `speed == 0.0 -> stop_byte`; for `speed in (0.0, 100.0]`, compute `min_off = min_effective_byte - stop_byte`, `max_off = max_effective_byte - stop_byte`, `offset = min_off + (speed / 100.0) * (max_off - min_off)`, and return `clamp(round(stop_byte + sign * offset), 0, 255)`.
- **Rationale**: Directly reflects the verified `0x8A` hardware deadzone in unmistakable byte units while keeping `invert=True` polarity support and deterministic neutral stopping.
- **Alternatives considered**:
  - *Retaining relative offsets*: Less transparent when cross-checking raw packet logs (`0x80`, `0x8A`).

---

## 7. Dual-Mode Asynchronous `RaceRecorder` (`offline_lossless` vs. `live_drop_oldest`)

- **Decision**: Single background writer `threading.Thread` draining a bounded `queue.Queue` and writing all three artifacts together from the same synchronized tuple `(time, frame_idx, original_image, overlay_image, wheel, speed)`:
  - `original.mp4` via `cv2.VideoWriter(..., mp4v, fps, (w, h))`
  - `overlay.mp4` via `cv2.VideoWriter(..., mp4v, fps, (w, h))`
  - `telemetry.csv` via `csv.writer` with exact header `time,frame,wheel,speed`
  - **`offline_lossless`** (default for `VideoFileBackend` / `scripts/run_video_pipeline.py`): `record()` performs a blocking `queue.put()` when full so **zero frames are dropped**, guaranteeing exact 1:1 frame-count parity across all three files at the original video FPS.
  - **`live_drop_oldest`** (ready for Phase 5 live driving): `record()` uses non-blocking `put_nowait()`; if full, pops the oldest queued tuple and enqueues the new one (incrementing `dropped_frames`), keeping zero latency added to steering while keeping all three recorded artifacts synchronized for every frame saved.
  - `close()` / `__exit__()` enqueues a stop sentinel, joins the writer thread until drained, flushes `telemetry.csv`, and releases both `VideoWriter` handles safely on EOF, `KeyboardInterrupt`, or unhandled exception.
- **Rationale**: Guarantees both mandatory lossless offline synchronization and non-blocking live-race latency discipline inside a single KISS module.
- **Alternatives considered**:
  - *Synchronous disk writes in the control loop*: Violates Constitution Principle III (disk I/O stalls real-time driving).
  - *Separate threads per output file*: Risks frame misalignment between `original.mp4`, `overlay.mp4`, and `telemetry.csv`.

---

## 8. Full-Resolution Overlay Renderer & Still-Image Verification for Track C

- **Decision**: `OverlayRenderer.render()` always clones the original full-resolution BGR image (`image.copy()`) so `original.mp4` stays unmodified and `overlay.mp4` remains razor sharp even though detection ran on a downscaled copy. Draws:
  - Prominent **yellow** (`[0, 255, 255]`) lane centerline polyline scaled back to native frame dimensions.
  - Lookahead target circle, vehicle reference center tick, and horizontal lateral error vector.
  - Subtle ROI boundary guide (toggleable via `overlay.show_roi_guide`).
  - Translucent top HUD banner displaying `Wheel (%)` centered left/right bar, `Speed (%)` progress bar, live `FPS`, active profile name, and tracking badge (`TRACKING` / `COASTING` / `LOST`).
- For Track C (`reference/images/1.jpeg`, overhead still photo with no FPV video yet), `scripts/run_video_pipeline.py` supports `--image PATH --profile pink_board_black_dash` to produce and inspect an annotated overlay PNG directly.
- **Rationale**: Preserves visual clarity for grading deliverables and provides immediate visual proof of Track C color-profile generalization.
- **Alternatives considered**:
  - *Drawing HUD on the downscaled working image*: Produces blurry `360×202` video overlays unsuitable for presentation and debugging.
