# Feature Specification: CV Lane Perception, PID Controller, Overlay & Race Recorder

**Feature Branch**: `[002-cv-pid-overlay-recorder]`

**Created**: 2026-12-24

**Status**: Implemented. This is the original plan; the current requirements are in [docs/SRS.md](../../docs/SRS.md).

**Input**: User description: "Phase 2 (CV Lane Perception, PID Controller, Overlay & Race Recorder): Incorporate verified Phase 1 constraints (no horizontal mirroring, 70x100 cm tight tracks plus larger mat track, 1280x720 ~25.3 FPS camera with bottom 40-45% road and wide-angle barrel distortion, throttle deadzone min_effective_byte and safe effective upper cap in config.yaml, provisional unmeasured 100mAh battery estimates) and build real-time track-color-agnostic dashed centerline perception (>= 25 FPS on CPU, early downscaling to 320-480 px width, lower 40-45% ROI, gap bridging and temporal smoothing), closed-loop PID steering (wheel 0-100 where 50=straight) with adaptive cornering speed (no reverse), real-time visual overlay (yellow centerline, lookahead point, wheel/speed gauges, FPS), non-blocking asynchronous RaceRecorder saving synchronized original.mp4, overlay.mp4, and telemetry.csv (time,frame,wheel,speed), and scripts/run_video_pipeline.py running via VideoFileBackend on reference videos and sample.mp4."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Real-Time Track-Color-Agnostic Dashed Centerline Perception (Priority: P1)

An operator or evaluator feeds forward-facing camera frames from any supported backend (recorded video, simulator, or future live vehicle) into the perception module. The system preserves the native camera orientation (no horizontal flipping), shrinks each frame early to a reduced working width (320–480 px), focuses on the lower 40–45% road region ahead, detects the dashed lane centerline using a configurable track contrast or color profile from `config.yaml` (without hardcoded colors), bridges blank gaps between dashes, smooths detections over time, and reports lateral offset, upcoming curvature/heading, lookahead target point, and tracking confidence at real-time speed.

**Why this priority**: Accurate, color-agnostic, continuous lane tracking at >= 25 FPS is the core foundation for autonomous steering across both tight 70×100 cm classroom tracks and larger printed race mats.

**Independent Test**: Can be fully tested by feeding frames from each reference track style (large dark mat with white dashes, small 70×100 cm white poster board with black dashes, and pink poster board with black dashes) with only the active track profile changed in `config.yaml`, verifying continuous centerline tracking, gap bridging, and real-time throughput.

**Acceptance Scenarios**:

1. **Given** an FPV recording from the large dark race mat with white dashed centerline (`20261108*.mp4`), **When** perception runs with the matching bright-on-dark track profile, **Then** it isolates the white dashed centerline inside the lower road region while ignoring colorful curbs, green borders, checkered finish markings, and background room clutter.
2. **Given** an FPV recording from a tight 70×100 cm white poster board track with solid black borders and a hand-drawn dashed black centerline (`4.mp4`–`8.mp4`), **When** perception runs with the matching dark-on-light track profile, **Then** it tracks the dashed centerline without locking onto solid outer lane edges or darker floor areas appearing beyond the board edge during sharp turns.
3. **Given** a track using a different high-contrast color pair (such as the 70×100 cm pink poster board with black markings in `reference/images/1.jpeg` or an unseen race-day layout), **When** the operator selects or adjusts the track contrast/color profile in `config.yaml`, **Then** perception detects the lane centerline without any code changes.
4. **Given** the vehicle crosses a blank gap between consecutive centerline dashes, **When** consecutive frames are evaluated, **Then** the estimated centerline remains smooth and continuous with no sudden disappearance or erratic horizontal jump.

---

### User Story 2 - Closed-Loop PID Steering, Adaptive Cornering Speed & Throttle Deadzone Calibration (Priority: P1)

Given each frame's lane estimate, the controller computes a canonical `ControlCommand(wheel, speed)` where `wheel` spans `[0.0, 100.0]` (`50.0` = straight, `< 50.0` = left, `> 50.0` = right) and `speed` spans `[0.0, 100.0]` (forward or stop only, never reverse). A discrete PID steering loop corrects lateral error with bounded anti-windup, while adaptive speed scheduling slows the vehicle noticeably through tight 70×100 cm corners. Separately, central configuration supports throttle deadzone calibration (`min_effective_byte`) and a safe effective upper cap so physical motor commands remain smooth and responsive.

**Why this priority**: Stable steering polarity, smooth cornering slowdown, and realistic throttle deadzone handling directly determine whether the car stays inside narrow 70×100 cm lanes without stalling or overshooting.

**Independent Test**: Can be fully tested offline with synthetic lateral-error sequences, sharp-turn profiles, lost-lane transitions, and throttle-mapping checks verifying proportional/integral/derivative behavior, anti-windup bounds, cornering slowdown, and exact deadzone mapping endpoints.

**Acceptance Scenarios**:

1. **Given** a detected centerline offset to the right (or left) of the vehicle reference center, **When** the controller computes the steering command, **Then** `wheel` moves proportionally above `50.0` (or below `50.0`), stays bounded within `[0.0, 100.0]`, and prevents unbounded integral buildup during sustained error.
2. **Given** the estimated steering deflection (`|wheel - 50.0|`) or upcoming road curvature rises as the car enters a tight turn, **When** adaptive speed scheduling runs, **Then** `speed` decreases smoothly below straightaway cruising speed toward a configured safe cornering minimum and never goes below `0.0`.
3. **Given** `min_effective_byte` and a safe effective upper throttle limit are configured in `config.yaml`, **When** `speed = 0.0` is mapped, **Then** the hardware command equals the neutral stop value (`stop_byte`); **When** non-zero speeds in `(0.0, 100.0]` are mapped, **Then** outputs rise smoothly from `min_effective_byte` up to the configured safe effective upper cap (overcoming the very slow response observed at byte `0x8A`).

---

### User Story 3 - Real-Time Visual Telemetry Overlay Rendering (Priority: P1)

An operator inspecting live or recorded autonomous runs sees a clean visual overlay drawn on a copy of each full-resolution frame: the detected lane centerline rendered prominently in **yellow**, the lookahead target point, the vehicle reference center with lateral error indicator, readable gauges for `Wheel (%)` (with left/right deflection bar) and `Speed (%)`, live processing `FPS`, and a tracking status/confidence indicator — while the original unmodified frame stays completely intact.

**Why this priority**: Visual observability is essential for diagnosing centerline misdetections, steering oscillations, gap-bridging quality, and cornering slowdown before running on the physical track or building the simulator.

**Independent Test**: Can be fully tested by rendering sample tracked frames and non-track frames, confirming yellow centerline visibility, readable HUD gauges, tracking-loss indicator behavior, and byte-for-byte preservation of the raw input frame.

**Acceptance Scenarios**:

1. **Given** a frame where the lane centerline is actively tracked, **When** the overlay renderer produces the annotated frame, **Then** the output displays a prominent yellow centerline, lookahead target point, vehicle reference center and lateral error vector, `Wheel (%)` left/right gauge, `Speed (%)` gauge, live `FPS`, and tracking confidence.
2. **Given** a frame where no lane is detected (such as `runs/smoke_test_20261224_172830/sample.mp4`), **When** the overlay renderer runs, **Then** it renders a clear low-confidence/lost-lane indicator alongside the HUD gauges and `FPS` without crashing or altering the raw frame.
3. **Given** an input raw frame passed to both the overlay renderer and recording storage, **When** rendering finishes, **Then** the original raw frame buffer remains completely unmodified for `original.mp4`.

---

### User Story 4 - Asynchronous Non-Blocking Three-Artifact Race Recorder (Priority: P1)

During any recorded run, `RaceRecorder` automatically creates a timestamped run directory and persists three synchronized artifacts at the source video's original frame rate and resolution: `original.mp4` (raw unmodified footage), `overlay.mp4` (annotated footage), and `telemetry.csv` (exact header `time,frame,wheel,speed`, one row per frame). All disk writing and video encoding occur asynchronously in the background so recording never stalls the perception and control loop.

**Why this priority**: Synchronized raw video, overlay video, and frame-accurate CSV logs are mandatory course deliverables and must not degrade real-time driving latency.

**Independent Test**: Can be fully tested by recording a multi-frame sequence (including an intentional early stop or error scenario) and validating that the output folder contains playable `original.mp4`, playable `overlay.mp4`, exact CSV schema `time,frame,wheel,speed`, identical frame/row counts, and clean finalization.

**Acceptance Scenarios**:

1. **Given** a completed offline recording run of `N` frames, **When** `RaceRecorder` finalizes the run folder, **Then** `original.mp4` contains `N` raw frames, `overlay.mp4` contains `N` annotated frames at the original frame rate and resolution, and `telemetry.csv` contains exact header `time,frame,wheel,speed` followed by `N` sequential rows (`0` to `N-1`) with bounded `wheel` and `speed` values.
2. **Given** frames are submitted continuously from the driving loop, **When** storage latency fluctuates briefly, **Then** frame submission returns without waiting for video encoding or file flushing to complete.
3. **Given** a run terminates early due to operator interruption or an unexpected error, **When** cleanup executes, **Then** `RaceRecorder` drains queued items cleanly and finalizes both videos and `telemetry.csv` so no artifact is corrupted or truncated mid-row.

---

### User Story 5 - Offline Batch & Single-Video Pipeline Runner (`scripts/run_video_pipeline.py`) (Priority: P2)

An operator runs `scripts/run_video_pipeline.py` to execute the exact backend-agnostic perception, PID control, overlay, and `RaceRecorder` loop through `VideoFileBackend` on a single video or an entire folder of reference recordings (such as `reference/videos/` and `runs/smoke_test_20261224_172830/sample.mp4`). The operator can choose a track profile from `config.yaml`, run headless or with an optional preview window, and review a concise summary report for each processed clip.

**Why this priority**: One-command reproducible evaluation across all real FPV recordings validates multi-track generalization, throughput, and mandatory output artifacts before Phase 3 simulator work begins.

**Independent Test**: Can be fully tested by invoking the runner on individual dark-mat and white-board clips, on `sample.mp4`, and in batch mode over `reference/videos/`, verifying profile switching via command-line option, zero crashes, valid 3-artifact folders, and accurate summary statistics.

**Acceptance Scenarios**:

1. **Given** a user specifies a single reference video and a named track profile from `config.yaml`, **When** `scripts/run_video_pipeline.py` completes, **Then** it generates a timestamped 3-artifact run folder and prints a summary reporting source name, frames processed, sustained processing FPS, average/max per-frame latency, lane detection rate, steering/speed ranges, and output path.
2. **Given** a user runs the tool in batch mode over `reference/videos/` (and optionally `runs/smoke_test_20261224_172830/sample.mp4`), **When** processing completes, **Then** every selected video produces its own synchronized 3-artifact bundle without manual edits to source code.
3. **Given** headless mode is selected, **When** the runner executes, **Then** no desktop window is opened and all videos process smoothly to completion.

---

### Edge Cases

- **Blank gaps between centerline dashes**: No dash pixels appear on the exact lookahead row for one or more consecutive frames; perception bridges the gap smoothly via spatial fitting and temporal persistence.
- **Tight 70×100 cm corners and poster-board edges**: Sharp bends expose solid black outer lane boundaries, adjacent lane segments, or darker room flooring outside the white/pink poster board inside the lower 40–45% ROI; perception rejects large off-track blocks and avoids snapping erratically from centerline to outer border.
- **Visual distractors on the large dark mat**: Red/yellow curbs, green grass borders, subtle mat ripples, and the checkered start/finish line (`2026110811270800.mp4`) appear inside the ROI without derailing centerline tracking.
- **Wide-angle barrel distortion**: Straight markings bow slightly near the left and right edges of the frame; steering remains smooth and centered without false curvature spikes.
- **Indoor glare, shadows, and exposure shifts**: Specular reflections on smooth poster boards, printed mats, or classroom floors must not cause persistent false positives or flickering track lock.
- **Prolonged loss of lane visibility or non-track videos**: Clips without a lane (`runs/smoke_test_20261224_172830/sample.mp4`, `reference/my-car-control/video/20260629103348.mp4`) or non-FPV views (`TPP_view.mp4`, `demo1.mp4`, `demo2.mp4`) must degrade gracefully (decayed steering returning toward neutral `wheel = 50.0`, safe reduced speed, zero `NaN`/`inf` outputs, zero integral windup, synchronized recording).
- **Mixed input resolutions and aspect ratios**: Reference clips span `848×478`, `1280×720`, and `1920×1080` (plus vertical `576×1024`); proportional downscaling and ROI cropping adapt cleanly to all sizes while preserving original resolution in `original.mp4` and `overlay.mp4`.
- **Unflipped camera orientation**: Direct verification confirmed zero horizontal mirroring; lateral error sign convention (`centerline right of center -> wheel > 50`, `centerline left of center -> wheel < 50`) maps directly to physical steering.
- **Slow disk or bursty encoding load**: Asynchronous background recording absorbs transient encoding spikes without stalling live frame processing; during offline video runs, finalization waits for all queued frames so output artifacts stay 1:1 synchronized.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Native Orientation — No Horizontal Flipping)**: Pipeline MUST process incoming frames in their native orientation with zero horizontal mirroring (verified directly on `runs/smoke_test_20261224_172830/sample.mp4`).
- **FR-002 (Early Downscaling & Proportional Lower ROI)**: Perception MUST immediately downscale incoming frames to a configurable reduced working width (default within 320–480 px, preserving aspect ratio) and extract a configurable lower road ROI aligned to approximately the bottom 40–45% of the frame before lane segmentation.
- **FR-003 (Track-Color-Agnostic Segmentation)**: Perception MUST adapt to any high-contrast road/marking color combination — explicitly covering black road with white dashes, white poster board with black dashes, and pink poster board with black dashes — via configurable contrast polarity modes (`light_on_dark`, `dark_on_light`, or color-sampled/auto-contrast profiles) stored exclusively in `config.yaml`, with zero hardcoded road or marking colors in source code.
- **FR-004 (Dashed Centerline Isolation & Distractor Rejection)**: Perception MUST isolate the target dashed lane centerline while rejecting large off-track regions (such as dark classroom floor beyond 70×100 cm poster boards), solid outer lane borders when distinguishable from the dashed centerline, checkered start/finish clutter, trackside curbs, and specular glare.
- **FR-005 (Gap Bridging & Temporal Smoothing)**: Perception MUST bridge inter-dash gaps using spatial fitting across multiple lookahead rows combined with temporal smoothing/state persistence, producing a continuous lane estimate containing centerline points, lookahead target point, normalized lateral error, heading/curvature estimate, and a confidence/valid-tracking flag.
- **FR-006 (Graceful Tracking-Loss Fallback)**: When lane markings are absent or tracking confidence falls below the configured threshold, the system MUST transition smoothly (holding decayed steering briefly or returning safely toward neutral `wheel = 50.0` at a reduced safe speed) without abrupt steering jumps, integral windup, or crashes.
- **FR-007 (Discrete PID Steering Controller)**: Controller MUST compute canonical `wheel` in `[0.0, 100.0]` (`50.0` = straight, `< 50.0` = left, `> 50.0` = right) from lateral error using discrete PID control (`Kp`, `Ki`, `Kd`) with anti-windup clamping, derivative smoothing/limiting, bounded frame-interval (`dt`) clamping, and output saturation.
- **FR-008 (Adaptive Cornering Speed Scheduling)**: Controller MUST compute canonical `speed` in `[0.0, 100.0]` (forward or stop only; never reverse) by reducing speed smoothly as steering deflection (`|wheel - 50.0|`) or curvature estimate rises, supporting pronounced slowdown for sharp turns on tight 70×100 cm tracks while remaining above a configured minimum cruising speed during active tracking.
- **FR-009 (Throttle Deadzone & Safe Effective Speed Cap)**: Configuration and hardware throttle mapping MUST support a configurable deadzone floor (`min_effective_byte`) and a bounded safe effective upper throttle limit in `config.yaml` such that `speed = 0.0` always maps strictly to `stop_byte` (`128`), and non-zero normalized `speed` in `(0.0, 100.0]` maps smoothly from `min_effective_byte` up to the configured safe effective upper cap (addressing the very slow motion observed at `0x8A`).
- **FR-010 (Provisional Battery Thresholds)**: Configuration and documentation MUST retain the `3.7V 100mAh` LiPo runtime battery thresholds explicitly marked as provisional unmeasured estimates until empirically timed on hardware.
- **FR-011 (Single-Source Validated Configuration)**: Every tunable parameter — downscale width, ROI boundaries, lookahead position, track contrast/color profiles, smoothing weights, tracking-loss fallback, PID gains and limits, adaptive speed bounds, overlay appearance, recorder options, and throttle deadzone/cap — MUST reside exclusively in `config.yaml` with strict load-time validation and zero undocumented magic numbers in code.
- **FR-012 (Real-Time Visual Overlay)**: Overlay renderer MUST draw onto a non-destructive copy of each full-resolution frame: the detected lane centerline prominently in **yellow**, the lookahead target point, vehicle reference center and lateral error vector, `Wheel (%)` gauge with visual left/right bar, `Speed (%)` gauge, live processing `FPS`, and tracking status/confidence indicator.
- **FR-013 (Asynchronous Non-Blocking Race Recorder)**: `RaceRecorder` MUST offload video encoding and CSV persistence off the perception/control path into background processing so disk I/O never blocks real-time steering or frame consumption.
- **FR-014 (Mandatory Three-Artifact Synchronized Bundle)**: For every recorded run, `RaceRecorder` MUST create a timestamped run directory containing all three synchronized artifacts matching the source video's original frame rate and resolution:
  1. `original.mp4` — raw unmodified FPV footage.
  2. `overlay.mp4` — annotated video with yellow centerline and HUD gauges.
  3. `telemetry.csv` — exact columns `time,frame,wheel,speed` with exactly one row per frame (`frame` 0-based sequential, `time` in seconds, `wheel` and `speed` clamped to `[0.0, 100.0]`).
- **FR-015 (Safe Recorder Finalization)**: `RaceRecorder` MUST flush queued frames/rows and finalize all output files cleanly upon normal end-of-stream, early stop, operator interrupt, or unhandled exception so no output video is corrupted or missing trailing telemetry.
- **FR-016 (Offline Video Pipeline CLI)**: `scripts/run_video_pipeline.py` MUST execute the unified, backend-agnostic perception + control + overlay + `RaceRecorder` pipeline through `VideoFileBackend` on any single `.mp4` clip or batch directory (covering `reference/videos/` and `runs/smoke_test_20261224_172830/sample.mp4`), support selecting track profiles from `config.yaml` without code edits, offer headless and optional live preview modes, and print a quantitative summary report per processed video.
- **FR-017 (Strict Phase 2 Scope Exclusions)**: Phase 2 MUST exclude Reinforcement Learning, the FPV Simulator (Phase 3), automated parameter optimization/tuning (Phase 4), live autonomous physical-car racing and the smartphone operator web application (Phase 5), cybersecurity/encryption/auth, and final-project extensions (object detection, optical flow speed estimation, SLAM, multi-car overtaking).

### Key Entities

- **TrackProfile**: Named contrast/polarity or color-sampling configuration in `config.yaml` enabling Track-Color-Agnostic segmentation across arbitrary road/marking pairs without code edits.
- **LaneEstimate**: Structured perception output for a single frame containing fitted centerline points, lookahead target point, normalized lateral error, heading/curvature estimate, and confidence/valid-tracking flag.
- **SteeringControllerState**: Persistent closed-loop controller state (previous error, clamped integral accumulator, smoothed derivative, last timestamp) supporting clean reset between runs.
- **TelemetryRecord**: Frame-aligned telemetry entry (`time`, `frame`, `wheel`, `speed`) written to `telemetry.csv`.
- **RaceRecordingBundle**: Timestamped output directory containing synchronized `original.mp4`, `overlay.mp4`, and `telemetry.csv`.
- **PipelineRunSummary**: Post-run metrics summary reporting source path, total frames, effective processing FPS, average/max per-frame latency, lane detection rate, steering/speed ranges, and output bundle path.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001 (Real-Time Throughput)**: End-to-end perception, PID control, overlay rendering, and asynchronous recording sustain **>= 25 FPS** average processing throughput on CPU across `848×478`, `1280×720`, and `1920×1080` reference FPV videos.
- **SC-002 (Multi-Track Generalization)**: Running the identical pipeline code (switching only the track profile in `config.yaml` or via CLI option) produces stable yellow centerline tracking across **100%** of the real FPV track videos in `reference/videos/` (all 3 large dark-mat clips `20261108*.mp4` and all 5 tight 70×100 cm white-board clips `4.mp4`–`8.mp4`), plus representative pink 70×100 cm track frames derived from `reference/images/1.jpeg`.
- **SC-003 (Dashed-Line Continuity & Steering Polarity)**: Across all FPV track clips, detected centerlines bridge inter-dash gaps smoothly without erratic full-lock oscillation on straightaways, and steering polarity matches real-world direction consistently (left offset -> `wheel < 50`, right offset -> `wheel > 50`).
- **SC-004 (Cornering Speed Reduction)**: During sharp turns (high `|wheel - 50|` or curvature), commanded `speed` drops measurably below straightaway cruising speed and stays strictly within `[0.0, 100.0]` (zero reverse commands).
- **SC-005 (Mandatory Three-Artifact Synchronization)**: In **100%** of completed offline runs, the generated timestamped directory contains playable `original.mp4`, playable `overlay.mp4`, and `telemetry.csv` with exact header `time,frame,wheel,speed`, with a 1:1 match between frame count in both videos and data row count in the CSV.
- **SC-006 (Graceful Non-Track Resilience)**: Running the pipeline on non-track footage (`runs/smoke_test_20261224_172830/sample.mp4` and `reference/my-car-control/video/20260629103348.mp4`) completes with zero exceptions, zero non-finite (`NaN`/`inf`) control outputs, and a fully synchronized 3-artifact bundle.
- **SC-007 (Throttle Deadzone Calibration Accuracy)**: With `min_effective_byte` and safe effective upper cap set in `config.yaml`, `speed = 0.0` maps deterministically to `stop_byte` (`128`), and strictly increasing `speed` values in `(0.0, 100.0]` map monotonically inside `[min_effective_byte, max_effective_byte]`.

## Assumptions

- All 8 real FPV track videos in `reference/videos/` (`20261108*.mp4` and `4.mp4`–`8.mp4`) run at approximately `25 FPS`, matching the physical RC car's verified effective rate (`~25.3 FPS`); offline controller timing uses frame timestamps reported by `VideoFileBackend`.
- `TPP_view.mp4`, `demo1.mp4`, and `demo2.mp4` in `reference/videos/` are overhead/third-person reference clips rather than FPV streams; batch processing may target FPV track clips explicitly or handle non-FPV clips gracefully without failing.
- Because the pink 70×100 cm track (`reference/images/1.jpeg`) currently has only an overhead photo and no FPV video recording, Phase 2 pink-track verification uses cropped or perspective-projected samples derived from that photo until a real FPV recording on the pink board is captured.
- Offline video playback via `VideoFileBackend` is open-loop with respect to vehicle motion (computed `wheel`/`speed` commands do not alter recorded camera motion); closed-loop driving validation occurs in Phase 3 (FPV Simulator) and Phase 5 (Physical Car).
- Default early downscale working width is chosen in the `320–480 px` range (preserving aspect ratio) and default lower road ROI covers approximately the bottom `40–45%` of frame height, both tunable in `config.yaml`.
- Runtime battery estimation thresholds for the `3.7V 100mAh` LiPo battery remain provisional unmeasured estimates in `config.yaml` until timed during a real discharge run.
