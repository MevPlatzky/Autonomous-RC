# Tasks: CV Lane Perception, PID Controller, Overlay & Race Recorder

**Input**: Design documents from `/specs/002-cv-pid-overlay-recorder/`

**Prerequisites**: [plan.md](./plan.md), [spec.md](./spec.md), [research.md](./research.md), [data-model.md](./data-model.md), [contracts/pipeline-contracts.md](./contracts/pipeline-contracts.md), [quickstart.md](./quickstart.md)

**Tests**: Included as requested in `/speckit-plan` (unit tests for PID, dashed centerline detection including solid-border rejection and gaps, `min_effective_byte`, overlay, `telemetry.csv` schema and 1:1 parity in `RaceRecorder`, plus integration tests against reference tracks and `sample.mp4`).

**Organization**: Tasks are grouped by user story in priority/dependency order so each story can be implemented and validated independently.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (`[US1]`..`[US5]`) — omitted on Setup, Foundational, and Polish phases
- Exact file paths are included in every task description

## Path Conventions

- Single-project `src/` layout at repository root (`src/autonomous_rc/`, `scripts/`, `tests/`, `config.yaml`, `docs/`, `README.md`)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Create the Phase 2 package structure and update single-source `config.yaml` with throttle deadzone bytes, provisional battery comments, and perception/control/overlay/recorder sections.

- [X] T001 Create Phase 2 package directories (`src/autonomous_rc/perception/`, `src/autonomous_rc/control/`, `src/autonomous_rc/recording/`) and initial package markers in `src/autonomous_rc/perception/__init__.py`, `src/autonomous_rc/control/__init__.py`, and `src/autonomous_rc/recording/__init__.py`
- [X] T002 [P] Update `config.yaml` per [data-model.md](./data-model.md) to replace throttle forward offsets with `throttle.stop_byte`, `throttle.min_effective_byte`, `throttle.max_effective_byte`, `throttle.reverse_test_offset`, and `throttle.invert`; mark `battery.full_until_minutes` and `battery.medium_until_minutes` explicitly as provisional unmeasured estimates; and add `perception` (including all 5 profiles: `dark_mat_white_dash`, `white_board_black_dash`, `pink_board_black_dash`, `light_on_dark`, `dark_on_light`), `control`, `overlay`, and `recorder` sections

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Typed configuration dataclasses, strict load-time validation, and shared synthetic track-frame test fixtures required by all user stories.

**⚠️ CRITICAL**: Complete this phase before beginning user story implementation.

- [X] T003 Extend `src/autonomous_rc/config.py` with frozen dataclasses (`ThrottleConfig`, `TrackProfileConfig`, `PerceptionConfig`, `ControlConfig`, `OverlayConfig`, `RecorderConfig`, updated `AppConfig`) and strict `load_config()` validation enforcing every rule in [data-model.md](./data-model.md) for `throttle.stop_byte`, `throttle.min_effective_byte`, `throttle.max_effective_byte`, `throttle.reverse_test_offset`, `throttle.invert`, `perception.working_width`, `perception.roi_top_ratio`, `perception.roi_bottom_ratio`, `perception.roi_top_width_ratio`, `perception.roi_bottom_width_ratio`, `perception.lookahead_ratio`, `perception.blur_kernel_size`, `perception.num_scanlines`, `perception.fit_degree`, `perception.ema_alpha`, `perception.min_confidence`, `perception.max_coast_frames`, `perception.coast_decay`, `perception.lost_decay`, `perception.gating_width_ratio`, `perception.default_profile`, `perception.profiles`, `TrackProfileConfig.polarity`, `TrackProfileConfig.morph_kernel_width`, `TrackProfileConfig.contrast_threshold`, `TrackProfileConfig.max_marking_saturation`, `TrackProfileConfig.min_component_area`, `TrackProfileConfig.max_component_area`, `TrackProfileConfig.max_stroke_width_ratio`, `TrackProfileConfig.max_dash_height_ratio`, `TrackProfileConfig.max_row_fill_ratio`, `TrackProfileConfig.filter_solid_borders`, `TrackProfileConfig.use_border_midpoint_fallback`, `TrackProfileConfig.min_lane_width_ratio`, `TrackProfileConfig.max_lane_width_ratio`, `TrackProfileConfig.road_color_bgr`, `TrackProfileConfig.road_color_tolerance`, `control.kp`, `control.ki`, `control.kd`, `control.integral_limit`, `control.derivative_alpha`, `control.dt_min_s`, `control.dt_max_s`, `control.nominal_dt_s`, `control.lost_integral_decay`, `control.max_wheel_step`, `control.min_speed`, `control.max_speed`, `control.lost_lane_speed`, `control.curvature_speed_weight`, `control.speed_curve_power`, `overlay.centerline_color_bgr`, `overlay.centerline_thickness`, `overlay.lookahead_radius`, `overlay.show_roi_guide`, `overlay.hud_alpha`, `recorder.output_dir`, `recorder.codec`, `recorder.queue_size`, and `recorder.mode` (depends on T002)
- [X] T004 [P] Update `tests/unit/test_config.py` to verify loading of extended `config.yaml` and strict boundary rejection for `throttle`, `perception`, `TrackProfileConfig`, `control`, `overlay`, and `recorder` (depends on T003)
- [X] T005 [P] Add synthetic track-frame generators (Track A dark mat with white dashes and optional checkered row, Track B white board with solid black outer borders, dashed black centerline and dark floor outside board, Track C pink board with black dashes and solid borders, and blank gap frame) in `tests/conftest.py`

**Checkpoint**: Foundation ready — user stories US1–US4 can now be implemented independently and in parallel.

---

## Phase 3: User Story 1 - Real-Time Track-Color-Agnostic Dashed Centerline Perception (Priority: P1) 🎯 MVP

**Goal**: Deliver real-time (`>= 25 FPS` on CPU), unflipped, track-color-agnostic dashed centerline detection with early downscaling, lower 40–45% ROI, local contrast (`Top-Hat` / `Black-Hat`), solid-border and checkered-row rejection, horizontal gating, optional dual-border midpoint fallback, polynomial fit, and EMA/coasting/lost tracking states.

**Independent Test**: Run `pytest tests/unit/test_lane_detector.py -v` verifying synthetic Track A/B/C tracking, solid-border and dark-floor rejection, checkered-row rejection, inter-dash gap coasting -> `LOST`, color-sampling calibration helper, directional polarity, raw frame immutability, and perception throughput.

### Implementation & Tests for User Story 1

- [X] T006 [P] [US1] Implement `TrackingStatus` (`TrackingStatus.TRACKING`, `TrackingStatus.COASTING`, `TrackingStatus.LOST`), `LaneEstimate` (`LaneEstimate.status`, `LaneEstimate.valid`, `LaneEstimate.lateral_error`, `LaneEstimate.curvature`, `LaneEstimate.confidence`, `LaneEstimate.lookahead_point`, `LaneEstimate.centerline_points`, `LaneEstimate.roi_box`, `LaneEstimate.matched_scanlines`, `LaneEstimate.total_scanlines`, `LaneEstimate.profile_name`, `LaneEstimate.used_border_fallback`), and `ColorSample` (`ColorSample.road_color_bgr`, `ColorSample.marking_color_bgr`, `ColorSample.suggested_polarity`) citing [data-model.md](./data-model.md) in `src/autonomous_rc/perception/types.py`
- [X] T007 [US1] Implement `LaneDetector`, `sample_track_colors()`, and `profile_from_color_sample()` in `src/autonomous_rc/perception/lane_detector.py` per [contracts/pipeline-contracts.md](./contracts/pipeline-contracts.md) and [research.md](./research.md) (native unflipped orientation, early downscaling to `perception.working_width`, proportional lower ROI, Top-Hat/Black-Hat local contrast + optional saturation & CIE Lab road mask, checkered-row rejection, connected-component solid-border filtering, horizontal gating + optional dual-border midpoint fallback, polynomial fit, EMA temporal smoothing, and `TRACKING`/`COASTING`/`LOST` state machine) (depends on T003, T006)
- [X] T008 [US1] Export public perception types and `LaneDetector` helpers from `src/autonomous_rc/perception/__init__.py` (depends on T006, T007)
- [X] T009 [P] [US1] Write offline unit tests in `tests/unit/test_lane_detector.py` covering Track A (`dark_mat_white_dash` + checkered row rejection), Track B (`white_board_black_dash` + solid black border and dark outer floor rejection), Track C (`pink_board_black_dash`), inter-dash gap persistence (`COASTING` -> `LOST`), `sample_track_colors()` / `profile_from_color_sample()`, unflipped directional polarity (`right -> +error`, `left -> -error`), raw frame immutability, and `>= 25 FPS` perception throughput (depends on T005, T007)

**Checkpoint**: MVP core perception is complete and independently verified offline.

---

## Phase 4: User Story 2 - Closed-Loop PID Steering, Adaptive Cornering Speed & Throttle Deadzone Calibration (Priority: P1)

**Goal**: Deliver discrete PID steering with real `dt` clamping, anti-windup, and tight-turn (`70×100 cm`) adaptive cornering slowdown (no reverse), plus wire-level throttle deadzone mapping (`min_effective_byte` / `max_effective_byte`) verified offline.

**Independent Test**: Run `pytest tests/unit/test_pid_controller.py tests/unit/test_protocol.py tests/unit/test_physical_backend.py tests/unit/test_smoke_test_cli.py -v` verifying PID math, anti-windup, adaptive cornering speed, zero reverse, `LOST` behavior, deadzone mapping, and zero Phase 1 regressions.

### Implementation & Tests for User Story 2

- [X] T010 [P] [US2] Implement `SteeringControllerState` (`SteeringControllerState.prev_error`, `SteeringControllerState.integral`, `SteeringControllerState.prev_derivative`, `SteeringControllerState.last_timestamp`, `SteeringControllerState.last_wheel`), `ControllerDebug` (`ControllerDebug.dt`, `ControllerDebug.p_term`, `ControllerDebug.i_term`, `ControllerDebug.d_term`, `ControllerDebug.turn_factor`), and `PidSpeedController` citing [data-model.md](./data-model.md) and [contracts/pipeline-contracts.md](./contracts/pipeline-contracts.md) in `src/autonomous_rc/control/pid_controller.py`, and export public symbols in `src/autonomous_rc/control/__init__.py` (depends on T003, T006)
- [X] T011 [P] [US2] Update `UdpCommandClient.map_throttle()` in `src/autonomous_rc/hardware/protocol.py` per [contracts/pipeline-contracts.md](./contracts/pipeline-contracts.md) citing [data-model.md](./data-model.md) (`throttle.stop_byte`, `throttle.min_effective_byte`, `throttle.max_effective_byte`, `throttle.invert`) so `speed == 0.0` maps strictly to `stop_byte` and `(0.0, 100.0]` maps monotonically across `[min_effective_byte, max_effective_byte]` (depends on T003)
- [X] T012 [P] [US2] Write offline unit tests in `tests/unit/test_pid_controller.py` verifying real `dt` computation and clamping, P/I/D steering signs, integral anti-windup bounds, sharp-turn cornering slowdown for tight `70×100 cm` tracks, zero reverse (`speed >= 0.0`), `LOST` lane behavior, and `reset()` (depends on T010)
- [X] T013 [P] [US2] Update `tests/unit/test_protocol.py` verifying `stop_byte` (`128`), `min_effective_byte` (`138`), `max_effective_byte` (`152`), monotonic progression across `(0.0, 100.0]`, and `throttle.invert=True` mirroring (depends on T011)
- [X] T014 [US2] Verify existing Phase 1 hardware backend tests in `tests/unit/test_physical_backend.py` and `tests/unit/test_smoke_test_cli.py` pass without regressions after the `ThrottleConfig` update (depends on T011, T013)

**Checkpoint**: PID controller, adaptive speed scheduler, and throttle deadzone calibration are verified offline with zero Phase 1 regressions.

---

## Phase 5: User Story 3 - Real-Time Visual Telemetry Overlay Rendering (Priority: P1)

**Goal**: Render crisp full-resolution overlays displaying a prominent yellow centerline, lookahead point, car reference center + lateral error vector, `Wheel %` centered bar, `Speed %` bar, active profile name, `FPS`, and tracking status badge without modifying the raw input frame.

**Independent Test**: Run `pytest tests/unit/test_overlay.py -v` verifying yellow centerline pixels, `LOST` status indicator without error, native output resolution preservation, and byte-for-byte immutability of the raw input frame.

### Implementation & Tests for User Story 3

- [X] T015 [P] [US3] Implement `OverlayRenderer` in `src/autonomous_rc/perception/overlay.py` per [contracts/pipeline-contracts.md](./contracts/pipeline-contracts.md) citing [data-model.md](./data-model.md) (`overlay.centerline_color_bgr`, `overlay.centerline_thickness`, `overlay.lookahead_radius`, `overlay.show_roi_guide`, `overlay.hud_alpha`) rendering the yellow centerline, lookahead point, car center & lateral error vector, `Wheel %` centered bar, `Speed %` bar, `FPS`, active profile name, and tracking badge onto a full-resolution copy, and export `OverlayRenderer` from `src/autonomous_rc/perception/__init__.py` (depends on T003, T006)
- [X] T016 [P] [US3] Write offline unit tests in `tests/unit/test_overlay.py` verifying prominent yellow centerline rendering, `LOST` status indicator without error, native output resolution preservation, and byte-for-byte immutability of input frame (depends on T015)

**Checkpoint**: Full-resolution overlay renderer is verified independently.

---

## Phase 6: User Story 4 - Asynchronous Non-Blocking Three-Artifact Race Recorder (Priority: P1)

**Goal**: Persist synchronized `original.mp4`, `overlay.mp4`, and `telemetry.csv` (`time,frame,wheel,speed`) using a single background writer thread supporting both `offline_lossless` (zero drops, 1:1 count parity) and `live_drop_oldest` (non-blocking for future live runs).

**Independent Test**: Run `pytest tests/unit/test_race_recorder.py -v` verifying exact `telemetry.csv` header, 1:1 frame-count parity across all 3 artifacts at original FPS in `offline_lossless` mode, synchronized drop behavior in `live_drop_oldest` mode, and clean finalization on exception.

### Implementation & Tests for User Story 4

- [X] T017 [P] [US4] Implement `TelemetryRecord` (`TelemetryRecord.time`, `TelemetryRecord.frame`, `TelemetryRecord.wheel`, `TelemetryRecord.speed`), `RaceRecordingBundle` (`RaceRecordingBundle.run_dir`, `RaceRecordingBundle.original_video_path`, `RaceRecordingBundle.overlay_video_path`, `RaceRecordingBundle.telemetry_csv_path`, `RaceRecordingBundle.frames_written`, `RaceRecordingBundle.dropped_frames`, `RaceRecordingBundle.fps`), and background-threaded dual-mode `RaceRecorder` (`offline_lossless` + `live_drop_oldest`) citing [data-model.md](./data-model.md) and [contracts/pipeline-contracts.md](./contracts/pipeline-contracts.md) in `src/autonomous_rc/recording/race_recorder.py`, and export public symbols from `src/autonomous_rc/recording/__init__.py` (depends on T003)
- [X] T018 [P] [US4] Write offline unit tests in `tests/unit/test_race_recorder.py` verifying exact `telemetry.csv` header `time,frame,wheel,speed`, 1:1 frame-count parity across `original.mp4`, `overlay.mp4`, and `telemetry.csv` at original FPS in `offline_lossless` mode, non-blocking synchronized drop behavior in `live_drop_oldest` mode, and clean finalization on exception (depends on T017)

**Checkpoint**: Asynchronous 3-artifact `RaceRecorder` is verified independently.

---

## Phase 7: User Story 5 - Offline Batch & Single-Video Pipeline Runner (Priority: P2)

**Goal**: Compose perception, PID control, overlay, and `RaceRecorder` into backend-agnostic `AutonomousPipeline` and expose `scripts/run_video_pipeline.py` for single videos, batch directories, and Track C still-image verification (`reference/images/1.jpeg`).

**Independent Test**: Run `pytest tests/integration/test_video_pipeline.py -v` and execute CLI scenarios from [quickstart.md](./quickstart.md).

### Implementation & Tests for User Story 5

- [X] T019 [US5] Implement `StepResult` (`StepResult.lane`, `StepResult.command`, `StepResult.overlay_image`, `StepResult.processing_ms`), `PipelineRunSummary` (`PipelineRunSummary.source_path`, `PipelineRunSummary.profile_name`, `PipelineRunSummary.total_frames`, `PipelineRunSummary.tracked_frames`, `PipelineRunSummary.coasting_frames`, `PipelineRunSummary.lost_frames`, `PipelineRunSummary.detection_rate_pct`, `PipelineRunSummary.avg_fps`, `PipelineRunSummary.avg_latency_ms`, `PipelineRunSummary.max_latency_ms`, `PipelineRunSummary.wheel_min`, `PipelineRunSummary.wheel_max`, `PipelineRunSummary.speed_min`, `PipelineRunSummary.speed_max`, `PipelineRunSummary.bundle`), and backend-agnostic `AutonomousPipeline` citing [data-model.md](./data-model.md) and [contracts/pipeline-contracts.md](./contracts/pipeline-contracts.md) in `src/autonomous_rc/pipeline.py`, and export from `src/autonomous_rc/__init__.py` (depends on T007, T010, T015, T017)
- [X] T020 [US5] Implement CLI runner (`--video`, `--dir`, `--image` for Track C `reference/images/1.jpeg` overlay PNG verification, `--profile`, `--config`, `--output-dir`, `--mode`, `--show`, `--no-record`, `--list-profiles`, formatted per-file summary table) in `scripts/run_video_pipeline.py` per [contracts/pipeline-contracts.md](./contracts/pipeline-contracts.md) (depends on T019)
- [X] T021 [US5] Write end-to-end integration tests in `tests/integration/test_video_pipeline.py` running `AutonomousPipeline` / `scripts/run_video_pipeline.py` on Track A (`reference/videos/2026110811243200.mp4`), Track B (`reference/videos/4.mp4`), Track C (`reference/images/1.jpeg`), and non-track `runs/smoke_test_20261224_172830/sample.mp4`, asserting `>= 25 FPS`, 1:1 3-artifact synchronization, zero crashes, and clean skip if local reference files are absent (depends on T020)

**Checkpoint**: Complete end-to-end Phase 2 pipeline runs across recorded videos and Track C still image.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Empirical validation and tuning on real reference footage, honest documentation updates, and final regression sweep.

- [X] T022 [P] Empirically validate `scripts/run_video_pipeline.py` across all 8 real FPV reference videos (`20261108*.mp4` with `dark_mat_white_dash`, `4.mp4`–`8.mp4` with `white_board_black_dash`) and `reference/images/1.jpeg` (`pink_board_black_dash`), tuning defaults in `config.yaml` if needed to achieve stable yellow centerline tracking and `>= 25 FPS` end-to-end
- [X] T023 [P] Update `README.md` and `docs/SRS.md` honestly once Phase 2 is verified, documenting implemented Phase 2 capabilities and CLI usage while keeping Phases 3–5 clearly marked as planned
- [X] T024 Run the complete `pytest` suite and execute all validation scenarios in [quickstart.md](./quickstart.md) confirming zero regressions across Phase 1 and Phase 2

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1: T001–T002)**: No dependencies — start immediately.
- **Foundational (Phase 2: T003–T005)**: Depends on Phase 1 (`T003` depends on `T002`; `T004` depends on `T003`; `T005` can run in parallel). **Blocks US1–US5.**
- **User Story 1 (Phase 3: T006–T009)**: Depends on Phase 2 (`T003`, `T005`).
- **User Story 2 (Phase 4: T010–T014)**: Depends on Phase 2 (`T003`) and `T006` (`LaneEstimate` type) for `T010`; throttle deadzone tasks (`T011`, `T013`, `T014`) depend only on `T003`.
- **User Story 3 (Phase 5: T015–T016)**: Depends on Phase 2 (`T003`) and `T006` (`LaneEstimate` type).
- **User Story 4 (Phase 6: T017–T018)**: Depends on Phase 2 (`T003`) only — fully independent of US1–US3.
- **User Story 5 (Phase 7: T019–T021)**: Integration layer — depends on `T007`, `T010`, `T015`, and `T017`.
- **Polish (Phase 8: T022–T024)**: Depends on US1–US5 completion.

### Parallel Opportunities

- After `T003` completes: `T004`, `T005`, `T006`, `T011`, and `T017` touch distinct files and can run simultaneously.
- After `T006` completes: `T007` (US1), `T010` (US2 PID), and `T015` (US3 Overlay) can run in parallel.
- All unit test files (`T009`, `T012`, `T013`, `T016`, `T018`) live in separate files and can run in parallel once their respective modules are created.

---

## Parallel Example: Core Phase 2 Modules (After `T003` + `T006`)

```bash
# Run core independent modules in parallel:
Task: "T007 [US1] Implement LaneDetector & color sampling in src/autonomous_rc/perception/lane_detector.py"
Task: "T010 [US2] Implement PidSpeedController in src/autonomous_rc/control/pid_controller.py"
Task: "T011 [US2] Update map_throttle() deadzone mapping in src/autonomous_rc/hardware/protocol.py"
Task: "T015 [US3] Implement OverlayRenderer in src/autonomous_rc/perception/overlay.py"
Task: "T017 [US4] Implement async dual-mode RaceRecorder in src/autonomous_rc/recording/race_recorder.py"
```

---

## Implementation Strategy

### MVP First (US1 Only)
1. Complete **Phase 1 (Setup: T001–T002)** and **Phase 2 (Foundational: T003–T005)**.
2. Complete **Phase 3 (US1: T006–T009)** — real-time, track-color-agnostic dashed centerline perception.
3. **STOP & VALIDATE**: Run `pytest tests/unit/test_lane_detector.py -v` before wiring downstream stages.

### Incremental Delivery
1. Setup + Foundational → Config & fixtures ready.
2. US1 (Perception) → Verify synthetic Tracks A/B/C & gap coasting.
3. US2 (PID + Throttle Deadzone) → Verify `dt` clamping, tight-turn slowdown, and `min_effective_byte = 138` (`0x8A`).
4. US3 (Overlay) → Verify crisp full-res yellow centerline HUD and raw frame immutability.
5. US4 (RaceRecorder) → Verify lossless 1:1 3-artifact offline sync and non-blocking live mode.
6. US5 (`AutonomousPipeline` + CLI + Integration) → Run on real Track A/B videos, Track C `1.jpeg`, and `sample.mp4`.
7. Polish (T022–T024) → Tune `config.yaml` on all 8 real FPV clips, update `README.md` and `docs/SRS.md`, run full regression suite.
