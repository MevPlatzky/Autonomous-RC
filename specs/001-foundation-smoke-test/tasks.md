# Tasks: Foundation & Hardware Smoke Test

**Input**: Design documents from `/specs/001-foundation-smoke-test/`

**Prerequisites**: [plan.md](./plan.md), [spec.md](./spec.md), [research.md](./research.md), [data-model.md](./data-model.md), [contracts/](./contracts/), [quickstart.md](./quickstart.md)

**Tests**: Included as requested by the user ("ובדיקות יחידה עם Mock ל-UDP כדי שנוכל לבדוק את הקוד גם בלי שהרכב מחובר") and `plan.md`. All unit tests run offline using `MockUdpTransport`, `FakeVideoCapture`, and `FakeClock`.

**Organization**: Tasks are grouped by user story in dependency order so each story can be built and validated independently.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (`[US1]`..`[US5]`) — omitted on Setup, Foundational, and Polish phases
- Exact file paths are included in every task description

## Path Conventions

- Single-project `src/` layout at repository root (`src/autonomous_rc/`, `scripts/`, `docs/`, `tests/`, `config.yaml`, `requirements.txt`, `pyproject.toml`, `README.md`)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Initialize repository layout, Python dependencies, pytest configuration, single-source `config.yaml`, and shared offline test doubles.

- [X] T001 Create Phase 1 directory structure (`src/autonomous_rc/core/`, `src/autonomous_rc/hardware/`, `src/autonomous_rc/backends/`, `scripts/`, `docs/`, `tests/unit/`, `tests/integration/`) and empty package markers in `src/autonomous_rc/__init__.py`, `src/autonomous_rc/core/__init__.py`, `src/autonomous_rc/hardware/__init__.py`, and `src/autonomous_rc/backends/__init__.py`
- [X] T002 [P] Create Python dependency manifest (`opencv-python`, `numpy`, `PyYAML`, `pytest`) in `requirements.txt`
- [X] T003 [P] Create minimal pytest `src`-layout configuration (`[tool.pytest.ini_options] pythonpath = ["src"]`) in `pyproject.toml`
- [X] T004 [P] Create single-source default configuration file matching `data-model.md` (`car.ip`, `car.control_port`, `car.rtsp_url`, `car.rtsp_substream_candidates`, `car.rtsp_transport`, `car.rtsp_ffmpeg_options`, `car.rtsp_buffer_size`, `car.connect_timeout_s`, `protocol.base_packet_hex`, `protocol.steering_offset`, `protocol.throttle_offset`, `protocol.checksum_offset`, `protocol.checksum_input_offsets`, `steering.center_byte`, `steering.min_byte`, `steering.max_byte`, `steering.step_percent`, `steering.invert`, `throttle.stop_byte`, `throttle.forward_min_offset`, `throttle.forward_max_offset`, `throttle.reverse_test_offset`, `throttle.invert`, `safety.heartbeat_interval_s`, `safety.watchdog_timeout_ms`, `safety.stop_burst_count`, `safety.stop_burst_interval_s`, `battery.full_until_minutes`, `battery.medium_until_minutes`, `smoke_test.default_clip_duration_s`, `smoke_test.output_dir`, `smoke_test.display_width`, `smoke_test.display_height`, `smoke_test.default_forward_speed`, `video_file.fallback_fps`) in `config.yaml`
- [X] T005 [P] Create shared offline test doubles (`MockUdpTransport`, `FakeVideoCapture`, `FakeClock`, and synthetic MP4 writer helper) in `tests/conftest.py`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Typed configuration loader and strict validation required by all backends, hardware modules, and the smoke test.

**CRITICAL**: No user story work should begin until this phase is complete.

- [X] T006 Implement typed frozen config dataclasses (`AppConfig` and section dataclasses) and strict `load_config()` enforcing every validation rule defined in `data-model.md` for `car.ip`, `car.control_port`, `car.rtsp_url`, `car.rtsp_substream_candidates`, `car.rtsp_transport`, `car.rtsp_ffmpeg_options`, `car.rtsp_buffer_size`, `car.connect_timeout_s`, `protocol.base_packet_hex`, `protocol.steering_offset`, `protocol.throttle_offset`, `protocol.checksum_offset`, `protocol.checksum_input_offsets`, `steering.center_byte`, `steering.min_byte`, `steering.max_byte`, `steering.step_percent`, `steering.invert`, `throttle.stop_byte`, `throttle.forward_min_offset`, `throttle.forward_max_offset`, `throttle.reverse_test_offset`, `throttle.invert`, `safety.heartbeat_interval_s`, `safety.watchdog_timeout_ms`, `safety.stop_burst_count`, `safety.stop_burst_interval_s`, `battery.full_until_minutes`, `battery.medium_until_minutes`, `smoke_test.default_clip_duration_s`, `smoke_test.output_dir`, `smoke_test.display_width`, `smoke_test.display_height`, `smoke_test.default_forward_speed`, and `video_file.fallback_fps` in `src/autonomous_rc/config.py`
- [X] T007 [P] Add unit tests verifying valid loading of `config.yaml` and rejection of invalid bounds, hex length, offsets, transport names, and battery thresholds in `tests/unit/test_config.py`

**Checkpoint**: Foundation ready — core contracts and user story phases can now proceed.

---

## Phase 3: User Story 2 - Unified Backend Contracts & Swappable Architecture (Priority: P1)

**Goal**: Define backend-agnostic core domain types and ABC contracts (`FrameSource`, `Actuator`, `CarBackend`, `FramePacket`, canonical `ControlCommand`) so downstream perception and control loops run unmodified across any backend.

**Independent Test**: Verify `ControlCommand` normalization/clamping/non-finite rejection/`stop()`, `FramePacket`, `BatteryLevel`, and context-managed `CarBackend` behavior via `pytest tests/unit/test_types.py -v` with zero hardware dependencies.

### Implementation & Tests for User Story 2

- [X] T008 [P] [US2] Implement core domain types citing `data-model.md` (`FramePacket.timestamp`, `FramePacket.frame_idx`, `FramePacket.image`, `ControlCommand.wheel`, `ControlCommand.speed`, `BatteryLevel.FULL`, `BatteryLevel.MEDIUM`, `BatteryLevel.EMPTY`, `VideoMetadata.width`, `VideoMetadata.height`, `VideoMetadata.fps`, `VideoMetadata.frame_count`, `CameraProfileReport.clip_path`, `CameraProfileReport.width`, `CameraProfileReport.height`, `CameraProfileReport.frame_count`, `CameraProfileReport.duration_s`, `CameraProfileReport.effective_fps`) including `ControlCommand.clamped()` and `ControlCommand.stop()` in `src/autonomous_rc/core/types.py`
- [X] T009 [P] [US2] Implement backend-agnostic ABCs `FrameSource`, `Actuator`, and composite context-managed `CarBackend` per `contracts/backend-contracts.md` in `src/autonomous_rc/core/interfaces.py`
- [X] T010 [US2] Export public core types and interfaces cleanly from `src/autonomous_rc/core/__init__.py` and `src/autonomous_rc/__init__.py` (depends on T008, T009)
- [X] T011 [P] [US2] Add unit tests verifying `ControlCommand.clamped()`, non-finite input rejection, `ControlCommand.stop()`, `FramePacket`, `BatteryLevel`, and `CarBackend` context-manager cleanup contract in `tests/unit/test_types.py`

**Checkpoint**: Core domain contracts are locked and unit-tested — `PhysicalCarBackend` (US3), `VideoFileBackend` (US4), and docs (US5) can now build cleanly on top of `core/`.

---

## Phase 4: User Story 3 - Low-Latency Physical Car Control with Fail-Safe Watchdog & Battery Indicator (Priority: P1)

**Goal**: Implement the isolated UDP/RTSP/battery hardware layer (including ultra-low-latency FFmpeg flags, sub-stream probing, and Latest-Frame-Only capture preventing Buffer Bloat) and compose it into `PhysicalCarBackend` with a 20 Hz heartbeat and > 500 ms fail-safe watchdog.

**Independent Test**: Run `pytest tests/unit/test_protocol.py tests/unit/test_rtsp_reader.py tests/unit/test_battery.py tests/unit/test_physical_backend.py -v` offline with `MockUdpTransport`, `FakeVideoCapture`, and `FakeClock` proving packet checksum, polarity inversion, zero Buffer Bloat, 20 Hz heartbeat, > 500 ms auto-stop burst, E-stop, reverse test, and battery transitions.

### Isolated Hardware Layer & Tests for User Story 3

- [X] T012 [P] [US3] Implement isolated UDP protocol layer (`RawDriveCommand` citing `data-model.md` `RawDriveCommand.steering` and `RawDriveCommand.throttle`, `UdpTransport` protocol, `SocketUdpTransport`, and `UdpCommandClient` with 16-byte packet encoding, XOR checksum, steering/throttle mapping with `invert`, `map_reverse_smoke_test()`, and `send_stop_burst()`) per `contracts/hardware-protocol.md` and `contracts/backend-contracts.md` in `src/autonomous_rc/hardware/protocol.py`
- [X] T013 [P] [US3] Implement ultra-low-latency RTSP reader (`StreamProbeResult` citing `data-model.md` `StreamProbeResult.url`, `StreamProbeResult.opened`, `StreamProbeResult.width`, `StreamProbeResult.height`, `StreamProbeResult.measured_fps`, `StreamProbeResult.error`, `build_ffmpeg_capture_options()`, `probe_rtsp_streams()`, and threaded Latest-Frame-Only `LatestFrameGrabber` applying `OPENCV_FFMPEG_CAPTURE_OPTIONS` and `CAP_PROP_BUFFERSIZE`) per `contracts/backend-contracts.md` and `contracts/hardware-protocol.md` in `src/autonomous_rc/hardware/rtsp_reader.py`
- [X] T014 [P] [US3] Implement `BatteryMonitor` (`Full`/`Medium`/`Empty` active-runtime estimator using `data-model.md` `battery.full_until_minutes` and `battery.medium_until_minutes`, `start()`, `pause()`, `elapsed_minutes()`, `status()`, `reset()`, and optional `telemetry_provider` override hook) per `contracts/backend-contracts.md` in `src/autonomous_rc/hardware/battery.py`
- [X] T015 [P] [US3] Add offline unit tests using `MockUdpTransport` verifying 16-byte packet layout, XOR checksum, `steering.invert` and `throttle.invert` mappings, `map_reverse_smoke_test()`, and 10x stop-burst dispatch in `tests/unit/test_protocol.py`
- [X] T016 [P] [US3] Add offline unit tests using `FakeVideoCapture` and `FakeClock` verifying `build_ffmpeg_capture_options()` (UDP/TCP + `nobuffer`/`low_delay`), `probe_rtsp_streams()`, Latest-Frame-Only overwrite (zero Buffer Bloat), `frame_age_ms()`, and stream disconnect in `tests/unit/test_rtsp_reader.py`
- [X] T017 [P] [US3] Add unit tests verifying `BatteryMonitor` `Full` -> `Medium` -> `Empty` transitions, `reset()`, and `telemetry_provider` override hook in `tests/unit/test_battery.py`

### Backend Composition & Safety Watchdog for User Story 3

- [X] T018 [US3] Implement `PhysicalCarBackend` composing `UdpCommandClient`, `LatestFrameGrabber`, and `BatteryMonitor` with single 20 Hz heartbeat + > 500 ms fail-safe watchdog thread, `send_reverse_smoke_test()`, `emergency_stop()`, `clear_emergency_stop()`, `reset_battery()`, fault state properties, and idempotent safe `close()` per `contracts/backend-contracts.md` and `data-model.md` lifecycle invariants in `src/autonomous_rc/backends/physical.py` (depends on T010, T012, T013, T014)
- [X] T019 [US3] Add offline unit tests using `MockUdpTransport`, `FakeVideoCapture`, and `FakeClock` verifying 20 Hz heartbeat keep-alive, > 500 ms frame-stall watchdog stop burst, stream-drop fail-safe, `emergency_stop()`/`clear_emergency_stop()`, `send_reverse_smoke_test()` refusal when faulted/estopped, and guaranteed safe cleanup on exception in `tests/unit/test_physical_backend.py` (depends on T018)

**Checkpoint**: `PhysicalCarBackend` and isolated UDP/RTSP/battery modules are fully implemented and proven offline via mocks.

---

## Phase 5: User Story 1 - Hardware Connection Reconnaissance & Safe Interactive Smoke Test (Priority: P1) MVP

**Goal**: Deliver the interactive operator script `scripts/hardware_smoke_test.py` verifying Forward, Backward, Left, Right, neutral/center, Emergency Stop, live low-latency FPV video with HUD, battery status (`Full`/`Medium`/`Empty`), RTSP sub-stream probing (`--probe-streams`), and raw MP4 sample clip capture with `CameraProfileReport`.

**Independent Test**: Run `pytest tests/unit/test_smoke_test_cli.py -v` offline for CLI flags, `--probe-streams` table output, and raw MP4 `CameraProfileReport`; then run `python scripts/hardware_smoke_test.py --probe-streams` and `python scripts/hardware_smoke_test.py` on the physical car per `quickstart.md` Section 4.

### Implementation & Tests for User Story 1

- [X] T020 [US1] Implement interactive Hardware Smoke Test CLI (`--config`, `--clip-duration`, `--no-display`, `--probe-streams`), OpenCV HUD overlay (`Wheel`, `Speed`, `RAW`, `FPS`, `Age`, `Battery`, fault/ESTOP banner, `REC` timer, key legend), all keybindings (`W`, `S`, `A`, `D`, `C`, `SPACE`, `X`, `E`, `R`, `B`, `Q`/`ESC`), raw `mp4v` clip capture to `runs/smoke_test_<timestamp>/sample.mp4` (citing `data-model.md` `CameraProfileReport.clip_path`, `CameraProfileReport.width`, `CameraProfileReport.height`, `CameraProfileReport.frame_count`, `CameraProfileReport.duration_s`, `CameraProfileReport.effective_fps`), console `Camera Profile Report`, and Wi-Fi/VLC connection troubleshooting per `contracts/smoke-test-cli.md` in `scripts/hardware_smoke_test.py` (depends on T018)
- [X] T021 [US1] Add offline unit tests for CLI argument parsing, `--probe-streams` formatted table output, and raw MP4 `CameraProfileReport` calculation using mocked streams and synthetic frames in `tests/unit/test_smoke_test_cli.py` (depends on T020)

**Checkpoint**: MVP complete — safe, interactive hardware smoke test and sub-stream prober are ready to run on the real RC car.

---

## Phase 6: User Story 4 - Offline Recorded Video Playback Backend (Priority: P2)

**Goal**: Implement `VideoFileBackend` so recorded `.mp4` FPV videos run through the exact same `CarBackend` contract as the physical car.

**Independent Test**: Run `pytest tests/unit/test_video_file_backend.py tests/integration/test_reference_video.py -v` confirming sequential `FramePacket` continuity, clean EOF, error handling on missing files, non-actuating command sink, and seamless backend swapping.

### Implementation & Tests for User Story 4

- [X] T022 [US4] Implement `VideoFileBackend` (sequential MP4 `FramePacket` reading, `VideoMetadata` with `data-model.md` `video_file.fallback_fps`, clean `None` EOF, descriptive `FileNotFoundError`/`RuntimeError` on invalid paths, non-actuating `ControlCommand` sink with `last_command`, and `BatteryLevel.FULL`) per `contracts/backend-contracts.md` in `src/autonomous_rc/backends/video_file.py` and export `PhysicalCarBackend` and `VideoFileBackend` from `src/autonomous_rc/backends/__init__.py` (depends on T010)
- [X] T023 [P] [US4] Add unit tests for synthetic MP4 sequential playback, fallback FPS on zero-FPS metadata, EOF signaling, missing-file error, non-actuating command sink, and backend-agnostic consumer swappability between `VideoFileBackend` and mocked `PhysicalCarBackend` in `tests/unit/test_video_file_backend.py` (depends on T022)
- [X] T024 [P] [US4] Add integration test validating end-to-end sequential playback of `reference/my-car-control/video/20260629103348.mp4` (`1920x1080`, ~`25 FPS`, `1505` frames; auto-skipped if absent) in `tests/integration/test_reference_video.py` (depends on T022)

**Checkpoint**: Both `PhysicalCarBackend` and `VideoFileBackend` satisfy `CarBackend` identically.

---

## Phase 7: User Story 5 - Project Foundation Documentation (Priority: P2)

**Goal**: Deliver honest, clear, course-ready baseline documentation covering Phase 1 capabilities, verified car protocol details, and Phase 2–5 architectural non-functional requirements.

**Independent Test**: Audit `README.md` and `docs/SRS.md` against implemented files per `quickstart.md` Section 5 ensuring 100% factual accuracy and Constitution `v1.1.0` alignment.

### Implementation for User Story 5

- [X] T025 [P] [US5] Write honest Phase 1 project overview, mission, explicit exclusions, Hexagonal architecture summary, car Wi-Fi connection guide (from `reference/my-car-control`), installation, offline `pytest` commands, and `--probe-streams` / `hardware_smoke_test.py` quick-start (clearly marking Phases 2–6 as planned) in `README.md`
- [X] T026 [P] [US5] Write baseline Software Requirements Specification documenting Functional Requirements, Non-Functional Requirements — explicitly **Ultra-Low Latency** (FFmpeg `nobuffer`/`low_delay`/UDP/sub-stream probing, Latest-Frame-Only capture, Phase 2 early downscaling + lightweight working space, Phase 5 Binary WebSocket / FPS-capped MJPEG decoupled from control) and **Track-Color Agnosticism** (Phase 2+ configurable contrast/polarity or fast color-sampling calibration with zero hardcoded track/line color thresholds) — verified Hardware Protocol Interface (`contracts/hardware-protocol.md`), Unified Software Contracts (`contracts/backend-contracts.md`), Constraints, and Explicit Exclusions in `docs/SRS.md`

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Verify the complete offline test suite, CLI help/validation checks, and documentation honesty against Constitution `v1.1.0`.

- [X] T027 Install `pytest` (if missing) via `requirements.txt` and run full offline verification (`pytest tests/unit tests/integration -v`) confirming zero failures across all unit and integration suites
- [X] T028 Run `quickstart.md` offline validation checks (`python scripts/hardware_smoke_test.py --help` and `load_config("config.yaml")` smoke check) and resolve any import, wiring, or CLI UX issues found across `src/`, `scripts/`, and `tests/`
- [X] T029 Perform honesty and Constitution `v1.1.0` compliance audit across `README.md`, `docs/SRS.md`, `config.yaml`, and implemented Phase 1 modules ensuring every documented claim matches actual repository capabilities

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1: Setup (`T001`–`T005`)**: No dependencies — start immediately.
- **Phase 2: Foundational (`T006`–`T007`)**: Depends on Phase 1 — **blocks** all user stories.
- **Phase 3: US2 Core Contracts (`T008`–`T011`)**: Depends on Phase 2 — unlocks US3, US4, and US5.
- **Phase 4: US3 Physical Car Control (`T012`–`T019`)**: Depends on Phase 3 (`T010`).
- **Phase 5: US1 Hardware Smoke Test (`T020`–`T021`)**: Depends on Phase 4 (`T018`).
- **Phase 6: US4 Video File Backend (`T022`–`T024`)**: Depends on Phase 3 (`T010`) — can run in parallel with Phase 4 and Phase 5!
- **Phase 7: US5 Foundation Docs (`T025`–`T026`)**: Can run in parallel after Phase 3 (finalized against Phase 5/6 paths before Phase 8 audit).
- **Phase 8: Polish (`T027`–`T029`)**: Depends on Phases 1–7 completion.

### Dependency Graph

```text
Phase 1 (Setup)
  -> Phase 2 (Foundational: config.py)
       -> Phase 3 (US2: core types & interfaces)
            ├── -> Phase 4 (US3: hardware/ + PhysicalCarBackend)
            │        -> Phase 5 (US1: hardware_smoke_test.py)  [MVP]
            ├── -> Phase 6 (US4: VideoFileBackend)              [parallel]
            └── -> Phase 7 (US5: README.md + docs/SRS.md)       [parallel]
                 -> Phase 8 (Polish: pytest + quickstart + honesty audit)
```

---

## Parallel Opportunities

- **Within Phase 1**: `T002`, `T003`, `T004`, and `T005` touch distinct files and run in parallel after `T001`.
- **Within Phase 3 (US2)**: `T008`, `T009`, and `T011` touch distinct files and can be authored in parallel before finalizing exports (`T010`).
- **Within Phase 4 (US3)**: All three isolated hardware modules (`T012`, `T013`, `T014`) AND all three hardware unit test files (`T015`, `T016`, `T017`) run in parallel before composing `PhysicalCarBackend` (`T018`).
- **Cross-Story**: Once Phase 3 completes, US4 (`T022`–`T024`) and US5 (`T025`–`T026`) can proceed in parallel alongside US3/US1.

### Parallel Example: User Story 3 Hardware Layer

```text
# Launch isolated hardware modules together:
T012 [P] [US3] src/autonomous_rc/hardware/protocol.py
T013 [P] [US3] src/autonomous_rc/hardware/rtsp_reader.py
T014 [P] [US3] src/autonomous_rc/hardware/battery.py

# Launch their offline unit tests together:
T015 [P] [US3] tests/unit/test_protocol.py
T016 [P] [US3] tests/unit/test_rtsp_reader.py
T017 [P] [US3] tests/unit/test_battery.py
```

---

## Implementation Strategy

### MVP First (Phases 1–5)
1. Complete Phase 1 (Setup) and Phase 2 (Foundational `config.py`).
2. Complete Phase 3 (US2 core contracts).
3. Complete Phase 4 (US3 isolated UDP/RTSP/battery layer + `PhysicalCarBackend` with Mock UDP tests).
4. Complete Phase 5 (US1 `scripts/hardware_smoke_test.py` with `--probe-streams` and raw MP4 profiling).
5. **STOP and VALIDATE**: Pass all offline mock tests, then test live on the physical RC car (wheels raised first!).

### Incremental Delivery (Phases 6–8)
6. Add Phase 6 (US4 `VideoFileBackend` + reference 1080p MP4 integration test).
7. Add Phase 7 (US5 honest `README.md` and `docs/SRS.md` anchored to Constitution `v1.1.0`).
8. Complete Phase 8 (full `pytest` run, `quickstart.md` checks, and honesty audit).

---

## Notes

- Every unit test runs **100% offline** using `MockUdpTransport`, `FakeVideoCapture`, and `FakeClock` — no physical car required.
- `reference/` and `runs/` are gitignored; `test_reference_video.py` skips cleanly when `reference/my-car-control/video/20260629103348.mp4` is absent.
- Commit cleanly after each completed phase/checkpoint.
