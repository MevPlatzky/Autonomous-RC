# Feature Specification: Foundation & Hardware Smoke Test

**Feature Branch**: `[001-foundation-smoke-test]`

**Created**: 2026-12-24

**Status**: Implemented. This is the original plan; the current requirements are in [docs/SRS.md](../../docs/SRS.md).

**Input**: User description: "Phase 1 (Foundation & Hardware Smoke Test): 1. Complete analysis of reference/my-car-control and concise Hebrew explanation of how to connect to the car (protocol, IP/port, video source, and commands). 2. Define the architectural skeleton and unified contracts: CarBackend / FrameSource / Actuator, FramePacket, and normalized ControlCommand (wheel 0-100 where 50 is straight, speed 0-100). 3. Implement PhysicalCarBackend (including dedicated thread for latest frame without lag, fail-safe auto-stop on timeout > 500ms, and basic battery indicator: Full/Medium/Empty) and VideoFileBackend for reading MP4 files. 4. Interactive hardware smoke test script (scripts/hardware_smoke_test.py) that tests on the real car: forward, backward, right, left, emergency stop, live FPV video display, and saving a short sample clip to measure resolution and FPS. 5. Create initial README.md and baseline docs/SRS.md."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Hardware Connection Reconnaissance & Safe Interactive Smoke Test (Priority: P1)

An operator connects to the physical Wi-Fi FPV RC car and runs the interactive Hardware Smoke Test tool to verify all basic motions (Forward, Backward, Left, Right), Emergency Stop, live FPV video display, battery level status (`Full` / `Medium` / `Empty`), and short sample video clip capture with measured resolution and frame rate (FPS).

**Why this priority**: Confirming the real car's camera feed, steering/throttle polarity, emergency stop reliability, and true resolution/FPS is the mandatory gate before building computer vision, control tuning, or simulator calibration.

**Independent Test**: Can be fully tested by joining the RC car's Wi-Fi network, launching the interactive smoke test tool, exercising Forward/Backward/Left/Right/Emergency Stop while observing the car and live video window, verifying battery state display, and saving a short sample clip with printed resolution and FPS metrics.

**Acceptance Scenarios**:

1. **Given** the car is powered on and the operator's computer is connected to the car's Wi-Fi network, **When** the operator launches the interactive hardware smoke test, **Then** the tool displays the live low-latency FPV video feed along with current steering/throttle state, measured live FPS, and basic battery status (`Full`, `Medium`, or `Empty`).
2. **Given** the smoke test is active and the car is safely positioned (raised off the ground or in an open space), **When** the operator triggers Forward, Backward, Left, or Right test actions, **Then** the car responds with the corresponding physical motion within configured gentle limits, and selecting neutral/center stops motion and centers steering.
3. **Given** the car is actively moving or steering during the smoke test, **When** the operator triggers Emergency Stop (or exits the tool), **Then** the car immediately receives repeated stop-and-center commands and comes to a safe halt with centered steering.
4. **Given** the live FPV stream is running in the smoke test, **When** the operator requests a sample clip capture, **Then** the tool saves a playable raw MP4 clip under the local run output directory and prints the measured resolution (width × height), total frames captured, duration, and effective FPS.

---

### User Story 2 - Unified Backend Contracts & Swappable Video Source/Actuator Architecture (Priority: P1)

An engineer builds downstream perception and control logic against unified, backend-agnostic contracts (`FrameSource`, `Actuator`, `CarBackend`, `FramePacket`, and normalized `ControlCommand`) so the exact same driving loop can consume frames and emit commands identically across physical hardware, recorded FPV videos, and a future simulator.

**Why this priority**: Enforcing strict separation between core driving logic and backend I/O guarantees that offline video tests, simulator tuning, and physical car runs reuse the exact same control code without branching or rewrites.

**Independent Test**: Can be fully tested by running a single consumer loop that reads `FramePacket` records and sends `ControlCommand` outputs against both `VideoFileBackend` and a test/physical `CarBackend` solely by swapping the backend instance, verifying identical behavior and safe boundary clamping.

**Acceptance Scenarios**:

1. **Given** any backend conforming to `FrameSource`, **When** the consumer requests the next frame, **Then** it receives a standardized `FramePacket` containing capture timestamp, monotonic 0-based frame index, and color image payload without exposing backend-specific transport details.
2. **Given** any backend conforming to `Actuator`, **When** the consumer issues a canonical `ControlCommand` (`wheel` in `[0.0, 100.0]` where `50.0` = straight, `< 50.0` = left, `> 50.0` = right; `speed` in `[0.0, 100.0]` where `0.0` = stop), **Then** the actuator translates the command internally to backend-specific controls without leaking raw protocol units upstream.
3. **Given** a consumer attempts to send out-of-range steering or speed values (e.g., `wheel = -10` or `speed = 150`), **When** the command is validated or dispatched, **Then** values are safely clamped to `[0.0, 100.0]` before reaching the hardware or actuator.

---

### User Story 3 - Low-Latency Physical Car Control with Fail-Safe Watchdog & Battery Indicator (Priority: P1)

During live operation with the physical RC car (`PhysicalCarBackend`), frames are always delivered fresh without stale queue buildup, drive commands are continuously refreshed so the vehicle remains responsive, battery state is continuously categorized as `Full`, `Medium`, or `Empty`, and any frame timeout exceeding 500 ms, connection loss, or unhandled fault triggers an automatic safe stop.

**Why this priority**: Stale frame buffers destabilize real-time control, one-way wireless links require periodic keep-alive commands, and automatic stopping prevents hardware damage or runaway motion during live classroom demos.

**Independent Test**: Can be fully tested by verifying latest-frame replacement under simulated slow consumption, injecting a > 500 ms frame stall or connection drop and confirming repeated neutral-stop command dispatch, checking periodic keep-alive transmissions while active, and advancing/resetting the battery tracker across `Full`, `Medium`, and `Empty` thresholds.

**Acceptance Scenarios**:

1. **Given** incoming camera frames arrive faster than the consumer processes them, **When** the consumer fetches the next frame from `PhysicalCarBackend`, **Then** it receives only the most recent available frame while older unprocessed frames are discarded (zero accumulating buffer lag).
2. **Given** `PhysicalCarBackend` is actively commanding forward motion, **When** no new video frame arrives for more than 500 ms or the video stream disconnects, **Then** the fail-safe watchdog automatically dispatches repeated stop-and-center commands (`speed = 0.0`, `wheel = 50.0`) to withstand dropped packets and surfaces a fault state.
3. **Given** a steady `ControlCommand` is active on `PhysicalCarBackend`, **When** no new command arrives from the caller during the keep-alive interval, **Then** the backend periodically re-sends the active command (~20 times per second) until updated, stopped, or shut down; upon normal exit or unexpected interruption, it sends repeated stop-and-center commands before releasing resources.
4. **Given** the car's reference protocol does not transmit battery telemetry, **When** the backend operates, **Then** it tracks active driving/operating runtime against configurable thresholds to report `Full`, `Medium`, or `Empty`, and supports operator reset when a freshly charged battery is installed.

---

### User Story 4 - Offline Recorded Video Playback Backend (Priority: P2)

An engineer feeds an existing recorded FPV `.mp4` video into the system via `VideoFileBackend` so perception and control algorithms can be developed, debugged, and regression-tested offline without needing the physical car powered on.

**Why this priority**: Offline playback decouples software iteration from physical battery life and track setup, enabling fast validation against course reference footage.

**Independent Test**: Can be fully tested by opening a valid `.mp4` recording (such as the course sample video), reading all frames sequentially until end-of-stream, verifying accurate timestamps/indices/metadata, sending sample `ControlCommand` objects without side effects, and confirming descriptive failure handling on a missing file.

**Acceptance Scenarios**:

1. **Given** a valid recorded `.mp4` FPV video file, **When** `VideoFileBackend` is opened and read sequentially, **Then** it yields `FramePacket` records with sequential 0-based indices, accurate timestamps, and preserves native frame dimensions and FPS metadata until cleanly signaling end-of-stream.
2. **Given** an active control loop sends `ControlCommand` updates to `VideoFileBackend`, **When** each command is applied, **Then** the backend accepts the command safely as a non-actuating sink (with optional last-command inspection) so the identical loop runs unmodified.
3. **Given** a missing, unreadable, or unsupported video path is supplied, **When** `VideoFileBackend` attempts to open it, **Then** it fails cleanly with a clear, actionable error message instead of hanging or silently emitting empty frames.

---

### User Story 5 - Project Foundation Documentation (`README.md` & `docs/SRS.md`) (Priority: P2)

A teammate, course TA, or non-CS user opens the repository and finds an honest, clear `README.md` (mission, scope, quick-start hardware setup and smoke test instructions, architecture overview) and a baseline `docs/SRS.md` (functional/non-functional requirements, hardware/software interfaces, constraints, and explicit exclusions).

**Why this priority**: Clear, honest baseline documentation satisfies course deliverable requirements and ensures anyone on the team can connect to the car and verify Phase 1 without tribal knowledge.

**Independent Test**: Can be fully tested by reviewing `README.md` and `docs/SRS.md` against the actual repository contents to confirm every documented command, interface, protocol detail, and capability accurately matches what exists, with future phases clearly distinguished from implemented functionality.

**Acceptance Scenarios**:

1. **Given** a user with no prior context opens `README.md`, **When** they follow the documented quick-start steps, **Then** they understand the project mission, scope exclusions, high-level architecture, how to join the car's Wi-Fi network, and how to run the hardware smoke test.
2. **Given** a reviewer inspects `docs/SRS.md`, **When** they check requirements and interfaces, **Then** they find structured functional requirements, non-functional requirements (latency, FPS, safety fail-safe, usability), verified hardware protocol parameters, unified domain contracts, and explicit out-of-scope boundaries.

---

### Edge Cases

- **Unreachable car or wrong Wi-Fi network**: Starting `PhysicalCarBackend` or the smoke test when the computer is not joined to the car's Wi-Fi network or the car is powered off MUST fail quickly with clear troubleshooting guidance rather than hanging indefinitely.
- **Transient Wi-Fi interference / video freeze (> 500 ms)**: Brief network stalls or stream drops exceeding 500 ms MUST trigger repeated safe-stop commands (`speed = 0.0`, `wheel = 50.0`) and clearly notify the operator; dropped single control packets during normal operation must be mitigated by periodic keep-alive retransmission.
- **Abrupt operator exit or crash**: Closing the video window, pressing keyboard interrupt, or encountering an unhandled exception while the car is moving MUST still execute cleanup that dispatches repeated stop-and-center commands.
- **Unit-specific hardware calibration**: If the physical RC car has inverted steering direction, slight neutral trim offset, or different motor deadzone/throttle sensitivity, steering polarity, neutral center, and min/max bounds MUST be adjustable in central configuration without editing source code.
- **Battery depletion warning & reset**: Entering the `Empty` battery status MUST display a visible warning to the operator; resetting the battery timer after charging/swapping MUST immediately restore status to `Full` (and clear any stale depletion warning).
- **Video file anomalies**: `VideoFileBackend` encountering a corrupted/unreadable frame or missing/zero FPS metadata in a video container MUST handle it gracefully (report end-of-stream or fall back to a documented default frame timing basis without division-by-zero errors).
- **Sample clip recording errors**: Requesting sample clip capture when the destination output directory does not yet exist MUST create the directory automatically; losing the live stream mid-recording MUST finalize the clip file cleanly without crashing the cleanup stop sequence.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System documentation and hardware adapter MUST capture and reflect the verified reference car interface parameters from `reference/my-car-control`: car-hosted Wi-Fi access point, default IP `172.16.11.1`, control UDP port `23458`, 16-byte fixed control packet (template header with steering at byte offset 9, throttle at byte offset 10, XOR checksum of bytes 9, 10, and 11 at byte offset 14), ~20 Hz command keep-alive rate, live RTSP video stream at `rtsp://172.16.11.1/live/ch00_1` (plus checking whether a lower-resolution secondary sub-stream is exposed for minimal latency), and absence of reverse-channel hardware battery telemetry.
- **FR-002**: System MUST define backend-agnostic domain contracts `FrameSource`, `Actuator`, and composite `CarBackend` so identical driving and testing loops run unmodified across physical hardware, recorded video files, and future simulator backends.
- **FR-003**: All `FrameSource` implementations MUST return standardized `FramePacket` records containing a capture timestamp, a monotonic 0-based frame index, and the color image frame payload (plus clean end-of-stream indication when no further frames exist).
- **FR-004**: All `Actuator` implementations MUST accept canonical `ControlCommand` values where `wheel` is normalized to `[0.0, 100.0]` (`50.0` = straight, `< 50.0` = left, `> 50.0` = right) and `speed` is normalized to `[0.0, 100.0]` (`0.0` = stop, `100.0` = maximum configured forward speed), safely clamping out-of-range values before dispatch.
- **FR-005**: `PhysicalCarBackend` MUST expose a controlled reverse-drive operation strictly for manual hardware smoke-test verification, without extending the canonical autonomous `ControlCommand` `speed` range below `0.0`.
- **FR-006**: `PhysicalCarBackend` MUST acquire incoming camera frames with ultra-low-latency, non-buffered, UDP-preferred live stream settings (with optional selection of a lower-resolution sub-stream when exposed by the camera) inside a continuous dedicated background capture worker using a **Latest-Frame-Only** policy that discards stale frames to prevent buffer bloat.
- **FR-007**: `PhysicalCarBackend` MUST translate canonical commands into configured physical steering and throttle ranges (supporting steering polarity inversion, neutral trim, and gentle throttle limits), compute the packet XOR checksum accurately, and maintain periodic keep-alive packet transmission (~20 Hz) while active.
- **FR-008**: `PhysicalCarBackend` MUST enforce a fail-safe watchdog that automatically dispatches repeated stop-and-center commands (`speed = 0.0`, `wheel = 50.0`) whenever frame acquisition stalls for more than 500 ms, the video stream disconnects, an unhandled exception occurs, Emergency Stop is invoked, or the backend closes.
- **FR-009**: `PhysicalCarBackend` MUST expose a basic battery status indicator reporting one of three discrete states (`Full`, `Medium`, `Empty`) estimated from active operating runtime against configurable thresholds, provide a reset operation when a charged battery is installed, and preserve an extensible contract hook for future hardware battery telemetry.
- **FR-010**: `VideoFileBackend` MUST open local `.mp4` FPV video files, stream sequential `FramePacket` records preserving native resolution and FPS metadata, cleanly signal end-of-stream, raise clear errors for missing/unreadable files, and accept `ControlCommand` updates safely as a non-actuating sink.
- **FR-011**: System MUST store all tunable hardware and backend settings (car IP, control port, RTSP video URL, candidate sub-stream URLs, low-latency stream transport and buffering options, steering min/center/max and polarity inversion, throttle stop/forward/reverse bounds, keep-alive interval, watchdog timeout, battery runtime thresholds, and default sample clip duration/output path) in a single centralized configuration file rather than scattering magic numbers across source code.
- **FR-012**: System MUST provide an interactive Hardware Smoke Test tool (`scripts/hardware_smoke_test.py`) enabling an operator to verify Forward, Backward, Left, Right, neutral/center, and Emergency Stop on the real car while displaying the live FPV feed with overlaid status readouts (current steering/throttle state, live FPS, battery status, and connection/fault status).
- **FR-013**: The interactive Hardware Smoke Test MUST allow probing configured stream URLs/sub-streams to identify the lowest-latency reachable stream, capturing a short raw FPV sample clip (`.mp4`) into the gitignored run output directory, and automatically outputting a camera profiling summary reporting clip file path, measured resolution (width × height), total frames captured, duration, and effective FPS.
- **FR-014**: Repository MUST include an initial `README.md` documenting the project problem statement, Phase 1 capabilities honestly (clearly marking later phases as planned), explicit scope exclusions, high-level architecture overview, Wi-Fi connection guide, and step-by-step quick-start instructions for running the Hardware Smoke Test.
- **FR-015**: Repository MUST include a baseline `docs/SRS.md` documenting Functional Requirements, Non-Functional Requirements — explicitly including **Ultra-Low Latency** across current and upcoming phases (non-buffered UDP-preferred live stream + sub-stream probing, Latest-Frame-Only capture, early downscaling and lightweight workspace conversion in perception, and decoupled low-overhead video transport for the mobile operator UI) and **Track-Color Agnosticism** for Phase 2+ (supporting any high-contrast road/marking color combination such as black/white, pink/black, or white/black via configurable contrast/polarity or fast calibration color sampling without hardcoded color thresholds) — plus Hardware and Software Interfaces, Constraints, and Explicit Exclusions.
- **FR-016**: Phase 1 deliverables MUST strictly exclude Reinforcement Learning, cybersecurity/encryption/authentication, computer vision lane detection, PID autonomous driving, the FPV simulator, and the smartphone operator web application.

### Key Entities

- **FramePacket**: Represents a single captured video frame with monotonic timestamp, sequential 0-based frame index, and color image payload.
- **ControlCommand**: Canonical normalized driving command containing `wheel` (`0.0`–`100.0`, where `50.0` = straight) and `speed` (`0.0`–`100.0`, where `0.0` = stop).
- **FrameSource / Actuator / CarBackend**: Backend-agnostic contracts separating frame intake, motion actuation, lifecycle management, battery reporting, and emergency stop semantics from concrete transport details.
- **PhysicalCarBackend**: Concrete hardware adapter encapsulating live latest-frame capture, 16-byte command encoding with XOR checksum, ~20 Hz keep-alive transmission, > 500 ms fail-safe watchdog, manual reverse smoke-test support, and battery status tracking.
- **VideoFileBackend**: Concrete offline adapter converting recorded `.mp4` FPV files into sequential `FramePacket` records and safely absorbing `ControlCommand` calls.
- **BatteryStatus**: Discrete battery level indicator (`Full`, `Medium`, `Empty`) backed by active operating runtime tracking and configurable thresholds, with a manual reset action and future telemetry hook.
- **CameraProfileReport**: Summary generated from a recorded sample clip detailing output path, measured width × height resolution, total frames written, elapsed duration, and effective FPS.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: An operator connected to the car's Wi-Fi network can complete the entire interactive hardware smoke test (live video check, Forward, Backward, Left, Right, Emergency Stop, battery status display, and sample clip profiling) in under 3 minutes without modifying any source code.
- **SC-002**: During live streaming from the physical car, latest-frame acquisition shows zero progressive backlog lag (delivered frame age remains bounded near one frame interval rather than growing over time) while supporting ≥ 20 FPS throughput when provided by the camera.
- **SC-003**: In 100% of verified fault scenarios (video frame stall exceeding 500 ms, stream disconnection, Emergency Stop trigger, or abrupt exit), the system initiates repeated neutral-stop commands (`speed = 0.0`, `wheel = 50.0`) within 500 ms of fault detection.
- **SC-004**: `VideoFileBackend` processes the complete reference FPV recording (`20260629103348.mp4`, 1920×1080, ~25 FPS, 1505 frames) from start to finish with 100% sequential frame continuity, zero crashes, and clean end-of-stream signaling.
- **SC-005**: A single verification loop written against `CarBackend` runs unmodified when switching between `VideoFileBackend` and `PhysicalCarBackend` solely by changing the backend instance.
- **SC-006**: An honesty audit confirms 100% of features claimed as implemented in `README.md` and `docs/SRS.md` exist and work in the repository, with all verified reference car protocol parameters accurately recorded.

## Assumptions

- The user's physical RC car matches the course reference model documented in `reference/my-car-control` (default IP `172.16.11.1`, UDP control port `23458`, RTSP stream `rtsp://172.16.11.1/live/ch00_1`, 16-byte command packet with XOR checksum). All network addresses, byte-range limits, and polarity settings remain configurable in case the user's specific hardware unit differs slightly.
- Because the reference one-way UDP protocol exposes no battery telemetry, Phase 1 defaults to runtime-based battery estimation (`Full` / `Medium` / `Empty`) with conservative configurable thresholds (e.g., configurable active minutes before transitioning to `Medium` and `Empty`) and a manual reset upon installing a charged battery.
- Canonical autonomous `ControlCommand` restricts `speed` to `[0.0, 100.0]` (forward/stop only) per project constitution; reverse driving is exposed strictly as an explicit manual smoke-test capability.
- Default sample clip recording duration is short (e.g., 5 seconds, or operator-toggled start/stop) and clips are saved under the gitignored `runs/` directory so binary video files are never accidentally committed to version control.
- The reference course video at `reference/my-car-control/video/20260629103348.mp4` (`1920x1080`, ~`25.02 FPS`, `1505` frames) serves as a known baseline fixture for validating `VideoFileBackend` locally, without being committed to the repository (`reference/` is gitignored).
- Computer vision lane detection, PID control, 3-artifact autonomous race recording (`original.mp4`, `overlay.mp4`, `telemetry.csv`), FPV simulator calibration, automated parameter tuning, and the smartphone web UI belong to Phases 2–5 and are intentionally deferred from Phase 1.
