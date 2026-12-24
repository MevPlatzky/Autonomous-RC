# I2SE Ex4: Autonomous FPV RC Car Constitution

## Core Principles

### I. Hexagonal Architecture & Backend Agnosticism (NON-NEGOTIABLE)
The system MUST enforce strict separation of concerns using Ports and Adapters (`CarBackend`, `FrameSource`, and `Actuator` interfaces) so the exact same Perception and Control loop runs unmodified across all three backends: `VideoFileBackend` (recorded FPV videos), `SimulatorBackend` (FPV simulator), and `PhysicalCarBackend` (physical Wi-Fi RC car). All algorithms MUST consume canonical `FramePacket(timestamp, frame_idx, image)` inputs and emit canonical `ControlCommand(wheel, speed)` outputs, where `wheel` is normalized to `[0.0, 100.0]` (`50.0` = straight, `< 50.0` = left, `> 50.0` = right) and `speed` is normalized to `[0.0, 100.0]`. Concrete backend adapters MUST encapsulate all hardware- and simulator-specific protocol mapping and scaling.
*Rationale:* Decoupling core driving logic from I/O enables fast offline Computer Vision validation, automated simulation tuning, and clean Sim-to-Real transfer without branching or rewriting the controller.

### II. Deterministic Vision, Track-Color Agnosticism & Closed-Loop Control
Autonomous driving MUST use a deterministic, interpretable Computer Vision (OpenCV) and Closed-Loop Control (discrete PID steering with anti-windup and curvature-adaptive speed scheduling) pipeline, paired with automated parameter optimization in simulation. Reinforcement Learning (RL / Deep RL) MUST NOT be introduced in the MVP. Track geometry, turn sequences, and road/marking colors MUST NEVER be hardcoded or memorized. Perception MUST be **Track-Color Agnostic** — supporting any high-contrast track/line color combination (e.g., black road with white dashes, pink road with black markings, white floor with black tape) via configurable contrast/polarity modes or fast color-sampling calibration (`config.yaml` / Web UI), with zero hardcoded color thresholds in source code. Incoming frames MUST be downscaled early and converted rapidly into a lightweight working color/contrast space at pipeline entry, handling inter-dash gaps (via spatial fitting and temporal smoothing), indoor floor glare, and varying lighting.
*Rationale:* Deterministic CV + PID runs reliably on CPU, remains transparent to debug before live demos, generalizes to unseen track layouts and colors on race day, and aligns directly with course instructor guidance.

### III. Ultra-Low Latency, Real-Time Discipline & Safety-First Fail-Safe (NON-NEGOTIABLE)
The perception and control loop MUST target >= 20-30 FPS on CPU with minimal end-to-end latency. Live RTSP ingestion in `PhysicalCarBackend` MUST configure OpenCV/FFmpeg low-latency options (`rtsp_transport=udp` preference, `nobuffer`, `low_delay`, `CAP_PROP_BUFFERSIZE=1`), probe/support a lower-resolution RTSP sub-stream when exposed by the camera firmware, and run a continuous **Latest-Frame-Only** background capture thread that discards stale frames to prevent Buffer Bloat. Downstream perception MUST perform early downscaling and lightweight workspace conversions. The control loop MUST NEVER block on disk I/O (video encoding or CSV flushing must be offloaded to background worker threads) or UI streaming: the smartphone Web UI MUST use low-overhead transport (**Binary WebSocket or FPS-capped MJPEG**) completely decoupled from the driving loop so viewing never introduces steering latency. Any unhandled exception, lost video frame timeout (> 500 ms), connection drop, or user Emergency Stop trigger MUST immediately dispatch `speed=0, wheel=50` to the physical car.
*Rationale:* End-to-end latency and buffer bloat destabilize closed-loop steering at race speeds, while deterministic fail-safes protect hardware and people during live runs.

### IV. Single-Source Configuration & Empirical Iteration
All tunable hardware, latency, perception, and control parameters (RTSP low-latency/transport flags, candidate sub-stream URLs, downscale target dimensions, track contrast/polarity and color-calibration settings, ROI geometry, temporal smoothing weights, lookahead distance, PID gains `Kp`/`Ki`/`Kd`, and speed-scheduling bounds) MUST be stored in a single `config.yaml` file and MUST NEVER be scattered as undocumented magic numbers across source code. Automated parameter optimization MUST run reproducibly in simulation and export the best verified `config.yaml`.
*Rationale:* Centralizing tunable knobs enables rapid empirical calibration across recorded videos, simulation, arbitrary track colors, and changing classroom lighting without risky code modifications.

### V. Mandatory Three-Artifact Race Recording & Visual Observability
Every race run (simulator or physical car) MUST automatically save a timestamped run directory containing all three synchronized artifacts at the original video frame rate:
- `original.mp4` — raw unmodified FPV video.
- `overlay.mp4` — annotated video rendering the detected lane center line prominently in yellow, lookahead target point, car reference center, lateral error vector, FPS, and HUD readouts/gauges for `Wheel (%)` and `Speed (%)`.
- `telemetry.csv` — exact header `time,frame,wheel,speed` with one row per video frame.
*Rationale:* Synchronized raw video, annotated visual telemetry, and frame-accurate CSV logs are mandatory course deliverables and indispensable for diagnosing oscillations, off-track events, and Sim-to-Real discrepancies.

### VI. Scope Discipline, KISS Usability & Honest Documentation
Development MUST prioritize a demonstrable, live-demo-ready MVP achieving >= 1 full lap in under 60 seconds with zero lane exits (and maximizing laps completed in 60 seconds) with zero human-in-the-loop during the race. Strictly out-of-scope features MUST NOT be built in the MVP: cybersecurity/encryption/auth (TLS, tokens, packet encryption), YOLO object detection, optical flow speed estimation, SLAM/track mapping, multi-car overtaking, top-down webcam tracking, or external traffic-light integrations (clean architectural hooks MAY be preserved for future extensions). The smartphone operator Web UI MUST follow KISS principles so a non-CS user can operate it effortlessly. All code, comments, commit messages, and deliverable documentation MUST be written in clean English and MUST honestly document only what actually exists and works in the repository.
*Rationale:* Disciplined scope prevents deadline risk, while simple controls and honest documentation guarantee a reliable live demonstration and accurate grading artifacts.

## Technical Constraints & Mandatory Deliverables

- **Reference & Hardware Reconnaissance**: Hardware protocol, video stream parameters (including UDP low-latency RTSP transport and whether a lower-resolution RTSP sub-stream exists), control value ranges, deadzones, and battery telemetry capabilities MUST be verified against `reference/my-car-control` (ignored via `.gitignore`) and the physical Wi-Fi FPV RC car before finalizing hardware drivers or simulator calibration.
- **Performance & Race Targets**: >= 20-30 FPS real-time CPU processing; frame-loss fail-safe <= 500 ms; pass criterion >= 1 full lap in < 60 seconds with 0 off-track violations; competition goal is maximizing completed laps in 60 seconds inside the lane.
- **Required Documentation Deliverables**: `README.md`, `docs/SRS.md`, `docs/simulator_review.md`, `docs/training_and_benchmark.md`, and `docs/testing_strategy.md`.
- **Required Functional Deliverables**:
  1. Hardware Smoke Test (`scripts/hardware_smoke_test.py`) verifying Forward, Backward, Left, Right, Emergency Stop, FPV frame capture, and Battery status (`Full` / `Medium` / `Empty`).
  2. Real-Time Video Overlay Tool producing annotated video and synchronized telemetry CSV from any FPV video.
  3. Calibrated FPV Simulator visually and dynamically aligned with the physical RC car camera POV, driven via `SimulatorBackend`.
  4. Automated Tuner & Benchmark Runner optimizing `config.yaml` and reporting lap time, laps/minute, off-track count, mean/max lateral error, and processing latency/FPS.
  5. Synchronized 3-Artifact Race Recorder (`original.mp4`, `overlay.mp4`, `telemetry.csv`).
  6. KISS Smartphone Web App (FastAPI/Flask) with decoupled low-overhead live video (**Binary WebSocket or FPS-capped MJPEG**, toggleable Raw/Overlay), quick track contrast/polarity or color-sampling calibration controls, prominent START AUTONOMOUS / EMERGENCY STOP controls, mode selector (Autonomous / Manual Test / Video Replay), live `Wheel %` / `Speed %` / FPS / Battery readouts, and recording toggle.

## Development Workflow & Quality Gates

- **Spec-Driven Contracts vs. Empirical Tuning**: Architectural boundaries, interfaces, recording schemas, Web API endpoints, and QA plans MUST be specified first via Spec Kit / `docs/SRS.md` before implementation. OpenCV thresholds, ROI geometry, dashed-line tracking, and PID gains SHOULD be tuned through fast empirical iteration in `config.yaml`.
- **Ordered Delivery Phases**: Work MUST progress cleanly through Phase 0 (Recon & Setup) -> Phase 1 (Hardware Sanity & Camera Profiling) -> Phase 2 (CV + Overlay + PID on Real Videos) -> Phase 3 (Simulator Review & Build) -> Phase 4 (Tuning, Benchmark & Testing Suite) -> Phase 5 (Physical Car Integration + Mobile Web App) -> Phase 6 (Polish & Demo Readiness).
- **Mandatory Four-Layer Testing Gates**:
  1. *Hardware Smoke Test*: Explicitly validates Forward, Backward, Left, Right, Emergency Stop, camera stream, and battery indicator.
  2. *Unit Tests*: Validates PID math/anti-windup, command normalization, synthetic dashed-road centerline estimation, and `telemetry.csv` schema compliance.
  3. *Video Regression Tests*: Runs the pipeline on real FPV videos and verifies valid overlays and bounded steering stability.
  4. *Simulation Benchmark Tests*: Automated lap completion test asserting >= 1 lap in < 60 seconds and 0 off-track violations.

## Governance

This constitution supersedes ad-hoc practices for all specifications, plans, tasks, and code in this repository. Every specification, implementation plan, and review MUST verify compliance with these principles and explicitly justify any complexity or exception.

- **Amendment Procedure**: Modifying this constitution requires updating `.specify/memory/constitution.md`, recording a Sync Impact summary of changes, incrementing the version number, and reconciling affected specs or plans.
- **Versioning Policy**: Semantic versioning (`MAJOR.MINOR.PATCH`) applies:
  - `MAJOR`: Backward-incompatible principle removals, redefinitions, or core contract breaks.
  - `MINOR`: New principle/section additions or materially expanded mandatory guidance.
  - `PATCH`: Clarifications, wording refinements, or typo fixes.
- **Runtime Development Guidance**: Use `AGENTS.md` for collaboration, mentoring, and language conventions (Hebrew conversational guidance explaining physical/control parameters, with clean English for all code, comments, commits, and repository documentation).

**Version**: 1.1.0 | **Ratified**: 2026-12-24 | **Last Amended**: 2026-12-24
