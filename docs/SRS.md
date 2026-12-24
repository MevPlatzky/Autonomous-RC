# Software Requirements Specification (SRS) — I2SE Ex4: Autonomous FPV RC Car

**Version**: 1.0 (Phase 1 Baseline, aligned with Constitution `v1.1.0`)  
**Date**: 2026-12-24  
**Status**: Active Baseline

---

## 1. Introduction & Scope

### 1.1 Purpose
This document specifies the software requirements, non-functional constraints, hardware/software interfaces, and verification boundaries for the **Autonomous FPV RC Car ("The Amazing Race")** framework.

### 1.2 System Goal
Given a live FPV video stream from a mini Wi-Fi RC car, autonomously compute normalized steering (`wheel`) and throttle (`speed`) commands in real time with **zero human-in-the-loop** during the race:
- **Pass threshold**: Complete at least **1 full lap in under 60 seconds** without leaving the lane.
- **Competition goal**: Maximize laps completed in 60 seconds while staying inside the lane.

### 1.3 Explicit Exclusions (Out of Scope for MVP)
- No Reinforcement Learning (RL / Deep RL).
- No cybersecurity, TLS, authentication, or packet encryption (course toy/game scope).
- No YOLO object detection, Optical Flow speed estimation, SLAM/track mapping, multi-car overtaking, top-down webcam tracking, or external traffic-light integration.

---

## 2. Functional Requirements

### 2.1 Phase 1 — Foundation & Hardware Smoke Test (Implemented)
- **FR-001 (Hardware Protocol Recon)**: Capture verified `reference/my-car-control` parameters (`172.16.11.1`, UDP `23458`, 16-byte packet with XOR checksum, ~20 Hz heartbeat, RTSP `rtsp://172.16.11.1/live/ch00_1`, sub-stream probing, no hardware battery telemetry).
- **FR-002 (Unified Contracts)**: Expose backend-agnostic `FrameSource`, `Actuator`, and `CarBackend` interfaces (`src/autonomous_rc/core/interfaces.py`).
- **FR-003 (Canonical Frame Packet)**: Output `FramePacket(timestamp, frame_idx, image)` from all frame sources.
- **FR-004 (Canonical Control Command)**: Accept `ControlCommand(wheel, speed)` normalized to `[0.0, 100.0]` (`wheel=50.0` straight, `<50.0` left, `>50.0` right; `speed=0.0` stop) with safe clamping and non-finite rejection.
- **FR-005 (Smoke-Test Reverse)**: Provide `PhysicalCarBackend.send_reverse_smoke_test()` strictly for manual hardware verification without lowering autonomous `ControlCommand.speed` below `0.0`.
- **FR-006 (Ultra-Low-Latency Capture)**: Configure OpenCV/FFmpeg RTSP low-latency flags, support optional sub-stream selection, and run a continuous **Latest-Frame-Only** background thread discarding stale frames.
- **FR-007 (Protocol Encoding & Keep-Alive)**: Isolate UDP packet encoding, steering/throttle polarity inversion, XOR checksum, and ~20 Hz keep-alive inside `src/autonomous_rc/hardware/protocol.py`.
- **FR-008 (Fail-Safe Watchdog)**: Automatically dispatch a repeated neutral-stop burst (`speed=0.0`, `wheel=50.0`) on >500 ms frame stall, stream disconnect, Emergency Stop, unhandled exception, or close.
- **FR-009 (Battery Status Indicator)**: Report discrete `Full` / `Medium` / `Empty` states using configurable active-runtime thresholds with reset support and a `telemetry_provider` hook.
- **FR-010 (Offline Video Playback)**: Implement `VideoFileBackend` for sequential `.mp4` playback with `fallback_fps`, clean `None` EOF, descriptive missing-file errors, and non-actuating command handling.
- **FR-011 (Single-Source Config)**: Centralize all tunable parameters in `config.yaml`, validated on load by `src/autonomous_rc/config.py`.
- **FR-012 (Interactive Smoke Test)**: Provide `scripts/hardware_smoke_test.py` testing Forward, Backward, Left, Right, neutral/center, Emergency Stop, re-arm, live FPV HUD, and battery reset.
- **FR-013 (Sub-Stream Probing & Clip Profiling)**: Support `--probe-streams` and raw `mp4v` sample clip recording under `runs/smoke_test_<timestamp>/sample.mp4` printing `CameraProfileReport` (resolution, frames, duration, effective FPS).
- **FR-014 / FR-015 (Honest Baseline Docs)**: Maintain `README.md` and `docs/SRS.md` documenting only verified capabilities as implemented and clearly marking future phases as planned.

### 2.2 Planned Functional Requirements (Phases 2–5 — Not Yet Implemented)
- **FR-101 (Phase 2 — Perception & Control)**: Deterministic OpenCV lane/centerline detection (handling dashed-line gaps via spatial fit + temporal smoothing), discrete PID steering with anti-windup, curvature-adaptive speed scheduling, and yellow centerline HUD overlay.
- **FR-102 (Phase 2 — Mandatory 3-Artifact Race Recorder)**: Non-blocking background writer producing `original.mp4`, `overlay.mp4`, and `telemetry.csv` (`time,frame,wheel,speed`) per run.
- **FR-103 (Phase 3 — FPV Simulator)**: Camera-calibrated FPV simulator connected through `SimulatorBackend`.
- **FR-104 (Phase 4 — Automated Tuner & Benchmarks)**: Deterministic parameter optimization in simulation exporting best `config.yaml`.
- **FR-105 (Phase 5 — KISS Smartphone Web App)**: Mobile UI with Start/Emergency Stop, mode selector, live `Wheel %` / `Speed %` / FPS / Battery readouts, Raw/Overlay toggle, quick track calibration controls, and recording toggle.

---

## 3. Non-Functional Requirements

### 3.1 Ultra-Low Latency & Real-Time Performance (CRITICAL)
- **NFR-001 (RTSP Transport & Buffering — Phase 1 Implemented)**: Live RTSP ingestion MUST pass `OPENCV_FFMPEG_CAPTURE_OPTIONS` defaulting to `rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0` (TCP fallback configurable via `car.rtsp_transport`) and `CAP_PROP_BUFFERSIZE = 1`, with `--probe-streams` checking lower-resolution RTSP sub-streams.
- **NFR-002 (Latest-Frame-Only — Phase 1 Implemented)**: Capture MUST run on a dedicated daemon thread overwriting a single latest-frame slot so stale frames are dropped immediately and **Buffer Bloat** cannot accumulate.
- **NFR-003 (Early Downscaling & Lightweight Workspace — Phase 2 Planned)**: Perception MUST downscale incoming high-resolution frames immediately at pipeline entry and convert rapidly into a lightweight color/contrast working space before ROI cropping and segmentation. Target CPU throughput: **>= 20–30 FPS**.
- **NFR-004 (Non-Blocking I/O — Phase 2+ Planned)**: Disk I/O (video encoding, CSV flushing) MUST run on background worker threads and never block steering control.
- **NFR-005 (Decoupled Low-Overhead Web UI Video — Phase 5 Planned)**: The smartphone operator UI MUST stream video over **Binary WebSocket or FPS-capped MJPEG** completely decoupled from the control loop so UI viewing adds zero steering latency.

### 3.2 Track-Color Agnosticism (CRITICAL — Phase 2+ Planned)
- **NFR-006 (No Hardcoded Track Colors)**: Track layout, turn sequences, and road/marking colors MUST NEVER be hardcoded in source code. While black asphalt with a dashed white center line is the course baseline, perception MUST adapt to any high-contrast color pair (e.g., black/white, pink/black, white/black).
- **NFR-007 (Configurable Contrast / Calibration)**: Segmentation MUST rely on configurable contrast/polarity modes or fast color-sampling calibration stored in `config.yaml` and adjustable from the operator Web UI for rapid classroom setup.

### 3.3 Safety & Reliability
- **NFR-008 (Fail-Safe Timeout <= 500 ms)**: Frame stalls > 500 ms, stream disconnects, Emergency Stop, unhandled exceptions, or backend closure MUST dispatch repeated neutral-stop packets (`speed=0.0`, `wheel=50.0`).
- **NFR-009 (KISS Usability)**: All tuning lives in a single `config.yaml`; operators can run hardware checks and calibrate polarity without modifying code.

---

## 4. Hardware & Software Interfaces

### 4.1 Verified Hardware Protocol (Reference RC Car)
| Item | Value |
|------|-------|
| IP / UDP Control Port | `172.16.11.1` / `23458` |
| RTSP Stream Default | `rtsp://172.16.11.1/live/ch00_1` |
| Packet Length | Fixed 16 bytes (`ca 47 d5 00 00 00 00 00 66 ST TH 80 00 00 CS 99`) |
| Steering Byte (`offset 9`) | `0..255`, `center_byte = 128` (`0x80`), separate `left_max_offset` / `right_max_offset` (default `64` / `64`) |
| Throttle Byte (`offset 10`) | `0..255`, `0x80` (128) = stop, default gentle fwd `134..138`, rev test `118` |
| XOR Checksum (`offset 14`) | `packet[9] ^ packet[10] ^ packet[11]` |
| Keep-Alive / Stop Burst | `50 ms` (~20 Hz) / 10x neutral-stop packets spaced `50 ms` apart |
| Hardware Battery Telemetry | None (one-way UDP); runtime estimation (`Full` / `Medium` / `Empty`) with telemetry hook |

### 4.2 Unified Software Contracts
See `specs/001-foundation-smoke-test/contracts/backend-contracts.md` and `src/autonomous_rc/core/`.

### 4.3 Empirically Verified Hardware Findings (Phase 1 Smoke Test)
Recorded on the project's physical Wi-Fi FPV RC car on 2026-12-24; guides Phase 2 (CV/PID) and Phase 3 (FPV Simulator):

- **Available RTSP Stream**: Only `rtsp://172.16.11.1/live/ch00_1` is exposed. Candidate sub-streams `ch00_0` and `ch01_1` both return `454 Session Not Found`. Keep `car.rtsp_url` set to `ch00_1`.
- **Resolution & Effective Frame Rate**: Native resolution is **`1280 x 720`**. Sustained effective recording rate is **~25.3 FPS** (`127` frames in `5.02 s`, `runs/smoke_test_20261224_172830/sample.mp4`), compared to ~`39.1–39.6 FPS` reported during short initial `--probe-streams` bursts / SDP negotiation. Phase 2 timing assumptions and Phase 3 simulator frame pacing MUST target ~25 FPS.
- **Control Polarity & Safety**: Default `steering.invert: false` and `throttle.invert: false` match physical `W`/`S` and `A`/`D` motion. Emergency Stop (`X`) and Re-arm (`E`) were verified working on hardware.
- **Asymmetric Steering Geometry**: At neutral (`center_byte = 128`), the car tracks straight, but physical right turns are noticeably sharper than left turns. `config.yaml` and `UdpCommandClient.map_steering()` expose separate `steering.left_max_offset` and `steering.right_max_offset` limits so right deflection can be tuned independently without shifting neutral.
- **Battery Capacity**: Physical battery is **LiPo 3.7V 100mAh (0.37Wh)** — modest capacity under simultaneous Wi-Fi video streaming and motor load. Default runtime thresholds (`battery.full_until_minutes` / `medium_until_minutes`) should be empirically recalibrated after timing a real discharge.
- **RTSP-over-UDP Stability & Packet Loss Risk (CRITICAL)**: During a second capture (`runs/smoke_test_20261224_172855/sample.mp4`), severe RTP packet loss (`RTP: PT=60: bad cseq`, H.264 decode errors `cbp too large` / `error while decoding MB`) stalled video delivery to `2` frames in `7.53 s` (`0.27 FPS`). Mitigations required across phases:
  1. Keep the `>500 ms` fail-safe watchdog active so stream freezes immediately stop the car.
  2. Benchmark `car.rtsp_transport: "tcp"` vs. `"udp"` in `config.yaml` before Phase 5 autonomous runs to quantify the latency-vs-stability trade-off on the actual classroom Wi-Fi environment.
  3. Add clear structured logging for stream drops, decode stalls, and recovery events in Phase 2+ / Phase 5.
- **Camera Geometry & Optical Analysis (`runs/smoke_test_20261224_172830/sample.mp4`)**:
  - *Pitch & ROI*: Low camera mount with near-horizontal pitch; usable road/surface occupies roughly the **lower 40–45%** of the frame while the upper 55–60% is background clutter (informs Phase 2 ROI crop and Phase 3 simulator camera pitch).
  - *Lens Distortion*: Noticeable wide-angle barrel distortion (wide horizontal FOV helps spot upcoming turns early; straight edges curve slightly near frame borders).
  - *Exposure & Sharpness*: Well-exposed indoor luminance (`mean=102.7/255`, `std=44.9`, `dark<25=5.9%`, `clipped>235=0.7%`, `Laplacian var=969.7`) with mild specular sheen on smooth surfaces.
  - *Suspected Horizontal Mirroring (VERIFY BEFORE PHASE 2)*: Text and laptop UI elements visible in the sample clip appear horizontally flipped (left-to-right mirrored). Verify physically with a quick left/right hand check on the live feed; if confirmed, add a configurable `camera.flip_horizontal` option in Phase 2 so CV lateral error signs match real steering directions.

---

## 5. Constraints, Assumptions & Verification Strategy

- **Runtime**: Python `>= 3.10` (verified on Python `3.13.5`), Windows PowerShell / cross-platform CPU.
- **Dependencies**: `opencv-python`, `numpy`, `PyYAML`, `pytest`.
- **Four-Layer QA Gates**:
  1. *Hardware Smoke Test* (`scripts/hardware_smoke_test.py`) — Forward, Backward, Left, Right, E-stop, live FPV, battery status, clip profiling.
  2. *Unit Tests* (`tests/unit/`) — Offline verification using `MockUdpTransport`, `FakeVideoCapture`, and `FakeClock`.
  3. *Video Integration / Regression Tests* (`tests/integration/`) — Real FPV `.mp4` playback (Phase 1) and overlay/steering stability (Phase 2).
  4. *Simulation Benchmark Tests* (Phase 3–4) — Automated lap completion (`>= 1` lap in `< 60 s`, `0` off-track violations).
