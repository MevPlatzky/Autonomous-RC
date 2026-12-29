# Software Requirements Specification (SRS): Autonomous FPV RC Car

**Version**: 1.4 (simulator, tuning, web page and real-car driving implemented)  
**Date**: 2026-12-29  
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
- No YOLO object detection, multi-car overtaking, top-down webcam tracking, or external traffic-light integration. (The motion measured from the picture serves only the drawn track map and the lap counter, not the driving.)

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
- **FR-008 (Fail-Safe Watchdog)**: Automatically dispatch a repeated neutral-stop burst (`speed=0.0`, `wheel=50.0`) on a frame or link stall longer than `safety.stall_hold_s` (0.3 s), Emergency Stop, unhandled exception, or close.
- **FR-009 (Battery Status Indicator)**: Report discrete `Full` / `Medium` / `Empty` states using configurable active-runtime thresholds with reset support and a `telemetry_provider` hook.
- **FR-010 (Offline Video Playback)**: Implement `VideoFileBackend` for sequential `.mp4` playback with `fallback_fps`, clean `None` EOF, descriptive missing-file errors, and non-actuating command handling.
- **FR-011 (Single-Source Config)**: Centralize all tunable parameters in one YAML file per driving version (`configs/config.yaml`, `configs/config.live_v*.yaml`), validated on load by `src/autonomous_rc/config.py`.
- **FR-012 (Interactive Smoke Test)**: Provide `scripts/hardware_smoke_test.py` testing Forward, Backward, Left, Right, neutral/center, Emergency Stop, re-arm, live FPV HUD, and battery reset.
- **FR-013 (Sub-Stream Probing & Clip Profiling)**: Support `--probe-streams` and raw `mp4v` sample clip recording under `runs/smoke_test_<timestamp>/sample.mp4` printing `CameraProfileReport` (resolution, frames, duration, effective FPS).
- **FR-014 / FR-015 (Honest Baseline Docs)**: Maintain `README.md` and `docs/SRS.md` documenting only verified capabilities as implemented and clearly naming what is not yet verified.

### 2.2 Phase 2 — CV Perception, PID Controller, Overlay & Race Recorder (Implemented)
- **FR-101 (Phase 2 — Perception & Control — Implemented)**: Deterministic OpenCV track-color-agnostic dashed centerline detection (`src/autonomous_rc/perception/lane_detector.py`, named profiles in `configs/config.yaml` + color sampling), discrete PID steering with real clamped `dt` and anti-windup + tight-turn adaptive speed scheduling (`src/autonomous_rc/control/pid_controller.py`), full-resolution yellow centerline HUD overlay (`src/autonomous_rc/perception/overlay.py`), and `throttle.min_effective_byte`/`max_effective_byte` deadzone calibration (`src/autonomous_rc/hardware/protocol.py`).
- **FR-102 (Phase 2 — Mandatory 3-Artifact Race Recorder — Implemented)**: Dual-mode background-threaded `RaceRecorder` (`src/autonomous_rc/recording/race_recorder.py`: `offline_lossless` with 1:1 count parity and `live_drop_oldest` non-blocking) producing `original.mp4`, `overlay.mp4`, and `telemetry.csv` (`time,frame,wheel,speed`), plus CLI runner `scripts/run_video_pipeline.py`.

### 2.3 Phases 3–5 — Simulator, Tuning, Web Page and Real-Car Driving (Implemented)
- **FR-103 (FPV Simulator)**: Camera-calibrated FPV simulator (`src/autonomous_rc/simulation/`) connected through `SimulatorBackend`. It drives on photos of the four real boards and gives the algorithm only the picture; position, laps and exits go to the report. The photos are in `tracks/`.
- **FR-104 (Automated Tuner & Benchmarks)**: Repeatable parameter search in simulation (`scripts/tune_simulator.py`) writing the best values to a new config file, and a 60 s benchmark (`scripts/run_simulator.py`) reporting laps, lap times, exits, distance from the lane centre and latency. See `docs/training_and_benchmark.md`.
- **FR-105 (KISS Smartphone Web App)**: Web page for PC and phone (`scripts/run_web.py`) with START, ESTOP, choice of simulator, real car or recordings, live wheel and speed, FPS and battery estimate in the advanced panel, a switch between the plain picture and the picture with marks, speed limit, driving version, and recording on or off. *Deviations:* the board colour is detected automatically, so there are no calibration controls; manual driving is available only in `scripts/hardware_smoke_test.py`.
- **FR-106 (Autonomous Real-Car Driving)**: Drive the real car with the same detector and controller as in the simulator, from the web page or `scripts/run_live.py`. Every session starts paused; the car pauses when the lane is lost.
- **FR-107 (Laps)**: Count laps and lap times. The simulator uses its own position; on the real car the camera recognises the starting place after a full turn (`src/autonomous_rc/mapping/lap_counter.py`), with a manual `LAP` button as backup. *Status:* used in live drives; compared with films from above, the lap times agree within about 0.3 s.
- **FR-108 (Track Map)**: Learn the track in the first lap and draw a mini-map. By default the map never influences the driving.
- **FR-109 (Run Analysis)**: `scripts/analyze_run.py` reports stalls, lost lanes, zigzag and the critical moments of a recorded run.

---

## 3. Non-Functional Requirements

### 3.1 Ultra-Low Latency & Real-Time Performance (CRITICAL)
- **NFR-001 (RTSP Transport & Buffering — Phase 1 Implemented)**: Live RTSP ingestion MUST pass `OPENCV_FFMPEG_CAPTURE_OPTIONS` defaulting to `rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0` (TCP fallback configurable via `car.rtsp_transport`) and `CAP_PROP_BUFFERSIZE = 1`, with `--probe-streams` checking lower-resolution RTSP sub-streams.
- **NFR-002 (Latest-Frame-Only — Phase 1 Implemented)**: Capture MUST run on a dedicated daemon thread overwriting a single latest-frame slot so stale frames are dropped immediately and **Buffer Bloat** cannot accumulate.
- **NFR-003 (Early Downscaling & Lightweight Workspace — Phase 2 Implemented)**: Perception downscales incoming high-resolution frames immediately (`working_width = 360` px) before ROI cropping and segmentation, sustaining **~40–160 FPS** on CPU across `848×478`, `1280×720`, and `1920×1080` footage (exceeding the 20–30 FPS target).
- **NFR-004 (Non-Blocking I/O — Phase 2 Implemented)**: `RaceRecorder` offloads MP4 video encoding and CSV flushing to a dedicated background writer thread (`offline_lossless` and `live_drop_oldest` modes).
- **NFR-005 (Decoupled Low-Overhead Web UI Video — Implemented)**: The smartphone operator UI MUST stream video over **Binary WebSocket or FPS-capped MJPEG** completely decoupled from the control loop so UI viewing adds zero steering latency. The page receives JPEG pictures with their lane marks over HTTP, at most 30 per second, encoded in a separate thread; the browser draws the marks.

### 3.2 Track-Color Agnosticism (CRITICAL — Implemented)
- **NFR-006 (No Hardcoded Track Colors)**: Track layout, turn sequences, and road/marking colors MUST NEVER be hardcoded in source code. While black asphalt with a dashed white center line is the course baseline, perception MUST adapt to any high-contrast color pair (e.g., black/white, pink/black, white/black).
- **NFR-007 (Configurable Contrast / Calibration)**: Segmentation MUST rely on configurable contrast/polarity modes or fast color-sampling calibration stored in the config file. The surface (light or dark) is detected automatically while driving, so nothing has to be set up in the classroom.

### 3.3 Safety & Reliability
- **NFR-008 (Fail-Safe Timeout <= 500 ms)**: A stall of video or commands longer than 0.3 s puts the car in neutral (`WAITING`) and driving resumes by itself when fresh pictures return; silence longer than `safety.stall_fault_s` (3.5 s) latches a fault that needs a manual reconnect. Stalls, Emergency Stop, unhandled exceptions, or backend closure MUST dispatch repeated neutral-stop packets (`speed=0.0`, `wheel=50.0`).
- **NFR-009 (KISS Usability)**: All tuning of a driving version lives in a single YAML file; operators can run hardware checks and calibrate polarity without modifying code.

---

## 4. Hardware & Software Interfaces

### 4.1 Verified Hardware Protocol (Reference RC Car)
| Item | Value |
|------|-------|
| IP / UDP Control Port | `172.16.11.1` / `23458` |
| RTSP Stream Default | `rtsp://172.16.11.1/live/ch00_1` |
| Packet Length | Fixed 16 bytes (`ca 47 d5 00 00 00 00 00 66 ST TH 80 00 00 CS 99`) |
| Steering Byte (`offset 9`) | `0..255`; the car drives straight at `center_byte = 113`, left stop `-60`, right stop `+85` (measured) |
| Throttle Byte (`offset 10`) | `0..255`, `0x80` (128) = stop; hardware test showed very slow motion at `0x8A` (138, ~8%); `min_effective_byte = 138` is the lowest used byte; upper limit 155 or 175, depending on the driving version |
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
- **Asymmetric Steering Geometry**: The first test found the car straight at byte 128; later calibration on the floor corrected this to **113**. Right turns are noticeably sharper than left turns: radius about 10 cm against 15-16 cm at full lock, measured on films of runs on 27 December 2026. `configs/config.yaml` and `UdpCommandClient.map_steering()` expose separate `steering.left_max_offset` and `steering.right_max_offset` limits so right deflection can be tuned independently without shifting neutral.
- **Battery Capacity**: Physical battery is **LiPo 3.7V 100mAh (0.37Wh)** — modest capacity under simultaneous Wi-Fi video streaming and motor load. Default runtime thresholds (`battery.full_until_minutes` / `medium_until_minutes`) are **provisional unmeasured estimates** until a real discharge cycle is timed empirically.
- **Throttle Deadzone & Safe Speed Cap**: During hardware testing, byte `0x8A` (`138`, ~8% above neutral `128`) moved the car very slowly. Phase 2 adds configurable throttle deadzone (`min_effective_byte`) and a bounded safe effective upper throttle limit in `configs/config.yaml` so normalized autonomous `speed` in `(0, 100]` yields smooth, controllable motion while `speed = 0.0` always maps strictly to `stop_byte` (`128`).
- **RTSP-over-UDP Stability & Packet Loss Risk (CRITICAL)**: During a second capture (`runs/smoke_test_20261224_172855/sample.mp4`), severe RTP packet loss (`RTP: PT=60: bad cseq`, H.264 decode errors `cbp too large` / `error while decoding MB`) stalled video delivery to `2` frames in `7.53 s` (`0.27 FPS`). Mitigations required across phases:
  1. Keep the two-step stall handling active: neutral after 0.3 s, latched fault after 3.5 s.
  2. Benchmark `car.rtsp_transport: "tcp"` vs. `"udp"` in `configs/config.yaml` before Phase 5 autonomous runs to quantify the latency-vs-stability trade-off on the actual classroom Wi-Fi environment.
  3. Add clear structured logging for stream drops, decode stalls, and recovery events in Phase 2+ / Phase 5.
- **Camera Geometry & Optical Analysis (`runs/smoke_test_20261224_172830/sample.mp4`)**:
  - *Pitch & ROI*: Low camera mount with near-horizontal pitch; usable road/surface occupies roughly the **lower 40–45%** of the frame while the upper 55–60% is background clutter (informs Phase 2 ROI crop and Phase 3 simulator camera pitch).
  - *Lens Distortion*: Noticeable wide-angle barrel distortion (wide horizontal FOV helps spot upcoming turns early; straight edges curve slightly near frame borders).
  - *Exposure & Sharpness*: Well-exposed indoor luminance (`mean=102.7/255`, `std=44.9`, `dark<25=5.9%`, `clipped>235=0.7%`, `Laplacian var=969.7`) with mild specular sheen on smooth surfaces.
  - *Image Orientation (Verified — No Horizontal Mirroring)*: Direct playback of `runs/smoke_test_20261224_172830/sample.mp4` in VLC confirmed there is **no** horizontal mirroring (the earlier visual confusion came solely from an oblique laptop screen angle and glare). Frames MUST NOT be horizontally flipped (`flip_horizontal` is not needed).

### 4.4 Scanned Reference Track & Media Baseline (Phase 2 & Phase 3 Input)
Verified media inspected under `reference/images/`, `reference/videos/`, and `runs/` on 2026-12-24:

- **Track Type B — Small 70 × 100 cm White Poster Board [PRIMARY FOCUS]** (`4.mp4`–`8.mp4` at `848×478`, `~25 FPS`, `24–60 s`; **`dolev1.mp4`** at `848×478`, `20.00 FPS`, `1387` frames / `69.3 s`, `Black-Hat p98=84.0`; overhead reference in `reference/images/2.jpeg`, `7.jpeg`, `TPP_view.mp4`): Tight `70 × 100 cm` layout with short straights and sharp hairpin/S-turns; white road with solid black lane edges and hand-drawn dashed black centerline (`dark_on_light`); dark/grey floor outside the poster edge enters the lower ROI in tight turns.
- **Track Type C — Small 70 × 100 cm Pink Poster Board [PRIMARY FOCUS]** (**`dolev0.mp4`** at `848×478`, `20.00 FPS`, `1377` frames / `68.8 s`, office lighting, `ROI_BGR=(133,115,176)`, `HSV=(170,100,176)`, `Black-Hat p98=75.5`; overhead reference in `reference/images/1.jpeg`): Tight `70 × 100 cm` layout; pink road with solid black lane edges and dashed black centerline (`dark_on_light`). Empirical Black-Hat contrast matches Track Type B closely, enabling a single unified luminance pipeline without hardcoded pink color masks.
- **Track Type A — Large Printed Dark Mat [SECONDARY BACKUP ONLY]** (`2026110811243200.mp4`, `2026110811251900.mp4`, `2026110811270800.mp4`; `1920×1080`, `~25 FPS`, `28–36 s`; overhead reference in `demo1.mp4`, `demo2.mp4`): Unlikely to appear in competition; kept only as a clean backup profile via unified grayscale inversion (`255 - gray`) + Black-Hat without compromising the primary `70 × 100 cm` white/pink boards.
- **Non-Track / Non-FPV Clips**: `TPP_view.mp4` (`576×1024`, `30 FPS`, overhead phone view), `demo1.mp4`/`demo2.mp4` (`848×478`, `30 FPS`, classroom third-person demos), `reference/my-car-control/video/20260629103348.mp4` (`1920×1080`, `25 FPS`, lab floor without track), and `runs/smoke_test_20261224_172830/sample.mp4` (`1280×720`, `25.3 FPS` effective, stationary desk capture) — useful for graceful no-lane fallback and resolution/FPS handling tests.

---

## 5. Constraints, Assumptions & Verification Strategy

- **Runtime**: Python `>= 3.10` (verified on Python `3.13` on Windows 11), CPU only.
- **Known limits**: Tuned for clockwise driving; counter-clockwise the car fails on the pink board. On board 4 version 6 drove 5 laps inside the lane, but in another drive it left the lane once for a moment. Battery thresholds are unmeasured estimates.
- **Dependencies**: `opencv-python`, `numpy`, `PyYAML`, `pytest`.
- **Four-Layer QA Gates** (details and results in `docs/testing_strategy.md`):
  1. *Hardware Smoke Test* (`scripts/hardware_smoke_test.py`) — Forward, Backward, Left, Right, E-stop, live FPV, battery status, clip profiling.
  2. *Unit Tests* (`tests/unit/`) — Offline verification using `MockUdpTransport`, `FakeVideoCapture`, and `FakeClock`.
  3. *Video Integration / Regression Tests* (`tests/integration/`) — Real FPV `.mp4` playback and overlay/steering stability.
  4. *Simulation Benchmark Tests* (`scripts/run_simulator.py`) — Automated lap completion (`>= 1` lap in `< 60 s`, `0` off-track violations).
