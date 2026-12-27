# Autonomous FPV RC Car ("The Amazing Race") — I2SE Ex4

Real-time autonomous driving framework for a Wi-Fi FPV RC car. Given a live FPV video stream, the system computes normalized steering (`wheel`) and throttle (`speed`) commands with zero human-in-the-loop during the race.

---

## Project Status (Honest Snapshot)

| Phase | Scope | Status |
|-------|-------|--------|
| **Phase 0** | Reference repo recon (`reference/my-car-control`) & Spec Kit setup | Implemented |
| **Phase 1** | Core contracts, single-source `config.yaml`, isolated UDP/RTSP/battery layer, `PhysicalCarBackend`, `VideoFileBackend`, interactive `scripts/hardware_smoke_test.py`, offline mock tests, baseline `docs/SRS.md` | **Implemented** |
| **Phase 2** | Track-color-agnostic CV lane detection (`LaneDetector` + color sampling), discrete PID steering + adaptive speed scheduling, full-res yellow centerline overlay, dual-mode async 3-artifact `RaceRecorder` (`original.mp4`, `overlay.mp4`, `telemetry.csv`), `throttle.min_effective_byte` deadzone calibration, and `scripts/run_video_pipeline.py` | **Implemented** |
| **Phase 3** | FPV simulator review (`docs/simulator_review.md`) & calibrated `SimulatorBackend` | Planned |
| **Phase 4** | Automated parameter tuner, benchmarks (`docs/training_and_benchmark.md`) & full QA plan (`docs/testing_strategy.md`) | Planned |
| **Phase 5** | Autonomous physical track trials & KISS smartphone Web UI (Binary WebSocket / FPS-capped MJPEG) | Planned |
| **Phase 6** | Classroom lighting calibration & live demo polish | Planned |

### Explicit Exclusions (Out of Scope for MVP)
- **No Reinforcement Learning (RL / Deep RL)**: Deterministic Computer Vision (OpenCV) + Closed-Loop Control (PID) only.
- **No Cybersecurity / Encryption / Auth**: No TLS, tokens, or packet encryption (course toy/game scope).
- **No Final-Project Extensions**: No YOLO object detection, Optical Flow speed estimation, multi-car overtaking, top-down webcam tracking, or external traffic-light apps.

---

## Architecture Overview (Hexagonal / Ports & Adapters)

```text
config.yaml                     # Single-source hardware, latency, safety & battery config
src/autonomous_rc/
├── config.py                   # Typed YAML loader + strict validation
├── core/                       # Backend-agnostic contracts (no UDP/RTSP dependencies)
│   ├── types.py                # FramePacket, ControlCommand, BatteryLevel, VideoMetadata, CameraProfileReport
│   └── interfaces.py           # FrameSource, Actuator, CarBackend ABCs
├── pipeline.py                 # Backend-agnostic AutonomousPipeline orchestrator
├── mapping/                    # Optional track map: first-lap learning, visual odometry, racing line, mini-map data
├── perception/                 # Track-color-agnostic lane detection & full-res overlay
│   ├── types.py                # TrackingStatus, LaneEstimate, ColorSample
│   ├── lane_detector.py        # Downscale, ROI, Top-Hat/Black-Hat, gating, EMA/coasting, color sampling
│   └── overlay.py              # Full-res yellow centerline + Wheel/Speed/FPS/Profile HUD
├── control/                    # Closed-loop control
│   └── pid_controller.py       # Discrete PID (real clamped dt, anti-windup) + adaptive cornering speed
├── recording/                  # Non-blocking synchronized 3-artifact recorder
│   └── race_recorder.py        # Writer-thread RaceRecorder (offline_lossless / live_drop_oldest)
├── hardware/                   # Isolated physical RC car protocol & stream layer
│   ├── protocol.py             # UdpTransport seam, 16-byte XOR-checksum packet, deadzone throttle mapping
│   ├── rtsp_reader.py          # Low-latency FFmpeg options, sub-stream probing, Latest-Frame-Only grabber
│   └── battery.py              # Discrete runtime estimator (Full / Medium / Empty) + telemetry hook
└── backends/                   # Concrete CarBackend adapters
    ├── physical.py             # PhysicalCarBackend (20 Hz heartbeat; neutral after a 0.3 s stall, fault after 3.5 s)
    └── video_file.py           # VideoFileBackend (MP4 sequential playback + non-actuating command sink)
scripts/
├── hardware_smoke_test.py      # Interactive CLI smoke test, HUD, E-stop, raw MP4 clip profiler
└── run_video_pipeline.py       # Offline video & still-image runner (--video, --dir, --image, --profile)
tests/
├── conftest.py                 # Offline MockUdpTransport, FakeVideoCapture, FakeClock fixtures
├── unit/                       # Offline unit tests (no car required)
└── integration/                # Reference 1080p MP4 playback check (skips if absent)
```

---

## Connecting to the Physical RC Car (Verified Defaults)

The protocol was verified against `reference/my-car-control` (gitignored):
- **Wi-Fi**: Power on the car and join its roof camera hotspot (typically `FPV-XXXX`).
- **Car IP**: `172.16.11.1`
- **Control Port**: `UDP 23458` (16-byte packet, steering byte offset `9`, throttle byte offset `10`, XOR checksum of bytes `9..11` at offset `14`, ~20 Hz keep-alive heartbeat, no battery telemetry).
- **Video Stream**: `rtsp://172.16.11.1/live/ch00_1` (sanity-check in VLC via *Media -> Open Network Stream*).

---

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run Offline Tests (No Car Required)
```powershell
pytest tests/unit tests/integration -v
```
All unit tests use `MockUdpTransport`, `FakeVideoCapture`, and `FakeClock`. The integration test validates the reference 1080p MP4 if `reference/my-car-control/video/20260629103348.mp4` is present locally.

### 3. Probe Available RTSP Sub-Streams (Optional, Safe — No Drive Commands)
After connecting to the car's Wi-Fi:
```powershell
python scripts/hardware_smoke_test.py --probe-streams
```
If a lower-resolution stream opens cleanly, update `car.rtsp_url` in `config.yaml` for lower end-to-end latency.

### 4. Run the Interactive Hardware Smoke Test
Place the car on a stand with wheels raised off the ground for your first polarity check:
```powershell
python scripts/hardware_smoke_test.py
```

Click the preview window (English keyboard layout):
| Key | Action |
|-----|--------|
| `W` / `S` | Gentle forward / gentle reverse (smoke test only) |
| `A` / `D` | Steer left / right |
| `C` | Center steering |
| `SPACE` | Stop throttle |
| `X` | **Emergency Stop** + center steering (10x stop burst) |
| `E` | Re-arm after Emergency Stop (if stream is healthy) |
| `R` | Record raw sample MP4 clip (`runs/smoke_test_<timestamp>/sample.mp4`) and print resolution/FPS report |
| `B` | Reset battery runtime timer to `Full` |
| `Q` / `ESC` | Safe quit (sends stop burst before exiting) |

If steering or throttle moves opposite to the key pressed, press `X`, set `steering.invert: true` or `throttle.invert: true` in `config.yaml`, and re-run.

---

### 5. Run the Phase 2 Video & Image Pipeline (Offline)
Process any FPV video or still track image and generate synchronized `original.mp4`, `overlay.mp4`, and `telemetry.csv` (`time,frame,wheel,speed`) under `runs/`:
```powershell
python scripts/run_video_pipeline.py --list-profiles
python scripts/run_video_pipeline.py --video reference/videos/2026110811243200.mp4
python scripts/run_video_pipeline.py --video reference/videos/4.mp4
python scripts/run_video_pipeline.py --image reference/images/1.jpeg
```
Add `--show` for a live preview window or `--no-record` to print throughput/detection stats only.

### 6. Web Cockpit (PC and Phone)
```powershell
python scripts/run_web.py             # simulator and real car
python scripts/run_web.py --dry-run   # real camera, but no drive command is ever sent
```
Open the printed `PC` address, or the `Phone` address from a phone on the same Wi-Fi (allow Python through the Windows firewall if asked). No internet or extra packages are needed. The default config is `config.live_v6.yaml`; choose another version in the advanced panel while the car is stopped (the active one is shown at the top of the drive screen). The panel also switches the track map on and off and shows failed Wi-Fi sends.
- **Config:** the first that exists of `config.live_v6.yaml` (see below), `config.live_v3.yaml` (tuned on the car model measured from the real run of 25 December 2026: wide turn entry, early braking), `config.live_v2.yaml`, `config.live_v1.yaml`, `config.tuned.yaml`; override with `--config`. The advanced panel offers versions 7, 6, 5 and 3. After adding a config or updating the code, restart `run_web.py`. Leave the speed cap at 100 % with the `live` configs: they drive slowly by themselves, and a cap below about 60 % can stall the real car in turns. `config.live_v4.yaml` (experimental, not yet driven on the real car, never the default) allows more throttle on straights: its 100 % is byte 175, so its slider starts at 45 % (byte 155), then 73 % (165) and 100 % (175). The cap only cuts off, turns keep their throttle. `config.live_v5.yaml` (experimental, not yet driven on the real car, never the default) has the speeds of `live_v3` but starts turns later: an overhead film of the real run of 27 December 2026 showed `live_v3` cutting over the inner line at both hairpins, because the camera sits 2.5 cm in front of the axle. In the simulator with the car measured from that film, no wheel touches a line on the pink board clockwise; the tight board `white_70x100_b` and counter-clockwise driving still fail.
- **Version 6** (`config.live_v6.yaml`, the default): driven for four full 60 s runs on the real car on 27 December 2026, about 5.4 laps on board 4 and 5.5 on the long white board, without a stop; on board 4 it left the lane slightly at the exit of the second hairpin. Calmer steering that looks 20 cm ahead, turns at byte 152 instead of 149 and straights up to byte 160. In 32 simulated clockwise runs over four boards, with noise, extra delay, and a faster, slower or weaker-steering car, it drove 5.5 laps in 60 s on average against 3.1 for version 5 and never lost the track, but it passes closer to the lines (on board 1 the wheels cross them), and counter-clockwise it still leaves the lane on boards 1, 2 and 4. Its slider starts at 45 % (byte 155); 60 % (byte 160) is its full speed.
- **Version 7** (`config.live_v7.yaml`, experimental, not yet driven on the real car, never the default): turns at up to byte 157 and straights at up to byte 164, and a detector that keeps up with them (it no longer joins dashes into a false border, nor rejects a lane that sweeps quickly across the picture). In 36 simulated clockwise runs over four boards, with noise, more or less delay, and a faster, slower, weaker-steering or badly trimmed car, it drove 8.1 laps per minute on average against 6.1 for version 6 in the same runs. It never touched a line on the long board, but it still crosses the inner line on `white_70x100_b`, more often than version 6, and counter-clockwise it fails on the pink board and on `white_70x100_a`: use it clockwise only. Raise its slider in steps: 45 % (byte 155), 55 % (byte 158), then 100 %.
- **Board numbers:** the simulator tracks carry the numbers written on the boards: 1 (`white_70x100_b`), 2 (`white_70x100_a`), 4 (`pink_70x100`); `--track 1` works too. The long white board has no number.
- **Board colour:** detected automatically; there is nothing to choose.
- **Keys:** `SPACE` start/pause, `X` ESTOP, `+`/`-` speed cap. Leaving the cockpit stops the car.
- **Safety:** the session always opens PAUSED. A real car also pauses when the controlling browser is silent for 2 seconds or the lane is lost.
- **START** of a new race runs a 3 s traffic light in the browser. Nothing is sent before green; a second press, ESTOP or leaving the page cancels it. Going on after a pause needs no light. The 60 s clock starts at green.
- **Laps** of the simulator come from its ground truth. On the real car the camera counts them: one more full turn, and the view of the starting place is back (`mapping/lap_counter.py`). On two drives checked against a film from above it found every lap, each time within 0.2 s. A lap is announced up to about a second after it ended; its time is that of the pass itself. This uses the motion measured for the track map, so with the map switched off only the `LAP` button counts; the button also adds a lap the camera missed.
- **Picture:** the browser draws lane marks and map itself over the plain camera picture, so they are sharp on any screen. The marks travel with the picture they belong to (`/stream/drive`).
- **Sounds and animations** are made in the browser (no files) and never delay a command; `MUTE` is on the home and drive screens. The turning wheels and dust belong to the photo `assets/hero.jpeg`; another picture format is shown without them.
- **Speed %** is the command sent to the car, not a measured speed.
- **Track map (shown by default):** every drive learns the track during the first lap and draws a mini-map (white: borders, green: planned racing line, orange: the car) into the live view and `overlay.mp4`; steering is untouched, and the map runs in its own low-priority process so that it cannot delay the car. The button in the advanced panel switches it off and on, also while driving; `--map off` starts without it. `--map assist` also lets the map lean the car toward the racing line ahead (at most 8 % wheel) and slow it before turns. Assist stays off (mini-map only) when the first lap misses its own start by more than 25°, 12 cm or 10 % in scale (`mapping.max_closure_*`). Recorded runs save these numbers, the steering centre and the reason for a block under `mapping` in `run_meta.json`. The camera always wins: as soon as the picture contradicts the map, its influence drops to 0 (`RELOCKING`). The same option exists in `run_live.py` and in `run_simulator.py`, which shows the map only with `--record` or `--show`. With `mapping.visual_odometry` (on in `config.live_v5.yaml`) turning and distance are measured in the camera pictures instead of being computed from the commands, since the car has no wheel sensor. Replaying the real run of 27 December, the first lap then misses its own start by 8 cm instead of 28 cm. The map is relearned on every START. It was checked in the simulator and on a recorded real run, not yet while steering the real car.
- Recorded races are saved under `runs/` and appear in the gallery (`--runs-dir` selects another folder).

### 7. What Happened in That Run?
```powershell
python scripts/analyze_run.py                  # newest runs/live_* folder
python scripts/analyze_run.py runs/<run>       # any recorded run
```
Prints lane state shares, frame rate and stalls, Wi-Fi send failures, how long the wheel was pinned left/right, zigzag, and the 3 most critical moments with their time. It also saves a new `debug_sheet.png` in the run folder with the frames around those moments (existing files are never overwritten; `--no-sheet` skips it).
- **Source:** `diagnostics.csv` when the run has one. Older runs are labelled `re-detected`: the current lane detector is run again over `original.mp4`, so it may differ from what the car saw. Line crossings always come from `original.mp4`; they mean that a solid line passed under the nose, so confirm them on the sheet.
- **Overhead video:** put it in the run folder as `overhead.mp4` (or `.mov`, ...) and its frames appear below the car view. The sync is an estimate from the first motion; correct it with `--overhead-offset SECONDS` (overhead time minus telemetry time).

## Key Documentation
- Baseline Software Requirements Specification: [docs/SRS.md](docs/SRS.md)
- Phase 1 Spec Kit Artifacts: [specs/001-foundation-smoke-test/](specs/001-foundation-smoke-test/)
- Phase 2 Spec Kit Artifacts: [specs/002-cv-pid-overlay-recorder/](specs/002-cv-pid-overlay-recorder/)
