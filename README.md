# Autonomous FPV RC Car ("The Amazing Race") — I2SE Ex4

Real-time autonomous driving framework for a Wi-Fi FPV RC car. Given a live FPV video stream, the system computes normalized steering (`wheel`) and throttle (`speed`) commands with zero human-in-the-loop during the race.

---

## Project Status (Honest Snapshot)

| Phase | Scope | Status |
|-------|-------|--------|
| **Phase 0** | Reference repo recon (`reference/my-car-control`) & Spec Kit setup | Implemented |
| **Phase 1** | Core contracts, single-source `config.yaml`, isolated UDP/RTSP/battery layer, `PhysicalCarBackend`, `VideoFileBackend`, interactive `scripts/hardware_smoke_test.py`, offline mock tests, baseline `docs/SRS.md` | **Implemented** |
| **Phase 2** | Track-color agnostic CV lane detection, PID steering, yellow centerline overlay & 3-artifact race recorder (`original.mp4`, `overlay.mp4`, `telemetry.csv`) | Planned |
| **Phase 3** | FPV simulator review (`docs/simulator_review.md`) & calibrated `SimulatorBackend` | Planned |
| **Phase 4** | Automated parameter tuner, benchmarks (`docs/training_and_benchmark.md`) & full QA plan (`docs/testing_strategy.md`) | Planned |
| **Phase 5** | Autonomous physical track trials & KISS smartphone Web UI (Binary WebSocket / FPS-capped MJPEG) | Planned |
| **Phase 6** | Classroom lighting calibration & live demo polish | Planned |

### Explicit Exclusions (Out of Scope for MVP)
- **No Reinforcement Learning (RL / Deep RL)**: Deterministic Computer Vision (OpenCV) + Closed-Loop Control (PID) only.
- **No Cybersecurity / Encryption / Auth**: No TLS, tokens, or packet encryption (course toy/game scope).
- **No Final-Project Extensions**: No YOLO object detection, Optical Flow speed estimation, SLAM/mapping, multi-car overtaking, top-down webcam tracking, or external traffic-light apps.

---

## Architecture Overview (Hexagonal / Ports & Adapters)

```text
config.yaml                     # Single-source hardware, latency, safety & battery config
src/autonomous_rc/
├── config.py                   # Typed YAML loader + strict validation
├── core/                       # Backend-agnostic contracts (no UDP/RTSP dependencies)
│   ├── types.py                # FramePacket, ControlCommand, BatteryLevel, VideoMetadata, CameraProfileReport
│   └── interfaces.py           # FrameSource, Actuator, CarBackend ABCs
├── hardware/                   # Isolated physical RC car protocol & stream layer
│   ├── protocol.py             # UdpTransport seam, 16-byte XOR-checksum packet, steering/throttle mapping
│   ├── rtsp_reader.py          # Low-latency FFmpeg options, sub-stream probing, Latest-Frame-Only grabber
│   └── battery.py              # Discrete runtime estimator (Full / Medium / Empty) + telemetry hook
└── backends/                   # Concrete CarBackend adapters
    ├── physical.py             # PhysicalCarBackend (20 Hz heartbeat + >500 ms fail-safe watchdog)
    └── video_file.py           # VideoFileBackend (MP4 sequential playback + non-actuating command sink)
scripts/
└── hardware_smoke_test.py      # Interactive CLI smoke test, HUD, E-stop, raw MP4 clip profiler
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

## Key Documentation
- Baseline Software Requirements Specification: [docs/SRS.md](docs/SRS.md)
- Phase 1 Spec Kit Artifacts: [specs/001-foundation-smoke-test/](specs/001-foundation-smoke-test/)
