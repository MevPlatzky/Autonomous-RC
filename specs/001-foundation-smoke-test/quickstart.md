# Quickstart & Validation Guide: Foundation & Hardware Smoke Test

**Feature**: `001-foundation-smoke-test`  
**Date**: 2026-12-24  
**References**: [spec.md](./spec.md) | [data-model.md](./data-model.md) | [backend-contracts.md](./contracts/backend-contracts.md) | [hardware-protocol.md](./contracts/hardware-protocol.md) | [smoke-test-cli.md](./contracts/smoke-test-cli.md)

Use this guide after `/speckit-implement` completes to verify Phase 1 end-to-end — both offline (no car required) and on the physical Wi-Fi FPV RC car.

---

## 1. Prerequisites & Setup

From the repository root in Windows PowerShell:

```powershell
python --version
pip install -r requirements.txt
```

**Expected outcome**: Python `>= 3.10` (`3.13.5` verified), and `opencv-python`, `numpy`, `PyYAML`, and `pytest` installed cleanly.

---

## 2. Offline Verification (No Car Needed — Mock UDP & Fake VideoCapture)

Run the unit test suite:

```powershell
pytest tests/unit -v
```

**Expected outcome**: All unit tests pass in seconds without network access or the physical car, covering:
- `config.yaml` parsing and validation of invalid bounds/hex/offsets.
- `ControlCommand` normalization, clamping, `stop()` factory, and non-finite rejection.
- `UdpCommandClient` 16-byte packet layout, XOR checksum, `steering.invert`, `throttle.invert`, reverse smoke-test mapping, and 10× stop-burst transmission using a mock `UdpTransport`.
- `LatestFrameGrabber` low-latency `build_ffmpeg_capture_options` (UDP/TCP + `nobuffer`/`low_delay`), `probe_rtsp_streams` resolution/FPS reporting, and Latest-Frame-Only overwrite behavior under slow consumption (zero Buffer Bloat) using a fake capture source.
- `PhysicalCarBackend` 20 Hz heartbeat keep-alive, >500 ms frame-stall watchdog auto-stop burst, `emergency_stop()`, `clear_emergency_stop()`, and safe `close()` cleanup.
- `BatteryMonitor` transitions (`Full` → `Medium` → `Empty`), `reset()`, and optional `telemetry_provider` hook.
- `VideoFileBackend` sequential reading, EOF handling, non-actuating command sink, and missing-file `FileNotFoundError`.

---

## 3. Reference Video Integration Check

Run integration verification against the course sample video (if `reference/my-car-control/video/20260629103348.mp4` is present locally):

```powershell
pytest tests/integration -v
```

**Expected outcome**: `VideoFileBackend` opens the `1920x1080`, `~25.02 FPS`, `1505`-frame recording and iterates sequentially through the complete file with continuous `frame_idx` values, clean EOF (`None`), and zero crashes. A single backend-agnostic consumer loop runs cleanly without knowing it is reading from a file.

---

## 4. Physical Car Interactive Hardware Smoke Test

> **Safety first**: Place the RC car on a stand so its wheels spin freely in the air for the first polarity test.

1. Power on the RC car and connect your computer to the car's Wi-Fi access point (e.g., `FPV-XXXX`).
2. *(Optional low-latency stream probe)* Check whether the car exposes a lower-resolution RTSP sub-stream (no motor commands are sent):
   ```powershell
   python scripts/hardware_smoke_test.py --probe-streams
   ```
   If a lower-resolution reachable stream appears, set `car.rtsp_url` in `config.yaml` accordingly.
3. *(Optional sanity check)* Confirm your selected RTSP URL opens in VLC (*Media → Open Network Stream*).
4. Launch the smoke test:

```powershell
python scripts/hardware_smoke_test.py
```

5. Click the preview window (English keyboard layout) and verify in order:
   - Live low-latency FPV video appears with HUD (`Wheel`, `Speed`, `RAW`, `FPS`, `Age`, `Battery: Full`).
   - `W` drives forward gently (if it drives backward, stop with `X`, set `throttle.invert: true` in `config.yaml`, and re-run).
   - `S` drives backward gently.
   - `A` steers left and `D` steers right (if reversed, set `steering.invert: true` in `config.yaml`, and re-run).
   - `C` centers the steering; `SPACE` stops throttle.
   - `X` triggers Emergency Stop immediately (confirm `ESTOPPED` banner); press `E` to re-arm once stream is healthy.
   - `R` records a 5-second **raw** clip to `runs/smoke_test_<timestamp>/sample.mp4` and prints the `Camera Profile Report` (resolution, frame count, duration, effective FPS).
   - `B` resets the battery timer (verify `Battery: Full`).
   - `Q` or `ESC` exits cleanly and leaves the car stopped with centered wheels.

**Expected outcome**: Full smoke test completes in under 3 minutes, saved MP4 plays smoothly in a media player, and measured resolution/FPS are recorded for Phase 2 (CV) and Phase 3 (Simulator).

---

## 5. Documentation Honesty Audit

Inspect `README.md` and `docs/SRS.md` and verify:
- Every documented command, path, and interface actually exists and matches the implemented Phase 1 code.
- Later phases (CV lane tracking, PID control, 3-artifact race recorder, FPV simulator, mobile Web UI) are clearly marked as *planned*, never as completed.
- Verified hardware protocol parameters match [hardware-protocol.md](./contracts/hardware-protocol.md).
- Explicit exclusions (no RL, no cybersecurity/encryption/auth, no YOLO/SLAM/traffic lights) are stated clearly.
