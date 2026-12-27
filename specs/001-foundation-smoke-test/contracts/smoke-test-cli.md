# CLI & Interactive Contract: `scripts/hardware_smoke_test.py`

**Feature**: `001-foundation-smoke-test`  
**Date**: 2026-12-24  
**Spec**: [spec.md](../spec.md)

---

## 1. Command-Line Invocation

```powershell
python scripts/hardware_smoke_test.py [--config config.yaml] [--clip-duration 5.0] [--no-display] [--probe-streams]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | `config.yaml` | Path to the unified YAML configuration file. |
| `--clip-duration` | `smoke_test.default_clip_duration_s` (`5.0`) | Duration in seconds for a sample clip capture triggered with `R`. |
| `--no-display` | `false` | Headless mode for verifying connection/clip capture without opening a GUI window. |
| `--probe-streams` | `false` | Probes `car.rtsp_substream_candidates` with low-latency flags, prints a resolution/FPS table to identify any lower-resolution sub-stream, and exits without sending drive commands. |

---

## 2. Interactive Keybindings (English Keyboard Layout, Video Window Focused)

| Key | Action | Backend Call / Effect |
|-----|--------|-----------------------|
| `W` | Drive forward (gentle configured speed) | `send_command(ControlCommand(wheel, default_forward_speed))` |
| `S` | Drive backward (smoke-test only) | `send_reverse_smoke_test(wheel)` |
| `A` | Steer left by `steering.step_percent` | Decrements `wheel` (clamped to `>= 0.0`), sends command |
| `D` | Steer right by `steering.step_percent` | Increments `wheel` (clamped to `<= 100.0`), sends command |
| `C` | Center steering (keeps current speed) | Sets `wheel = 50.0` |
| `SPACE` | Stop throttle (keeps current steering) | Sets `speed = 0.0`, sends command |
| `X` | **Emergency Stop** + center steering | Calls `emergency_stop()` (sends 10× stop burst) |
| `E` | Re-arm after Emergency Stop | Calls `clear_emergency_stop()` if video stream is healthy |
| `R` | Record raw sample clip (`--clip-duration` s) | Saves `runs/smoke_test_<YYYYMMDD_HHMMSS>/sample.mp4` and prints `CameraProfileReport` |
| `B` | Reset battery runtime timer | Calls `reset_battery()` (restores `Full`) |
| `Q` / `ESC` | Safe quit | Exits loop; `finally` closes backend (dispatches stop burst) |

---

## 3. On-Screen HUD Overlay (Display Window Only — Saved Clip Remains Raw)

The preview window (resized to `smoke_test.display_width × display_height`, default `640 × 360`) renders:
1. Canonical command readout: `Wheel: XX.X% | Speed: XX.X%` (or `REVERSE TEST` when reversing).
2. Raw wire bytes readout: `RAW: ST=XXX TH=XXX`.
3. Live throughput & freshness: `FPS: XX.X | Age: XXX ms`.
4. Battery indicator: `Battery: Full` (green) / `Medium` (amber) / `Empty` (red warning banner).
5. Safety status banner when `ESTOPPED` or `FAULTED_STOPPED` (with `fault_reason`).
6. Recording indicator (`REC X.Xs`) while capturing a sample clip.
7. Single-line key legend (`W/S drive | A/D steer | C ctr | SPACE stop | X ESTOP | R rec | B batt | Q quit`).

---

## 4. Sample Clip Output & Console Profile Report

Saved path pattern (under gitignored `runs/`):
```text
runs/smoke_test_<YYYYMMDD_HHMMSS>/sample.mp4
```

Console summary printed upon `--probe-streams`:
```text
=== RTSP Stream Probe ===
URL                                 Status  Resolution   FPS
rtsp://172.16.11.1/live/ch00_1      OPEN    1280 x 720   24.8
rtsp://172.16.11.1/live/ch00_0      OPEN    1920 x 1080  20.1
rtsp://172.16.11.1/live/ch01_1      FAIL    -            -     (could not open stream)
```

Console summary printed upon clip finalization:
```text
=== Camera Profile Report ===
Clip:          runs/smoke_test_20261224_144500/sample.mp4
Resolution:    1280 x 720
Frames:        124
Duration:      5.02 s
Effective FPS: 24.70
```

## 5. Error & Exit Behavior

- Unreachable car / RTSP open failure: prints a clear 3-step Wi-Fi/IP/VLC troubleshooting checklist and exits with code `1` (no hang).
- Ctrl+C (`KeyboardInterrupt`), window close, or unhandled exception: `finally` block finalizes any active clip writer, triggers `backend.close()` (sending stop burst), and closes GUI windows.
