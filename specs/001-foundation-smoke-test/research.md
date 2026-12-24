# Phase 0 Research & Technical Decisions: Foundation & Hardware Smoke Test

**Feature**: `001-foundation-smoke-test`  
**Date**: 2026-12-24  
**Spec**: [spec.md](./spec.md)

This document resolves all technical design decisions for Phase 1. All unknowns from the initial context were checked against `reference/my-car-control`, `.specify/memory/constitution.md`, and the local Python environment.

---

## 1. Tech Stack & Project Packaging

- **Decision**: Use Python 3.10+ (verified on Python `3.13.5`) with `opencv-python` (`cv2 5.0.0` installed), `numpy` (`2.5.4` installed), `PyYAML` (`6.0.5` installed), and `pytest` (to be listed in `requirements.txt` and installed before running tests). Use a minimal `src/` layout (`src/autonomous_rc/`) with `pyproject.toml` setting `[tool.pytest.ini_options] pythonpath = ["src"]`.
- **Rationale**: Matches the user's requested stack and keeps imports clean on Windows PowerShell without fragile `sys.path` mutations inside every test file. Three of the four runtime/test dependencies are already present in the environment; only `pytest` needs installation.
- **Alternatives considered**:
  - *Flat root-level modules*: Easier for a single script, but gets cluttered once Phase 2 (CV/PID), Phase 3 (simulator), and Phase 5 (Web UI) are added.
  - *`unittest` instead of `pytest`*: Avoids installing `pytest`, but `pytest` was explicitly requested and gives cleaner fixtures and mock parameterization for UDP/RTSP testing.

---

## 2. Protocol vs. Backend Separation (KISS Hexagonal Split)

- **Decision**: Strictly isolate wire-level hardware details under `src/autonomous_rc/hardware/` (`protocol.py`, `rtsp_reader.py`, `battery.py`) and compose them inside `src/autonomous_rc/backends/physical.py` (`PhysicalCarBackend`). Inject a minimal `UdpTransport` protocol (`send(payload: bytes, address: tuple[str, int]) -> None`, `close() -> None`) into `UdpCommandClient`, and inject `capture_factory`, `clock` (`time.monotonic`), and `sleep_fn` (`time.sleep`) into `LatestFrameGrabber` and `PhysicalCarBackend`.
- **Rationale**: Directly fulfills both the user's request ("שכבת פרוטוקול UDP/RTSP מופרדת משכבת ה-CarBackend") and the Constitution's Hexagonal Architecture principle. Every protocol byte, checksum, steering/throttle mapping, polarity inversion, keep-alive tick, >500 ms watchdog trigger, and latest-frame overwrite behavior can be unit-tested deterministically offline in milliseconds with zero real sockets or physical hardware.
- **Alternatives considered**:
  - *Embedding UDP socket and RTSP thread directly inside `PhysicalCarBackend`*: Fewer files, but forces mocking low-level `socket.socket` / `cv2.VideoCapture` globals and mixes protocol byte layout with backend safety orchestration.
  - *Heavy dependency-injection framework*: Violates KISS for a small assignment repository. Simple constructor injection with sensible production defaults is cleaner and zero-overhead.

---

## 3. Ultra-Low-Latency RTSP Video Acquisition (`LatestFrameGrabber`)

- **Decision**:
  1. Set `OPENCV_FFMPEG_CAPTURE_OPTIONS` via `build_ffmpeg_capture_options(transport, extra_options)` before opening `cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)`:
     - Default combined string: `rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0`.
     - Prefer `rtsp_transport=udp` for lowest latency (configurable to `tcp` in `config.yaml` as a fallback if a specific car firmware blocks UDP RTSP).
     - Set `cv2.CAP_PROP_BUFFERSIZE = config.car.rtsp_buffer_size` (`1`).
  2. Support **sub-stream probing** (`probe_rtsp_streams`) against `car.rtsp_substream_candidates` (default: `ch00_1`, `ch00_0`, `ch01_1`) via `scripts/hardware_smoke_test.py --probe-streams` so the operator can pick the lowest-resolution, lowest-latency stream exposed by the car's camera module.
  3. Wrap the capture handle in a dedicated background daemon thread inside `LatestFrameGrabber` running a strict **Latest-Frame-Only** loop: continuously drains incoming frames and overwrites a single slot guarded by `threading.Lock` + `threading.Condition`, discarding stale frames immediately to eliminate Buffer Bloat. Consumers call `get_latest()` to read the freshest frame without queueing.
- **Rationale**: Default FFmpeg RTSP settings buffer multiple frames/GOPs and often default to TCP retransmission, adding hundreds of milliseconds to seconds of steering lag over Wi-Fi. Combining `nobuffer` + `low_delay` + `udp` + `CAP_PROP_BUFFERSIZE=1` with a Latest-Frame-Only drain thread bounds end-to-end camera freshness to ~1 frame interval and exposes exact `frame_age_ms()` for the watchdog.
- **Alternatives considered**:
  - *Synchronous `cap.read()` in the main loop (like `beginner_car_control.py`)*: Causes progressive Buffer Bloat whenever UI rendering or Phase 2 CV lags behind 1/FPS.
  - *`queue.Queue(maxsize=1)` with blocking `put()`*: Risks stalling the reader thread; an explicit overwrite-latest slot guarantees the reader never blocks on a slow consumer.
  - *Hardcoded TCP RTSP*: More resilient to packet drops, but head-of-line blocking injects noticeable latency spikes during closed-loop driving; kept only as a configurable fallback (`rtsp_transport: "tcp"`).

---

## 4. Canonical-to-Raw Steering & Throttle Mapping (with Polarity Inversion)

- **Decision**: Centralize mapping functions in `src/autonomous_rc/hardware/protocol.py` driven entirely by `config.yaml`:
  - **Steering** (`wheel` in `[0.0, 100.0]`, `50.0` = straight):
    - `norm = (clamp(wheel, 0.0, 100.0) - 50.0) / 50.0` (in `[-1.0, +1.0]`).
    - If `steering.invert` is `True`, negate `norm`.
    - Interpolate asymmetrically around `center_byte` (`128`): negative `norm` moves toward `min_byte` (`64`), positive `norm` moves toward `max_byte` (`192`), rounded to `int` and clamped to `[min_byte, max_byte]`.
  - **Throttle** (`speed` in `[0.0, 100.0]`, `0.0` = stop):
    - Use `stop_byte` (`128`), `forward_min_offset` (`6` → `134`, gentle deadzone floor), `forward_max_offset` (`10` → `138` = `0x8A`, matching `beginner_car_control.py`), `reverse_test_offset` (`10` → `118` = `0x76`), and `throttle.invert: bool` (direction sign `+1` or `-1`).
    - When `speed <= 0.0`, return `stop_byte`.
    - When `speed > 0.0`, compute `offset = forward_min_offset + (speed / 100.0) * (forward_max_offset - forward_min_offset)` and return `clamp(round(stop_byte + sign * offset), 0, 255)`.
    - For smoke-test reverse (`send_reverse_smoke_test()`), return `clamp(round(stop_byte - sign * reverse_test_offset), 0, 255)`.
- **Rationale**: Symmetric offsets around `stop_byte` match the verified reference firmware values out of the box (`0x8A` forward, `0x76` reverse), prevent accidental inverted min/max byte typos in `config.yaml`, allow instant flipping of either steering or throttle polarity via `invert: true`, and keep autonomous speed safely bounded below runaway speeds until empirically raised.
- **Alternatives considered**:
  - *Raw `forward_min_byte`/`forward_max_byte`*: Harder to invert safely when `throttle.invert` is flipped, because users must remember which byte is "faster" and swap bounds manually.
  - *Linear mapping from `0` without deadzone offset*: Small toy DC motors stall at low offsets (e.g., 129–133), giving sluggish response until a large command value is sent.

---

## 5. Fail-Safe Watchdog & Periodic Heartbeat

- **Decision**: Run a single dedicated background daemon thread inside `PhysicalCarBackend` ticking every `safety.heartbeat_interval_s` (`0.05 s`, ~20 Hz):
  - Checks whether the backend is `FAULTED_STOPPED`, `ESTOPPED`, or whether `frame_age_ms > safety.watchdog_timeout_ms` (`500.0 ms`) or the RTSP stream has disconnected.
  - On first fault detection, latches `FAULTED_STOPPED` with a human-readable `fault_reason`, resets desired command to `ControlCommand.stop()`, and sends a repeated stop-and-center burst (`stop_burst_count=10`, `stop_burst_interval_s=0.05`).
  - While `OPEN_ARMED` and healthy, continuously re-sends the active raw steering/throttle packet at ~20 Hz so the car never drops out due to missing UDP packets.
  - On `emergency_stop()`, `close()`, or `__exit__()`, immediately halts active motion and sends the repeated stop-and-center burst so Ctrl+C, window close, or unhandled exceptions never leave the car driving.
- **Rationale**: Combining heartbeat and watchdog monitoring in a single lightweight thread keeps concurrency minimal (KISS), eliminates cross-thread lock contention between separate timers, and satisfies both the reference protocol's ~20 Hz keep-alive and the Constitution's ≤ 500 ms fail-safe mandate.
- **Alternatives considered**:
  - *Two separate threads (heartbeat + watchdog)*: Doubles thread lifecycle complexity and introduces race conditions around sending a forward packet right after a stop trigger.
  - *Checking watchdog only inside `read_frame()`*: Fails if the caller freezes or crashes without calling `read_frame()` again.

---

## 6. Battery Status Estimation

- **Decision**: Implement `BatteryMonitor` inside `src/autonomous_rc/hardware/battery.py` reporting `BatteryLevel` (`FULL = "Full"`, `MEDIUM = "Medium"`, `EMPTY = "Empty"`). When no `telemetry_provider` callable is supplied (Phase 1 default, because the car uses one-way UDP with no battery telemetry), track cumulative active operating time using the injected `clock` against `battery.full_until_minutes` (`8.0`) and `battery.medium_until_minutes` (`14.0`). Provide `reset()` for freshly charged/swapped batteries.
- **Rationale**: Meets the requirement for a practical, honest `Full` / `Medium` / `Empty` indicator without fabricating fake voltage readings, while preserving a clean hook (`telemetry_provider`) if a future car firmware or external sensor supplies real telemetry.
- **Alternatives considered**:
  - *Polling undocumented UDP ports for battery data*: Unreliable and out of scope for Phase 1.
  - *Hardcoded `"Full"` stub*: Useless during real testing sessions where toy RC batteries drain quickly.

---

## 7. Windows MP4 Clip Recording & Camera Profiling

- **Decision**: In `scripts/hardware_smoke_test.py`, record raw unmodified FPV frames (prior to HUD resizing/drawing) using `cv2.VideoWriter` with the `mp4v` codec into `runs/smoke_test_<YYYYMMDD_HHMMSS>/sample.mp4` (auto-creating directories). Compute `CameraProfileReport.effective_fps` from `frame_count / duration_s` using monotonic wall-clock duration rather than container metadata. On stream loss mid-recording, finalize (`release()`) the writer safely inside a `finally` block before cleaning up the backend.
- **Rationale**: `mp4v` works reliably on Windows OpenCV builds without external codec installs. Measuring actual FPS via monotonic elapsed time reveals the true wireless camera frame rate (RTSP metadata often reports bogus values like `0` or `90000`). Keeping the recorded clip raw gives clean baseline footage for Phase 2 CV calibration.
- **Alternatives considered**:
  - *`avc1` / H.264 FourCC*: Frequently fails silently or prompts for missing `openh264` DLLs on default Windows Python installs.
  - *Recording the resized 640×360 HUD-overlaid display*: Destroys native camera resolution evidence needed to calibrate Phase 2 CV ROI and Phase 3 simulator FOV.

---

## 8. Phase 2+ Forward-Compatibility Anchored in `docs/SRS.md`

- **Decision**: Without implementing Phase 2 or Phase 5 code in Phase 1, record the following mandatory architectural constraints directly in `docs/SRS.md` (aligned with Constitution `v1.1.0`):
  1. **Early Downscaling & Lightweight Working Space (Phase 2+)**: Perception must immediately downscale high-resolution FPV frames (e.g., 1080p) and convert rapidly into a lightweight contrast/color working space before ROI cropping and centerline detection so CPU processing stays well under the frame interval.
  2. **Track-Color Agnosticism (Phase 2+)**: Never hardcode black-road/white-dash thresholds in source code. Support any high-contrast road/marking color pair (e.g., black/white, pink/black, white/black) via configurable contrast/polarity modes or fast color-sampling calibration in `config.yaml` / Web UI.
  3. **Decoupled Low-Overhead Web UI Streaming (Phase 5)**: Serve live video to the smartphone operator UI over **Binary WebSocket or FPS-capped MJPEG** completely decoupled from the control thread so browser rendering never introduces steering latency.
- **Rationale**: Locking these non-functional requirements into `docs/SRS.md` now prevents expensive rewrites in Phases 2 and 5 while keeping Phase 1 strictly scoped to foundation + hardware smoke testing.
- **Alternatives considered**:
  - *Deferring these requirements until Phase 2/5*: Risks building hardcoded BGR/HSV assumptions or heavy 1080p/MJPEG pipelines that later have to be torn out before live class demos.
