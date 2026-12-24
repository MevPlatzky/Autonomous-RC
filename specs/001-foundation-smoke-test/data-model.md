# Data Model & Configuration Schema: Foundation & Hardware Smoke Test

**Feature**: `001-foundation-smoke-test`  
**Date**: 2026-12-24  
**Spec**: [spec.md](./spec.md)

---

## 1. Core Domain Entities (`src/autonomous_rc/core/types.py`)

### `FramePacket`
Frozen dataclass representing a single captured video frame from any `FrameSource`.

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `timestamp` | `float` | Monotonic timestamp in seconds (`>= 0.0`) captured when the frame was read. |
| `frame_idx` | `int` | Sequential 0-based frame counter (`>= 0`). |
| `image` | `np.ndarray` | Color image array (`H × W × 3`, BGR channel order, `uint8`). |

### `ControlCommand`
Frozen dataclass representing a canonical, backend-agnostic driving command.

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `wheel` | `float` | Normalized steering in `[0.0, 100.0]`; `50.0` = straight, `< 50.0` = left, `> 50.0` = right. Default `50.0`. |
| `speed` | `float` | Normalized forward throttle in `[0.0, 100.0]`; `0.0` = stop, `100.0` = max configured forward speed. Default `0.0`. |

**Helpers**:
- `clamped() -> ControlCommand`: Returns a copy with `wheel` and `speed` bounded to `[0.0, 100.0]` (raises `ValueError` on `NaN` / non-finite input).
- `ControlCommand.stop() -> ControlCommand`: Class factory returning `ControlCommand(wheel=50.0, speed=0.0)`.

### `BatteryLevel`
String-backed enumeration (`class BatteryLevel(str, Enum)`).

| Member | Value | Meaning |
|--------|-------|---------|
| `FULL` | `"Full"` | Active runtime below `battery.full_until_minutes`. |
| `MEDIUM` | `"Medium"` | Active runtime in `[full_until_minutes, medium_until_minutes)`. |
| `EMPTY` | `"Empty"` | Active runtime at or above `battery.medium_until_minutes`; operator warning displayed. |

### `VideoMetadata`
Frozen dataclass describing native stream or video-file metadata.

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `width` | `int` | Frame width in pixels (`>= 0` before first frame, `> 0` once known). |
| `height` | `int` | Frame height in pixels (`>= 0` before first frame, `> 0` once known). |
| `fps` | `float` | Reported or fallback FPS (`> 0.0`). |
| `frame_count` | `int \| None` | Total frames for recorded files; `None` for live RTSP streams. |

### `CameraProfileReport`
Frozen dataclass summarizing a captured sample clip during the Hardware Smoke Test.

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `clip_path` | `str` | Path to the finalized raw `.mp4` clip. |
| `width` | `int` | Measured frame width in pixels (`> 0`). |
| `height` | `int` | Measured frame height in pixels (`> 0`). |
| `frame_count` | `int` | Total raw frames written (`>= 0`). |
| `duration_s` | `float` | Monotonic elapsed recording duration in seconds (`> 0.0`). |
| `effective_fps` | `float` | Computed as `frame_count / duration_s`. |

### `StreamProbeResult` (`src/autonomous_rc/hardware/rtsp_reader.py`)
Frozen dataclass returned by sub-stream probing (`probe_rtsp_streams`).

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `url` | `str` | Candidate RTSP stream URL tested. |
| `opened` | `bool` | `True` if the stream opened and delivered at least one valid frame. |
| `width` | `int` | Measured frame width in pixels (`0` if unopened). |
| `height` | `int` | Measured frame height in pixels (`0` if unopened). |
| `measured_fps` | `float` | Estimated FPS from short probe window (`0.0` if unopened). |
| `error` | `str \| None` | Actionable diagnostic message when `opened` is `False`. |

### `RawDriveCommand` (`src/autonomous_rc/hardware/protocol.py`)
Frozen dataclass internal to the hardware layer holding encoded wire-level byte values.

| Field | Type | Constraints / Description |
|-------|------|---------------------------|
| `steering` | `int` | Byte value in `[0, 255]` (`128` = center by default). |
| `throttle` | `int` | Byte value in `[0, 255]` (`128` = stop by default). |

---

## 2. Single-Source Configuration Schema (`config.yaml` & `src/autonomous_rc/config.py`)

All tunable hardware, calibration, safety, battery, and smoke-test parameters live in a single root-level `config.yaml` loaded into typed frozen dataclasses via `load_config(path: str | Path = "config.yaml") -> AppConfig`.

```yaml
car:
  ip: "172.16.11.1"
  control_port: 23458
  rtsp_url: "rtsp://172.16.11.1/live/ch00_1"
  rtsp_substream_candidates:
    - "rtsp://172.16.11.1/live/ch00_1"
    - "rtsp://172.16.11.1/live/ch00_0"
    - "rtsp://172.16.11.1/live/ch01_1"
  rtsp_transport: "udp"
  rtsp_ffmpeg_options: "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0"
  rtsp_buffer_size: 1
  connect_timeout_s: 5.0

protocol:
  base_packet_hex: "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"
  steering_offset: 9
  throttle_offset: 10
  checksum_offset: 14
  checksum_input_offsets: [9, 10, 11]

steering:
  center_byte: 128
  min_byte: 64
  max_byte: 192
  step_percent: 10.0
  invert: false

throttle:
  stop_byte: 128
  forward_min_offset: 6
  forward_max_offset: 10
  reverse_test_offset: 10
  invert: false

safety:
  heartbeat_interval_s: 0.05
  watchdog_timeout_ms: 500.0
  stop_burst_count: 10
  stop_burst_interval_s: 0.05

battery:
  full_until_minutes: 8.0
  medium_until_minutes: 14.0

smoke_test:
  default_clip_duration_s: 5.0
  output_dir: "runs"
  display_width: 640
  display_height: 360
  default_forward_speed: 60.0

video_file:
  fallback_fps: 25.0
```

### Configuration Validation Rules (enforced in `load_config`)
- `car.ip` and `car.rtsp_url` MUST be non-empty strings; `car.control_port` in `1..65535`; `car.connect_timeout_s > 0`; `car.rtsp_transport` MUST be `"udp"` or `"tcp"`; `car.rtsp_buffer_size >= 1`; `car.rtsp_substream_candidates` MUST be a list of non-empty strings; `car.rtsp_ffmpeg_options` MUST be a string.
- `protocol.base_packet_hex` MUST decode to exactly 16 bytes; all offsets (`steering_offset`, `throttle_offset`, `checksum_offset`, every entry in `checksum_input_offsets`) MUST be valid indices in `0..15`.
- `steering`: `0 <= min_byte < center_byte < max_byte <= 255`; `0 < step_percent <= 50.0`.
- `throttle`: `0 <= stop_byte <= 255`; `0 <= forward_min_offset <= forward_max_offset <= 127`; `0 <= reverse_test_offset <= 127`; resulting forward and reverse bytes must stay within `0..255`.
- `safety`: `heartbeat_interval_s > 0`; `watchdog_timeout_ms > 0`; `stop_burst_count >= 1`; `stop_burst_interval_s >= 0`.
- `battery`: `0 < full_until_minutes < medium_until_minutes`.
- `smoke_test`: `default_clip_duration_s > 0`; `display_width > 0`; `display_height > 0`; `0 < default_forward_speed <= 100.0`.
- `video_file.fallback_fps > 0`.

---

## 3. State Transitions

### `PhysicalCarBackend` Lifecycle & Safety State Machine

```text
  CLOSED
    │  open() succeeds (RTSP opened, grabber & control threads started)
    ▼
  OPEN_ARMED ◄──── clear_emergency_stop() [only if RTSP stream is healthy]
    │   │
    │   ├── emergency_stop() called ───────────────► ESTOPPED
    │   │   (dispatches stop burst, zeroes cmd)        │
    │   │                                              │
    │   └── frame_age_ms > watchdog_timeout_ms         │
    │       or stream disconnect / capture error ──► FAULTED_STOPPED
    │       (latches fault_reason, dispatches burst)   │
    │                                                  │
    └──────────────────── close() / __exit__() ────────┴──► CLOSED
                          (always dispatches stop burst, joins threads, releases resources)
```

**Invariants**:
- While in `ESTOPPED` or `FAULTED_STOPPED`, `send_command()` and `send_reverse_smoke_test()` refuse to apply non-zero throttle and keep sending neutral stop (`wheel=50.0, speed=0.0`).
- `close()` is idempotent and guaranteed to send the stop burst before closing the UDP transport.

### `BatteryMonitor` State Machine

```text
  FULL ──(elapsed >= full_until_minutes)──► MEDIUM ──(elapsed >= medium_until_minutes)──► EMPTY
    ▲                                          │                                           │
    └──────────────────────────────── reset() ─┴───────────────────────────────────────────┘
```

- When an optional `telemetry_provider: Callable[[], BatteryLevel | None]` returns a non-`None` value, that reading overrides the runtime estimate; returning `None` falls back to runtime estimation.
