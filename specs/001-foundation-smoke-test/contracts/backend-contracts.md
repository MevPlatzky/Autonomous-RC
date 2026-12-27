# Backend & Hardware Component Contracts

**Feature**: `001-foundation-smoke-test`  
**Date**: 2026-12-24  
**Spec**: [spec.md](../spec.md)

This document defines the public Python interfaces separating core domain contracts, wire-level hardware modules, and concrete backend adapters.

---

## 1. Core Contracts (`src/autonomous_rc/core/interfaces.py`)

### `FrameSource(ABC)`
Read-only source of canonical `FramePacket` objects.

| Method | Signature | Behavior |
|--------|-----------|----------|
| `open` | `open(self) -> None` | Initializes the underlying stream or file. Raises `FileNotFoundError` / `ConnectionError` / `RuntimeError` with actionable diagnostics on failure. |
| `read_frame` | `read_frame(self) -> FramePacket \| None` | Returns the next available `FramePacket`, or `None` on end-of-stream (for files) / when no frame is ready (if closed). |
| `get_metadata` | `get_metadata(self) -> VideoMetadata` | Returns native resolution, FPS (with fallback if container reports `<= 0`), and frame count (`None` for live streams). |
| `close` | `close(self) -> None` | Idempotently releases video resources and stops background capture if any. |

### `Actuator(ABC)`
Command sink accepting canonical `ControlCommand` outputs.

| Method | Signature | Behavior |
|--------|-----------|----------|
| `send_command` | `send_command(self, command: ControlCommand) -> None` | Clamps `command` to canonical `[0.0, 100.0]` bounds and applies/records it. Never raises for normal out-of-range numeric values; raises `ValueError` for `NaN`/non-finite inputs. |
| `emergency_stop` | `emergency_stop(self) -> None` | Immediately halts motion and centers steering (`wheel=50.0, speed=0.0`). |

### `CarBackend(FrameSource, Actuator, ABC)`
Unified composite interface implemented by `VideoFileBackend`, `PhysicalCarBackend`, and future `SimulatorBackend`.

| Method | Signature | Behavior |
|--------|-----------|----------|
| `get_battery_status` | `get_battery_status(self) -> BatteryLevel` | Returns `BatteryLevel.FULL`, `BatteryLevel.MEDIUM`, or `BatteryLevel.EMPTY`. |
| `__enter__` | `__enter__(self) -> Self` | Calls `open()` and returns `self`. |
| `__exit__` | `__exit__(self, exc_type, exc_val, exc_tb) -> None` | Always calls `close()` (which guarantees safe stop on `PhysicalCarBackend`), even when an exception occurred. |

---

## 2. Isolated Hardware Layer (`src/autonomous_rc/hardware/`)

### `UdpTransport(Protocol)` (`protocol.py`)
Injection seam enabling offline unit testing with a mock transport.

| Method | Signature | Behavior |
|--------|-----------|----------|
| `send` | `send(self, payload: bytes, address: tuple[str, int]) -> None` | Sends raw packet bytes to `(ip, port)`. Production implementation wraps `socket.socket(AF_INET, SOCK_DGRAM)`. |
| `close` | `close(self) -> None` | Closes underlying socket safely (idempotent). |

### `UdpCommandClient` (`protocol.py`)
Encodes canonical commands and sends 16-byte UDP packets using `UdpTransport`.

- Constructor: `(config: AppConfig, transport: UdpTransport | None = None, sleep_fn: Callable[[float], None] = time.sleep)`
- Key methods:
  - `map_steering(wheel: float) -> int`
  - `map_throttle(speed: float) -> int`
  - `map_reverse_smoke_test() -> int`
  - `build_packet(steering: int, throttle: int) -> bytes` (16 bytes with XOR checksum)
  - `send_raw(steering: int, throttle: int) -> bytes` (returns payload sent for easy inspection/logging)
  - `send_command(command: ControlCommand) -> tuple[RawDriveCommand, bytes]`
  - `send_stop_burst() -> list[bytes]` (sends `stop_burst_count` neutral-stop packets separated by `stop_burst_interval_s`)
  - `close() -> None`

### `LatestFrameGrabber` & Stream Helpers (`rtsp_reader.py`)
Low-latency OpenCV/FFmpeg RTSP helpers plus dedicated background thread continuously draining `VideoCapture` into a single **Latest-Frame-Only** slot (discarding stale frames to prevent Buffer Bloat).

- Helper functions:
  - `build_ffmpeg_capture_options(transport: str, extra_options: str) -> str`: Validates `transport` (`"udp"` or `"tcp"`), prefixes `rtsp_transport;<transport>`, and joins `extra_options` (deduplicating any existing `rtsp_transport` key) into the `OPENCV_FFMPEG_CAPTURE_OPTIONS` format.
  - `probe_rtsp_streams(urls: list[str], rtsp_transport: str = "udp", ffmpeg_options: str = ..., buffer_size: int = 1, probe_seconds: float = 1.5, capture_factory: Callable[[str], Any] | None = None, clock: Callable[[], float] = time.monotonic) -> list[StreamProbeResult]`: Opens each candidate URL briefly with low-latency flags, reads frames up to `probe_seconds`, and returns measured resolution/FPS (or error string).
- Constructor: `(source: str, capture_factory: Callable[[str], Any] | None = None, clock: Callable[[], float] = time.monotonic, connect_timeout_s: float = 5.0, rtsp_transport: str = "udp", ffmpeg_options: str = "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0", buffer_size: int = 1)`
- Key methods / properties:
  - `start() -> None` (applies `OPENCV_FFMPEG_CAPTURE_OPTIONS`, opens `cv2.VideoCapture(source, cv2.CAP_FFMPEG)` when using default factory, sets `CAP_PROP_BUFFERSIZE = buffer_size`, waits up to `connect_timeout_s` for first frame or raises `ConnectionError`)
  - `get_latest() -> FramePacket | None` (returns freshest `FramePacket` without blocking on old buffered frames)
  - `wait_for_new_frame(last_frame_idx: int, timeout_s: float = 0.1) -> FramePacket | None`
  - `frame_age_ms() -> float` (milliseconds since last received frame using `clock`)
  - `is_connected -> bool`
  - `last_error -> str | None`
  - `get_metadata() -> VideoMetadata`
  - `stop() -> None` (joins reader thread and releases capture idempotently)

### `BatteryMonitor` (`battery.py`)
Discrete battery level estimator with future telemetry hook.

- Constructor: `(config: BatteryConfig, clock: Callable[[], float] = time.monotonic, telemetry_provider: Callable[[], BatteryLevel | None] | None = None)`
- Key methods:
  - `start() -> None` / `pause() -> None` (tracks active operating runtime)
  - `elapsed_minutes() -> float`
  - `status() -> BatteryLevel` (`FULL` / `MEDIUM` / `EMPTY`)
  - `reset() -> None` (resets accumulated runtime to `0.0` → `FULL`)

---

## 3. Concrete Backends (`src/autonomous_rc/backends/`)

### `PhysicalCarBackend(CarBackend)` (`physical.py`)
Composes `UdpCommandClient`, `LatestFrameGrabber`, and `BatteryMonitor` with a single 20 Hz heartbeat + > 500 ms watchdog thread.

- Constructor: `(config: AppConfig, udp_client: UdpCommandClient | None = None, grabber: LatestFrameGrabber | None = None, battery_monitor: BatteryMonitor | None = None, clock: Callable[[], float] = time.monotonic, sleep_fn: Callable[[float], None] = time.sleep)`
- Additional methods / properties (beyond `CarBackend`):
  - `send_reverse_smoke_test(wheel: float = 50.0) -> None` (manual smoke-test reverse only; does not alter autonomous `ControlCommand` contract; ignored when faulted/estopped)
  - `clear_emergency_stop() -> bool` (re-arms from `ESTOPPED` to `OPEN_ARMED` only if the video stream is connected and not faulted; returns `True` if re-armed)
  - `reset_battery() -> None` (delegates to `BatteryMonitor.reset()`)
  - `is_faulted -> bool`, `is_estopped -> bool`, `fault_reason -> str | None`
  - `last_command -> ControlCommand`, `last_raw_command -> RawDriveCommand`
  - `frame_age_ms() -> float`
- Safety contract:
  - Heartbeat thread ticks every `safety.heartbeat_interval_s` (`0.05 s`).
  - If `frame_age_ms() > safety.watchdog_timeout_ms` (`500.0 ms`) or `not grabber.is_connected`, transitions to `FAULTED_STOPPED`, stores `fault_reason`, resets command to `ControlCommand.stop()`, and sends `send_stop_burst()`.
  - `close()` stops the heartbeat thread, sends `send_stop_burst()`, pauses `BatteryMonitor`, stops `LatestFrameGrabber`, and closes `UdpCommandClient`.

### `VideoFileBackend(CarBackend)` (`video_file.py`)
Offline playback backend for `.mp4` FPV recordings.

- Constructor: `(video_path: str | Path, fallback_fps: float = 25.0)`
- Key behaviors:
  - `open()` validates file existence and readability; raises `FileNotFoundError` if path does not exist or `RuntimeError` if container fails to open.
  - `read_frame()` returns sequential `FramePacket` with monotonic `frame_idx` (`0, 1, 2, ...`) and `timestamp = frame_idx / fps`, returning `None` cleanly on EOF or corrupted tail frame.
  - `send_command(command)` clamps and stores `last_command` with zero hardware side effects.
  - `emergency_stop()` stores `ControlCommand.stop()` as `last_command`.
  - `get_battery_status()` always returns `BatteryLevel.FULL` (offline replay is not battery-constrained).
  - Exposes `last_command -> ControlCommand` for consumer verification.
