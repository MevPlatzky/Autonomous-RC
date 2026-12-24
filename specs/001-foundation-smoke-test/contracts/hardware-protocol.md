# Hardware Protocol Contract: Tech FPV Wi-Fi RC Car

**Feature**: `001-foundation-smoke-test`  
**Date**: 2026-12-24  
**Source of Truth**: Verified against `reference/my-car-control/beginner_car_control.py` and `reference/my-car-control/README.md`

---

## 1. Network Endpoints (Defaults in `config.yaml`)

| Parameter | Default Value | Protocol | Notes |
|-----------|---------------|----------|-------|
| Car Wi-Fi AP | Car roof module hotspot (e.g., `FPV-XXXX`) | 802.11 Wi-Fi | Host computer joins car's AP directly. |
| Car IP | `172.16.11.1` | IPv4 | Overridable via `car.ip`. |
| Control Port | `23458` | UDP (one-way) | Fire-and-forget; no ACK, no battery telemetry. |
| Video Stream | `rtsp://172.16.11.1/live/ch00_1` | RTSP | Independently testable in VLC Media Player. |

---

## 2. 16-Byte UDP Control Packet Layout

Base template (`protocol.base_packet_hex`):

```text
Offset:  00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15
Hex:     ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99
Role:    [----- constant header ---] ST TH B11[pad] CS EF
```

| Offset | Field | Value / Formula |
|--------|-------|-----------------|
| `0..8` | Header | Fixed `ca 47 d5 00 00 00 00 00 66` |
| `9` | `steering` (`ST`) | `0..255` (`0x80` = 128 center) |
| `10` | `throttle` (`TH`) | `0..255` (`0x80` = 128 stop) |
| `11` | Constant (`B11`) | Fixed `0x80` (included in checksum) |
| `12..13` | Reserved | Fixed `0x00 0x00` |
| `14` | `checksum` (`CS`) | `packet[9] ^ packet[10] ^ packet[11]` |
| `15` | End marker (`EF`) | Fixed `0x99` |

Checksum invariant check on neutral base packet:
`0x80 ^ 0x80 ^ 0x80 = 0x80` (matches offset `14` in `BASE_PACKET`).

---

## 3. Canonical-to-Byte Mapping Equations

### Steering (`wheel ∈ [0.0, 100.0]`, default `center=128, min=64, max=192`)

1. `w = clamp(wheel, 0.0, 100.0)`
2. `norm = (w - 50.0) / 50.0` (yields `[-1.0, +1.0]`)
3. If `steering.invert` is `true`: `norm = -norm`
4. If `norm < 0`: `raw = round(center_byte + norm * (center_byte - min_byte))`
   Else: `raw = round(center_byte + norm * (max_byte - center_byte))`
5. Return `clamp(raw, min_byte, max_byte)`

| Input `wheel` | `invert=false` | `invert=true` |
|---------------|----------------|---------------|
| `0.0` (full left) | `64` (`0x40`) | `192` (`0xC0`) |
| `50.0` (straight) | `128` (`0x80`) | `128` (`0x80`) |
| `100.0` (full right) | `192` (`0xC0`) | `64` (`0x40`) |

### Throttle (`speed ∈ [0.0, 100.0]`, default `stop=128, fwd_min=6, fwd_max=10, rev_test=10`)

Let `sign = -1 if throttle.invert else +1`.

- **Autonomous/normal forward (`speed`)**:
  1. `s = clamp(speed, 0.0, 100.0)`
  2. If `s == 0.0`: return `stop_byte` (`128`)
  3. `offset = forward_min_offset + (s / 100.0) * (forward_max_offset - forward_min_offset)`
  4. Return `clamp(round(stop_byte + sign * offset), 0, 255)`
- **Smoke-test reverse (`map_reverse_smoke_test()`)**:
  - Return `clamp(round(stop_byte - sign * reverse_test_offset), 0, 255)`

| Mode / Input | `invert=false` | `invert=true` |
|--------------|----------------|---------------|
| `speed = 0.0` (stop) | `128` (`0x80`) | `128` (`0x80`) |
| `speed = 50.0` | `136` (`0x88`) | `120` (`0x78`) |
| `speed = 100.0` (max gentle fwd) | `138` (`0x8A`) | `118` (`0x76`) |
| Reverse smoke test | `118` (`0x76`) | `138` (`0x8A`) |

---

## 4. Timing & Safety Protocol

- **Heartbeat keep-alive**: Re-send the active 16-byte UDP packet every `50 ms` (`20 Hz`) while `OPEN_ARMED`.
- **Fail-safe watchdog timeout**: If no fresh video frame arrives for `> 500 ms` (or stream disconnects), transition to `FAULTED_STOPPED` and immediately send the stop burst.
- **Stop-and-center burst**: Transmit `steering = center_byte (0x80), throttle = stop_byte (0x80)` **10 times** spaced `50 ms` apart (~0.5 s total) on Emergency Stop, watchdog fault, and backend close.

---

## 5. Ultra-Low-Latency RTSP Stream Contract

- **OpenCV/FFmpeg environment options (`OPENCV_FFMPEG_CAPTURE_OPTIONS`)**:
  ```text
  rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0
  ```
  - `rtsp_transport;udp` avoids TCP head-of-line blocking spikes (switchable to `tcp` in `config.yaml` if firmware blocks UDP RTSP).
  - `fflags;nobuffer`, `flags;low_delay`, `max_delay;0`, and `reorder_queue_size;0` disable FFmpeg demuxer/decoder frame buffering.
- **OpenCV buffer cap**: `CAP_PROP_BUFFERSIZE = 1` (from `car.rtsp_buffer_size`).
- **Latest-Frame-Only ingestion**: A continuous background capture thread drains frames and overwrites a single slot, discarding stale frames so Buffer Bloat cannot accumulate.
- **Sub-stream probing**: Candidate URLs in `car.rtsp_substream_candidates` (default `ch00_1`, `ch00_0`, `ch01_1`) can be probed via `--probe-streams` to identify whether the car exposes a lower-resolution, lower-latency stream for autonomous driving.
