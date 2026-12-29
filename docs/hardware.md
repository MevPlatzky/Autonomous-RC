# Car, Camera and Tracks: What We Measured

Facts about the hardware that the program relies on. They were part of the requirements document before.
How the car is driven with them is in the [guide](guide.md).

## Control protocol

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

## Findings on our car

Recorded on the project's physical Wi-Fi FPV RC car on 2026-12-24:

- **Available RTSP Stream**: Only `rtsp://172.16.11.1/live/ch00_1` is exposed. Candidate sub-streams `ch00_0` and `ch01_1` both return `454 Session Not Found`. Keep `car.rtsp_url` set to `ch00_1`.
- **Resolution & Effective Frame Rate**: Native resolution is **`1280 x 720`**. Sustained effective recording rate is **~25.3 FPS** (`127` frames in `5.02 s`, `runs/smoke_test_20261224_172830/sample.mp4`), compared to ~`39.1–39.6 FPS` reported during short initial `--probe-streams` bursts / SDP negotiation. Timing and simulator therefore use about 25 FPS.
- **Control Polarity & Safety**: Default `steering.invert: false` and `throttle.invert: false` match physical `W`/`S` and `A`/`D` motion. Emergency Stop (`X`) and Re-arm (`E`) were verified working on hardware.
- **Asymmetric Steering Geometry**: The first test found the car straight at byte 128; later calibration on the floor corrected this to **113**. Right turns are noticeably sharper than left turns: radius about 10 cm against 15-16 cm at full lock, measured on films of runs on 27 December 2026. `configs/config.yaml` and `UdpCommandClient.map_steering()` expose separate `steering.left_max_offset` and `steering.right_max_offset` limits so right deflection can be tuned independently without shifting neutral.
- **Battery Capacity**: Physical battery is **LiPo 3.7V 100mAh (0.37Wh)** — modest capacity under simultaneous Wi-Fi video streaming and motor load. Default runtime thresholds (`battery.full_until_minutes` / `medium_until_minutes`) are **provisional unmeasured estimates** until a real discharge cycle is timed empirically.
- **Throttle Deadzone & Safe Speed Cap**: During hardware testing, byte `0x8A` (`138`, ~8% above neutral `128`) moved the car very slowly. The settings have a throttle deadzone (`min_effective_byte`) and a bounded safe effective upper throttle limit in `configs/config.yaml` so normalized autonomous `speed` in `(0, 100]` yields smooth, controllable motion while `speed = 0.0` always maps strictly to `stop_byte` (`128`).
- **RTSP-over-UDP Stability & Packet Loss Risk (CRITICAL)**: During a second capture (`runs/smoke_test_20261224_172855/sample.mp4`), severe RTP packet loss (`RTP: PT=60: bad cseq`, H.264 decode errors `cbp too large` / `error while decoding MB`) stalled video delivery to `2` frames in `7.53 s` (`0.27 FPS`). What follows from it:
  1. Keep the two-step stall handling active: neutral after 0.3 s, latched fault after 3.5 s.
  2. Not measured yet: whether `car.rtsp_transport: "tcp"` is steadier than `"udp"`, and how much delay it adds.
- **Camera Geometry & Optical Analysis (`runs/smoke_test_20261224_172830/sample.mp4`)**:
  - *Pitch & ROI*: Low camera mount with near-horizontal pitch; usable road/surface occupies roughly the **lower 40–45%** of the frame while the upper 55–60% is background clutter.
  - *Lens Distortion*: Noticeable wide-angle barrel distortion (wide horizontal FOV helps spot upcoming turns early; straight edges curve slightly near frame borders).
  - *Exposure & Sharpness*: Well-exposed indoor luminance (`mean=102.7/255`, `std=44.9`, `dark<25=5.9%`, `clipped>235=0.7%`, `Laplacian var=969.7`) with mild specular sheen on smooth surfaces.
  - *Image Orientation (Verified — No Horizontal Mirroring)*: Direct playback of `runs/smoke_test_20261224_172830/sample.mp4` in VLC confirmed there is **no** horizontal mirroring (the earlier visual confusion came solely from an oblique laptop screen angle and glare). Frames MUST NOT be horizontally flipped (`flip_horizontal` is not needed).

## Films and tracks we worked with

Verified media inspected under `reference/images/`, `reference/videos/`, and `runs/` on 2026-12-24:

- **Track Type B — Small 70 × 100 cm White Poster Board [PRIMARY FOCUS]** (`4.mp4`–`8.mp4` at `848×478`, `~25 FPS`, `24–60 s`; **`dolev1.mp4`** at `848×478`, `20.00 FPS`, `1387` frames / `69.3 s`, `Black-Hat p98=84.0`; overhead reference in `reference/images/2.jpeg`, `7.jpeg`, `TPP_view.mp4`): Tight `70 × 100 cm` layout with short straights and sharp hairpin/S-turns; white road with solid black lane edges and hand-drawn dashed black centerline (`dark_on_light`); dark/grey floor outside the poster edge enters the lower ROI in tight turns.
- **Track Type C — Small 70 × 100 cm Pink Poster Board [PRIMARY FOCUS]** (**`dolev0.mp4`** at `848×478`, `20.00 FPS`, `1377` frames / `68.8 s`, office lighting, `ROI_BGR=(133,115,176)`, `HSV=(170,100,176)`, `Black-Hat p98=75.5`; overhead reference in `reference/images/1.jpeg`): Tight `70 × 100 cm` layout; pink road with solid black lane edges and dashed black centerline (`dark_on_light`). Empirical Black-Hat contrast matches Track Type B closely, enabling a single unified luminance pipeline without hardcoded pink color masks.
- **Track Type A — Large Printed Dark Mat [SECONDARY BACKUP ONLY]** (`2026110811243200.mp4`, `2026110811251900.mp4`, `2026110811270800.mp4`; `1920×1080`, `~25 FPS`, `28–36 s`; overhead reference in `demo1.mp4`, `demo2.mp4`): Unlikely to appear in competition; kept only as a clean backup profile via unified grayscale inversion (`255 - gray`) + Black-Hat without compromising the primary `70 × 100 cm` white/pink boards.
- **Non-Track / Non-FPV Clips**: `TPP_view.mp4` (`576×1024`, `30 FPS`, overhead phone view), `demo1.mp4`/`demo2.mp4` (`848×478`, `30 FPS`, classroom third-person demos), `reference/my-car-control/video/20260629103348.mp4` (`1920×1080`, `25 FPS`, lab floor without track), and `runs/smoke_test_20261224_172830/sample.mp4` (`1280×720`, `25.3 FPS` effective, stationary desk capture) — useful for graceful no-lane fallback and resolution/FPS handling tests.

