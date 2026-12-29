# Guide: Every Tool in Detail

The short version is in the [README](../README.md), and the reasons behind the structure are in the [design](design.md).

- [Project status](#project-status)
- [Architecture](#architecture-overview-hexagonal--ports--adapters)
- [Connecting to the car](#connecting-to-the-physical-rc-car-verified-defaults)
- [Setup and tools](#setup-and-tools)
- [Web cockpit and driving versions](#6-web-cockpit-pc-and-phone)
- [Analysing a run](#7-what-happened-in-that-run)

## Project Status

| Part | What exists | Status |
|---|---|---|
| Car connection | control protocol, low-delay video, automatic stop, battery estimate, `scripts/hardware_smoke_test.py` | works on the real car |
| Seeing and driving | lane detection for any contrasting colours, PID steering, speed control, overlay | works on the real car |
| Recording | `original.mp4`, `overlay.mp4`, `telemetry.csv` for every run | works |
| Simulator | drives on photos of the four real boards ([review](simulator_review.md)) | works |
| Tuning and benchmark | `scripts/tune_simulator.py`, `scripts/run_simulator.py` | works |
| Web page for PC and phone | simulator, real car, recordings | works, also with the real car: the camera counted the laps live. Phone sizes were checked in a browser, not on a real phone |
| Track map | learns the track in the first lap and draws it | drawn only; steering with it was tried only in the simulator |

Known gaps: battery times are estimates, not measurements, and in one room with stronger lamps version 6 lost the line; the cause is not known.

## Architecture Overview (Hexagonal / Ports & Adapters)

The same detector and controller run on three interchangeable sources: a recorded video, the simulator, or the real car. For each picture:
read it, find the lane, compute steering and speed, send the command. Drawing, recording and the web page run afterwards, so they cannot
delay the car.

```mermaid
flowchart LR
    subgraph sources [One of three sources]
        V[Recorded video]
        S[Simulator]
        C[Real car: camera over Wi-Fi]
    end
    sources -->|picture| D[Lane detector]
    D -->|distance from the line, turn ahead| P[PID steering and speed]
    P -->|wheel and speed, 0 to 100| A[Simulator physics or car over UDP]
    P -.->|afterwards, in other threads| O[Drawing the line and gauges]
    O -.-> R[Recorder: two videos and a CSV]
    O -.-> W[Web page on PC or phone]
    D -.-> M[Track map and lap counter]
```

Solid arrows are the driving loop; dotted arrows never hold it up.

```text
configs/                           # All tunable numbers; no thresholds in the code
sim_tracks.yaml                    # The boards of the simulator
tracks/                            # Photos of these boards
src/autonomous_rc/
├── config.py                      # Typed YAML loader + strict validation
├── pipeline.py                    # AutonomousPipeline: the same loop for every backend
├── core/                          # FramePacket, ControlCommand, and the CarBackend interface
├── perception/                    # Lane detection, yellow line and gauges, mini-map drawing
├── control/                       # PID steering, speed control, model of the car's delay
├── backends/                      # Real car, video file
├── simulation/                    # Simulator backend: physics, camera renderer, boards
├── hardware/                      # UDP protocol, RTSP video, battery estimate
├── mapping/                       # Track map, motion measured from pictures, lap counter
├── recording/                     # Background writer for the three files of a run
└── web/                           # Web server, drive session, recordings gallery, page
scripts/
├── run_web.py                     # Web page: simulator, real car, recordings
├── run_live.py                    # Real car from the command line
├── run_simulator.py               # Simulator and benchmark
├── tune_simulator.py              # Automatic parameter search
├── run_tests.py                   # All tests, several files at a time
├── run_video_pipeline.py          # Recorded videos and images
├── analyze_run.py                 # What happened in a recorded run
├── hardware_smoke_test.py         # First check of a car
└── calibrate_car.py               # Measure the car with raw control bytes
tests/                             # Unit tests, and tests on real videos and images
```

## Connecting to the Physical RC Car (Verified Defaults)

The protocol was verified against `reference/my-car-control` (gitignored):
- **Wi-Fi**: Power on the car and join its roof camera hotspot (typically `FPV-XXXX`).
- **Car IP**: `172.16.11.1`
- **Control Port**: `UDP 23458` (16-byte packet, steering byte offset `9`, throttle byte offset `10`, XOR checksum of bytes `9..11` at offset `14`, ~20 Hz keep-alive heartbeat, no battery telemetry).
- **Video Stream**: `rtsp://172.16.11.1/live/ch00_1` (sanity-check in VLC via *Media -> Open Network Stream*).

---

## Setup and Tools

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run Offline Tests (No Car Required)
```powershell
pytest tests/unit tests/integration -v
```
The unit tests need no car and no videos. Most integration tests use recordings from `reference/` and `runs/`, which are not in the repository, and are skipped without them.

### 3. Probe Available RTSP Sub-Streams (Optional, Safe — No Drive Commands)
After connecting to the car's Wi-Fi:
```powershell
python scripts/hardware_smoke_test.py --probe-streams
```
If a lower-resolution stream opens cleanly, update `car.rtsp_url` in `configs/config.yaml` for lower end-to-end latency.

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

If steering or throttle moves opposite to the key pressed, press `X`, set `steering.invert: true` or `throttle.invert: true` in `configs/config.yaml`, and re-run.

---

### 5. Process a Recorded Video or Image
Process any FPV video or still track image and generate synchronized `original.mp4`, `overlay.mp4`, and `telemetry.csv` (`time,frame,wheel,speed`) under `runs/`:
```powershell
python scripts/run_video_pipeline.py --list-profiles
python scripts/run_video_pipeline.py --video reference/videos/2026110811243200.mp4
python scripts/run_video_pipeline.py --video reference/videos/4.mp4
python scripts/run_video_pipeline.py --image tracks/board_4_pink.jpeg
```
Add `--show` for a live preview window or `--no-record` to print throughput/detection stats only.

### 6. Web Cockpit (PC and Phone)
```powershell
python scripts/run_web.py             # simulator and real car
python scripts/run_web.py --dry-run   # real camera, but no drive command is ever sent
```
Open the printed `PC` address, or the `Phone` address from a phone on the same Wi-Fi (allow Python through the Windows firewall if asked). No internet or extra packages are needed. The default config is `configs/config.live_v6.yaml`, otherwise the newest proven one that exists; choose another version in the advanced panel while the car is stopped (the active one is shown at the top of the drive screen). The panel also switches the track map on and off and shows failed Wi-Fi sends.
- **Speed limit (slider):** it cuts the throttle off and does not scale it, so turns keep their throttle until the limit is below what they need. 100 % is byte 175 for versions 4, 6 and 7, and their slider starts at 45 % (byte 155). Version 8 limits itself: its slider starts at 100 % and can stay there. Leave it at 100 % for versions 1, 2, 3 and 5: they are slow by themselves, and below about 60 % the real car can stall in turns.
- **Versions:** the advanced panel offers 8, 7, 6, 5 and 3. `--config` selects any file. After adding a config or updating the code, restart `run_web.py`.

| Config | Turns / straights, highest byte | What it is | Real car |
|---|---|---|---|
| `configs/config.live_v8.yaml` | 157, falls to 152 in hairpins / 160 | experimental, **not recommended for a race**: v7 that slows down by itself when a turn is long, meant as one setting for every board. Leave the slider at 100 %. **Clockwise only** | 27 Dec 2026: 6 laps in 60 s on the long white board, best lap 8.5 s. Left two new 70 x 100 cm boards in tight left turns, after 12 s and 9 s |
| `configs/config.live_v7.yaml` | 157 / 164 | v6 with a detector that keeps up with higher speed; braking by the distance it sees. **Clockwise only.** Raise the slider in steps: 45 %, 55 %, 100 % | twice at 45 %: first 6 laps and left the lane twice; after the fix 7 laps in 60 s, touched the outer line once. Long white board at 60 %: 6.8 laps, stayed in the lane. Pink board 4 at 45 %: 5.8 laps, but crossed the outer line three times after a hairpin, so use v6 there |
| `configs/config.live_v6.yaml` (default) | 152 / 160 | calm steering that looks 20 cm ahead; full speed from 60 % on the slider | **recommended.** Six full runs, 27 Dec 2026, among them 5 laps in 60 s on pink board 4 and 6 on a simpler pink board. In another room it lost the line in all three runs; the cause is not known (stronger lamps, other boards and a tilted camera at the same time) |
| `configs/config.live_v5.yaml` | 149 / 149 | v3 with later turn-in, because v3 cut over the inner line at both hairpins | three runs of 50 to 60 s, 27 Dec 2026 |
| `configs/config.live_v4.yaml` | 149 / 175 | v3 with more throttle on straights | not driven |
| `configs/config.live_v3.yaml` | 149 / 149 | wide turn entry, early braking | three full runs and shorter ones |
| `configs/config.live_v1.yaml`, `configs/config.live_v2.yaml`, `configs/config.tuned.yaml` | up to 148 (v1, v2) | older versions, kept to look at old runs | v2: one full run |

- **Board numbers:** the simulator tracks carry the numbers written on the boards: 1 (`white_70x100_b`), 2 (`white_70x100_a`), 4 (`pink_70x100`); `--track 1` works too. The long white board has no number.
- **Board colour:** detected automatically; there is nothing to choose.
- **Keys:** `SPACE` start/pause, `X` ESTOP, `+`/`-` speed cap. Leaving the cockpit, closing the page or reloading it ends the drive. If the browser disappears without a word (crash, dead phone), a real car is stopped after about 2 s and the drive is closed after 20 s. A drive left open on another device can be closed from the setup page.
- **Safety:** the session always opens PAUSED. A real car also pauses when the controlling browser is silent for 2 seconds or the lane is lost.
- **START** of a new race runs a 3 s traffic light in the browser. Nothing is sent before green; a second press, ESTOP or leaving the page cancels it. Going on after a pause needs no light. The 60 s clock starts at green.
- **Laps** of the simulator come from its ground truth. On the real car the camera counts them: one more full turn, and the view of the starting place is back (`mapping/lap_counter.py`). On two drives checked against a film from above it found every lap, each time within 0.2 s. A lap is announced up to about a second after it ended; its time is that of the pass itself. This uses the motion measured for the track map, so with the map switched off only the `LAP` button counts; the button also adds a lap the camera missed.
- **Picture:** the browser draws lane marks and map itself over the plain camera picture, so they are sharp on any screen. The marks travel with the picture they belong to (`/stream/drive`).
- **Sounds and animations** are made in the browser (no files) and never delay a command; `MUTE` is on the home and drive screens.
- **Speed %** is the command sent to the car, not a measured speed.
- **Track map (shown by default):** every drive learns the track during the first lap and draws a mini-map (white: borders, yellow: planned racing line, orange: the car) into the live view and `overlay.mp4`; steering is untouched, and the map runs in its own low-priority process so that it cannot delay the car. The button in the advanced panel switches it off and on, also while driving; `--map off` starts without it. `--map assist` also lets the map lean the car toward the racing line ahead (at most 8 % wheel) and slow it before turns. Assist stays off (mini-map only) when the first lap misses its own start by more than 25°, 12 cm or 10 % in scale (`mapping.max_closure_*`). Recorded runs save these numbers, the steering centre and the reason for a block under `mapping` in `run_meta.json`. The camera always wins: as soon as the picture contradicts the map, its influence drops to 0 (`RELOCKING`). The same option exists in `run_live.py` and in `run_simulator.py`, which shows the map only with `--record` or `--show`. With `mapping.visual_odometry` (on in `configs/config.live_v5.yaml`) turning and distance are measured in the camera pictures instead of being computed from the commands, since the car has no wheel sensor. Replaying the real run of 27 December, the first lap then misses its own start by 8 cm instead of 28 cm. The map is relearned on every START. The drawn map has run in real drives; steering with it was tried only in the simulator.
- **Video speed:** the car's stream announces 30 pictures a second but sends about 25. Recordings use the measured rate. Real-car videos up to and including the drives of 27 December 2026 have the announced rate and play about 20 % too fast; their `telemetry.csv` has the right times.
- Recorded races are saved under `runs/` and appear in the gallery (`--runs-dir` selects another folder).

### 7. What Happened in That Run?
```powershell
python scripts/analyze_run.py                  # newest runs/live_* folder
python scripts/analyze_run.py runs/<run>       # any recorded run
```
Prints lane state shares, frame rate and stalls, Wi-Fi send failures, how long the wheel was pinned left/right, zigzag, and the 3 most critical moments with their time. It also saves a new `debug_sheet.png` in the run folder with the frames around those moments (existing files are never overwritten; `--no-sheet` skips it).
- **Source:** `diagnostics.csv` when the run has one. Older runs are labelled `re-detected`: the current lane detector is run again over `original.mp4`, so it may differ from what the car saw. Line crossings always come from `original.mp4`; they mean that a solid line passed under the nose, so confirm them on the sheet.
- **Overhead video:** put it in the run folder as `overhead.mp4` (or `.mov`, ...) and its frames appear below the car view. The sync is an estimate from the first motion; correct it with `--overhead-offset SECONDS` (overhead time minus telemetry time).
