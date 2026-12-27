# Autonomous FPV RC Car ("The Amazing Race") — I2SE Ex4

A small Wi-Fi toy car with a camera on its roof drives laps on a poster-board track by itself. A program on a PC receives the live
picture, finds the dashed line in the middle of the lane, and sends steering (`wheel`) and throttle (`speed`) back to the car, 25 times
a second, with nobody touching the controls.

**The goal:** at least one lap in under 60 seconds without leaving the lane, and then as many laps as possible.

## Results

| Clockwise, 60 s | Real car, version 6 | Simulator, version 6 | Simulator, version 7 (experimental) |
|---|---|---|---|
| Board 4 (pink) | about 5.4 laps | 5.3 laps | 7.6 laps |
| Long white board | about 5.5 laps | 6.7 laps | 10.2 laps |
| Board 1 (white) | not driven | 5.4 laps | 7.8 laps |
| Board 2 (white) | not driven | 5.3 laps | 7.3 laps |

- Version 6 drove four full 60 s runs on the real car on 27 December 2026 without stopping. On board 4 it left the lane slightly at the
  exit of the second hairpin.
- Version 7 is faster, but has only been driven in the simulator so far. On board 2 it left the lane once, for half a second.
- Counter-clockwise driving is not reliable: both versions fail on the pink board.

All numbers and how they were measured: [docs/training_and_benchmark.md](docs/training_and_benchmark.md).

## Try It Without a Car

You need Windows, macOS or Linux with Python 3.10 or newer (tested on Windows 11 with Python 3.13).

```powershell
pip install -r requirements.txt
python scripts/run_web.py
```

Open the `PC` address it prints, choose the simulator and a board, and press **START**. The simulated car drives with exactly the same
program as the real one.

**The board photos are not in the repository.** The simulator needs `reference/images/1.jpeg`, `2.jpeg`, `7.jpeg` and `8.jpeg` from the course
material. Without them only the built-in dark track works, from the command line:

```powershell
python scripts/run_simulator.py --config config.live_v6.yaml --track dark_mat --direction cw --duration 60 --no-previews --show
```

## Project Status

| Part | What exists | Status |
|---|---|---|
| Car connection | control protocol, low-delay video, automatic stop, battery estimate, `scripts/hardware_smoke_test.py` | works on the real car |
| Seeing and driving | lane detection for any contrasting colours, PID steering, speed control, overlay | works on the real car |
| Recording | `original.mp4`, `overlay.mp4`, `telemetry.csv` for every run | works |
| Simulator | drives on photos of the four real boards ([review](docs/simulator_review.md)) | works |
| Tuning and benchmark | `scripts/tune_simulator.py`, `scripts/run_simulator.py` | works |
| Web page for PC and phone | simulator, real car, recordings | works; the lap counter and sounds are not yet tried with the real car |
| Track map | learns the track in the first lap and draws it | drawn only; steering with it was tried only in the simulator |

Known gaps: battery times are estimates, not measurements, and the light of the demo room has not been tested.

### Explicit Exclusions (Out of Scope for MVP)
- **No Reinforcement Learning (RL / Deep RL)**: Deterministic Computer Vision (OpenCV) + Closed-Loop Control (PID) only.
- **No Cybersecurity / Encryption / Auth**: No TLS, tokens, or packet encryption (course toy/game scope).
- **No Final-Project Extensions**: No YOLO object detection, multi-car overtaking, top-down webcam tracking, or external traffic-light apps.

---

## Architecture Overview (Hexagonal / Ports & Adapters)

The same detector and controller run on three interchangeable sources: a recorded video, the simulator, or the real car. For each picture:
read it, find the lane, compute steering and speed, send the command. Drawing, recording and the web page run afterwards, so they cannot
delay the car.

```text
config.yaml, config.live_v*.yaml   # All tunable numbers; no thresholds in the code
sim_tracks.yaml                    # The boards of the simulator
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
├── run_video_pipeline.py          # Recorded videos and images
├── analyze_run.py                 # What happened in a recorded run
├── hardware_smoke_test.py         # First check of a car
└── calibrate_car.py               # Measure the car with raw control bytes
tests/                             # 443 unit tests, 7 on real videos and images
```

---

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
The unit tests need no car and no videos. The integration tests use recordings from `reference/` and `runs/` and are skipped without them.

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

### 5. Process a Recorded Video or Image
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
Open the printed `PC` address, or the `Phone` address from a phone on the same Wi-Fi (allow Python through the Windows firewall if asked). No internet or extra packages are needed. The default config is `config.live_v6.yaml`, otherwise the newest proven one that exists; choose another version in the advanced panel while the car is stopped (the active one is shown at the top of the drive screen). The panel also switches the track map on and off and shows failed Wi-Fi sends.
- **Speed limit (slider):** it cuts the throttle off and does not scale it, so turns keep their throttle until the limit is below what they need. 100 % is byte 175 for versions 4, 6 and 7, and their slider starts at 45 % (byte 155). Leave it at 100 % for versions 1, 2, 3 and 5: they are slow by themselves, and below about 60 % the real car can stall in turns.
- **Versions:** the advanced panel offers 7, 6, 5 and 3. `--config` selects any file. After adding a config or updating the code, restart `run_web.py`.

| Config | Turns / straights, highest byte | What it is | Real car |
|---|---|---|---|
| `config.live_v7.yaml` | 157 / 164 | v6 with a detector that keeps up with higher speed; braking by the distance it sees. **Clockwise only.** Raise the slider in steps: 45 %, 55 %, 100 % | not yet |
| `config.live_v6.yaml` (default) | 152 / 160 | calm steering that looks 20 cm ahead; full speed from 60 % on the slider | four full runs, 27 Dec 2026 |
| `config.live_v5.yaml` | 149 / 149 | v3 with later turn-in, because v3 cut over the inner line at both hairpins | three runs of 50 to 60 s, 27 Dec 2026 |
| `config.live_v4.yaml` | 149 / 175 | v3 with more throttle on straights | not driven |
| `config.live_v3.yaml` | 149 / 149 | wide turn entry, early braking | three full runs and shorter ones |
| `config.live_v1.yaml`, `config.live_v2.yaml`, `config.tuned.yaml` | up to 148 (v1, v2) | older versions, kept to look at old runs | v2: one full run |

- **Board numbers:** the simulator tracks carry the numbers written on the boards: 1 (`white_70x100_b`), 2 (`white_70x100_a`), 4 (`pink_70x100`); `--track 1` works too. The long white board has no number.
- **Board colour:** detected automatically; there is nothing to choose.
- **Keys:** `SPACE` start/pause, `X` ESTOP, `+`/`-` speed cap. Leaving the cockpit stops the car.
- **Safety:** the session always opens PAUSED. A real car also pauses when the controlling browser is silent for 2 seconds or the lane is lost.
- **START** of a new race runs a 3 s traffic light in the browser. Nothing is sent before green; a second press, ESTOP or leaving the page cancels it. Going on after a pause needs no light. The 60 s clock starts at green.
- **Laps** of the simulator come from its ground truth. On the real car the camera counts them: one more full turn, and the view of the starting place is back (`mapping/lap_counter.py`). On two drives checked against a film from above it found every lap, each time within 0.2 s. A lap is announced up to about a second after it ended; its time is that of the pass itself. This uses the motion measured for the track map, so with the map switched off only the `LAP` button counts; the button also adds a lap the camera missed.
- **Picture:** the browser draws lane marks and map itself over the plain camera picture, so they are sharp on any screen. The marks travel with the picture they belong to (`/stream/drive`).
- **Sounds and animations** are made in the browser (no files) and never delay a command; `MUTE` is on the home and drive screens.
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
- Requirements: [docs/SRS.md](docs/SRS.md)
- Why this simulator: [docs/simulator_review.md](docs/simulator_review.md)
- Tuning method and all results: [docs/training_and_benchmark.md](docs/training_and_benchmark.md)
- What is tested and how: [docs/testing_strategy.md](docs/testing_strategy.md)
- Demo day, step by step (Hebrew): [docs/demo_guide_he.md](docs/demo_guide_he.md)
- Early design documents (24 December 2026): [specs/001-foundation-smoke-test/](specs/001-foundation-smoke-test/), [specs/002-cv-pid-overlay-recorder/](specs/002-cv-pid-overlay-recorder/)
