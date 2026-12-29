# Testing Strategy

Four layers, from the cheapest to the most realistic. Each one catches what the layer before it cannot.

| Layer | Question it answers | Needs | How to run |
|---|---|---|---|
| 1. Unit tests | Is each part correct? | nothing | `python -m pytest -q tests/unit` |
| 2. Video regression | Does it still see the lane in real films? | videos in `reference/` (not in the repository) | `python -m pytest -q tests/integration` |
| 3. Simulator benchmark | Does it drive laps without leaving the lane? | nothing; the board photos are in `tracks/` | `python scripts/run_simulator.py --track all ...` |
| 4. Hardware | Do the real car, camera and Wi-Fi behave? | the car and a person beside it | `python scripts/hardware_smoke_test.py` |

There are 462 automated tests: 455 unit tests and 7 on real videos and images. Layers 1 to 3 never move a real car.
Which test proves which requirement is listed in the [traceability table](SRS.md#7-traceability).

**Start:** the program starts and its settings load. **Done:** all automated tests pass, the simulator benchmark shows no exit on the board concerned, and every
gap is written down in section 5. On GitHub the automated tests run on every push, with Python 3.11 and 3.13 on Windows.

## 1. Unit tests

The network, the camera and the clock are replaced by fakes (`tests/conftest.py`), so the tests need no car.

| Area | Files (tests) | Examples of what is checked |
|---|---|---|
| Steering and speed | `test_pid_controller` (26) | PID arithmetic, limits, anti-windup, slowing down in turns |
| Seeing the lane | `test_lane_detector` (65) | synthetic boards in several colours, gaps in the dashes, glare, shadows, floor beside the board |
| Configuration | `test_config` (122) | every YAML file loads, bad values are refused, fast versions stay within the tried motor range |
| Car protocol and safety | `test_protocol` (5), `test_physical_backend` (13), `test_rtsp_reader` (15), `test_battery` (2), `test_smoke_test_cli` (2) | packet bytes and checksum, stop on lost video or Wi-Fi, emergency stop, battery states |
| Live driving loop | `test_run_live` (27) | starts paused, pauses when the lane is lost, order of steps in the loop |
| Simulator | `test_simulator` (23) | the algorithm receives only the picture; physics, delay, lap counting, exits, short cuts |
| Track map and laps | `test_track_mapper` (30), `test_visual_odometry` (11), `test_lap_counter` (8) | motion measured from pictures, closing the loop, counting laps |
| Recording and playback | `test_race_recorder` (3), `test_video_file_backend` (4), `test_overlay` (3), `test_types` (8) | three files with equal frame counts, CSV columns `time,frame,wheel,speed` |
| Web page | `test_web_server` (63) | START, pause, ESTOP, one driver at a time, stop when the browser disappears, laps, gallery |
| Run analysis | `test_analyze_run` (25) | stalls, zigzag and critical moments are found |

## 2. Video regression tests

`tests/integration` runs the whole pipeline on real recordings: the dark mat, a white board, a photo of the pink board, a clip without
any track, and the course's 1080p clip. The tests check that

- processing keeps up with real time,
- `original.mp4`, `overlay.mp4` and `telemetry.csv` have the same number of frames,
- wheel and speed stay between 0 and 100,
- the board colour is recognised and does not flip during a video,
- a video without a track does not crash.

`reference/` is not part of the repository, so on a fresh clone only the photo of the pink board is tested and the other six tests are skipped. A skipped test is not a passed one.

## 3. Simulator benchmark

This is the acceptance test for driving. It is a command and not part of `pytest`, because it drives for a full minute per board.

```powershell
python scripts/run_simulator.py --config configs/config.live_v6.yaml --track all --direction cw --duration 60 --no-previews
```

**A version passes a board when it completes at least one lap in under 60 s with no exits.** Clockwise, 27 December 2026:

| Board | Version 6 | Version 7 |
|---|---|---|
| 4, pink | pass | pass |
| 2, white (`_a`) | pass | **fail:** one exit of 0.5 s |
| 1, white (`_b`) | pass, but wheels cross the line | pass, but wheels cross the line |
| long white | pass | pass |

Counter-clockwise only the long white board passes, with both versions. All numbers, also with noise, delay and a different car, are
in [training_and_benchmark.md](training_and_benchmark.md).

A new version is offered in the web page as experimental first. It becomes the default only after it has driven well on the real car.

## 4. Hardware tests

### 4.1 Smoke test

Put the car on a stand with its wheels in the air, join its Wi-Fi and run:

```powershell
python scripts/hardware_smoke_test.py
```

| Check | Key | Expected | Status |
|---|---|---|---|
| Forward / backward | `W` / `S` | wheels turn the right way | passed 24 Dec 2026 |
| Left / right | `A` / `D` | wheels steer the right way | passed 24 Dec 2026 |
| Emergency stop, then release | `X`, `E` | stops at once, stays stopped until `E` | passed 24 Dec 2026 |
| Camera | live window | clear picture, not mirrored | passed 24 Dec 2026: 1280x720, 25.3 FPS |
| Battery indicator | `B` resets it | Full, then Medium, then Empty | not checked: the times are estimates |

The car does not report its battery. The indicator counts driving time, and its limits (8 and 14 minutes) were never checked against a
real discharge.

### 4.2 On the track

1. `python scripts/run_live.py --config configs/config.live_v6.yaml --dry-run`: real camera, no command is sent. The yellow line must follow the
   dashes while the car is moved by hand.
2. First drive with a low speed limit, one hand beside the car, `X` for an emergency stop.
3. Raise the limit in steps, only after a clean lap.
4. After every run: `python scripts/analyze_run.py`. It lists stalls, lost lanes and the three worst moments.
5. A film from above (`overhead.mp4` in the run folder) is the only independent check of whether the car stayed in its lane.

### 4.3 What must stop the car

| Event | Reaction | Tested by |
|---|---|---|
| No new picture or no Wi-Fi for 0.3 s | neutral; goes on by itself when the picture is back | unit tests, simulated stall |
| Silence for 3.5 s | fault; a person has to reconnect | unit tests |
| Emergency stop | neutral sent ten times; stays stopped until released | unit tests, real car |
| Program error or exit | neutral sent ten times | unit tests |
| Lane lost | pause; goes on by itself only if that option was chosen | unit tests |
| Controlling browser silent for 2 s | pause | unit tests |

## 5. Not covered

- Version 7 above a speed limit of 60 % has not been tried with the real car.
- The web page was not checked on a real phone.
- Counter-clockwise driving is not reliable.
- Battery times are not measured.
- The page layout is checked by eye on a PC and in phone sizes; there is no automated layout test in the repository.
- Strong light: in a room with stronger lamps version 6 lost the line in all three runs. The cause is not known; the automatic tests cover only synthetic glare and shadow.

## 6. Before every commit

```powershell
python scripts/run_tests.py
```

This runs the same tests as `python -m pytest -q`, with several test files at the same time.

After a change to the detector, the controller or a config, also run the simulator benchmark on all four boards and compare it with the
tables above.
