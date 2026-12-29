# Training and Benchmark

How the driving parameters were tuned, how a configuration is measured, and what the numbers are.
All results are from 27 December 2026 unless a date is given.

## 1. Results in short

| | Version 6 (default) | Version 7 (experimental) |
|---|---|---|
| Real car, 60 s | 4 runs, about 5.4 laps on board 4 and 5.5 on the long board, no stop | 2 runs on a simpler pink board, 7 full laps in the better one ([records](records.md)) |
| Simulator, 60 s, clockwise, mean of 4 boards | 5.7 laps | 8.2 laps |
| Simulator with disturbances, laps per minute | 6.1 | 8.1 |

- **Pass threshold (one lap in under 60 s):** met on the real car with version 6; laps on board 4 took about 11 to 12 s.
  Films from above show that in `live_20261227_054727` the car drove all 5 laps there inside the lane. In a second drive,
  `live_20261227_054949`, it left the lane once for a moment, at the outer line.
- **Direction:** both versions are tuned for clockwise driving. Counter-clockwise they fail on the pink board.

## 2. What "training" means here

There is no neural network and no reinforcement learning. The controller is a lane detector plus a PID with speed
scheduling, and every number it uses is in a YAML file. Training is an automatic search for the numbers that drive best
in the simulator:

1. **Measure the car.** Speed per throttle byte, turning radius to each side, delay and trim are measured on the real car
   and written to the `simulation` section.
2. **Search.** Try a set of parameters on several boards, score each drive, keep the set if it scores better, repeat.
3. **Validate.** Run the winner under conditions the search did not see.
4. **Drive.** Test on the real car, film it, compare the film with the simulator, and go back to step 1.

### 2.1 The tuner in this repository

```powershell
python scripts/tune_simulator.py --output configs/config.my_tuned.yaml
```

`scripts/tune_simulator.py` tunes ten parameters: `kp`, `ki`, `kd`, `lookahead_ratio`, `min_speed`, `max_speed`,
`speed_curve_power`, `curvature_speed_weight`, `max_wheel_step`, `ema_alpha`. It works in four steps:

| Step | What it does |
|---|---|
| Warm start | scores the base config and five hand-made candidates |
| Coordinate search | moves one parameter at a time up and down, keeps improvements |
| Random search | 16 random changes around the best set so far |
| Verification | 60 s on every board, before against after, then again with one more frame of delay |

Search drives last 18 s, on all four boards in both directions. The drives of one candidate run at the same time (`--jobs`, by default
half of the processor's threads); the number of jobs does not change the result. A fixed seed makes the search repeatable. The base config
is never changed; the result goes to a new file. `configs/config.tuned.yaml` is the output of this script.

**Score of one drive** (`compute_episode_score` in `src/autonomous_rc/simulation/backend.py`):

```text
  220 x laps driven (fractions count) + 40 x full laps + 150 if the car never left the lane
-  80 x exits - 25 x seconds outside - 200 if it drove off the board
-  30 x mean distance from the lane centre (in half lane widths) - 0.5 x zigzag - 0.6 x percent of frames without a lane
```

Clockwise counts 60 % and counter-clockwise 40 %.

### 2.2 How versions 1 to 7 were made

The numbered `configs/config.live_v*.yaml` files continue from there, each after new measurements of the real car. Versions 6 and 7
used the same idea, a random search that keeps improvements, over a longer list of up to 29 parameters that includes the
turn-in, the braking and the detector. Its score punishes a wheel over the line, not only a car outside the lane. These
working scripts are not part of the repository; the resulting values and the reasons for them are in each file's header.

The last round for version 7 shows why validation matters. 66 candidates were tried on six fixed drives. Then old and new
values were compared in 72 other drives: exits fell from 51 to 34 at the same speed, so the change was kept.

## 3. Metrics

| Metric | Meaning |
|---|---|
| Laps / progress | full laps, and laps with the unfinished one as a fraction |
| Lap time | first and best lap, in seconds |
| Exits | how often the middle of the car left the lane, and for how long |
| Wheels over line | seconds in which a wheel was on or over a solid line; stricter than exits |
| Cross-track error | distance from the lane centre, mean and largest |
| Tracking / coasting / lost | share of frames in which the lane was seen, bridged from memory, or missing |
| Latency / FPS | processing time per frame |

Cutting through to another part of the track is counted separately (`Cuts`) and earns no progress.

## 4. Simulator benchmark

```powershell
python scripts/run_simulator.py --config configs/config.live_v7.yaml --track all --direction cw --duration 60 --no-previews
```

The same detector and controller as on the real car, driving on photos of the real boards. 60 s per run, no disturbances.
Each version is measured with the car model stored in its own file. Version 7 has the newer, more exact one, so this table
shows what each file does; the fair comparison is in section 4.1.

### Clockwise

| Board | Version | Laps | First / best lap | Exits | Wheels over line | Mean / max error |
|---|---|---|---|---|---|---|
| 4, pink 70x100 | 6 | 5.29 | 11.7 / 11.4 s | 0 | 2.5 s | 14 / 44 mm |
| | 7 | 7.62 | 8.3 / 7.8 s | 0 | 0.0 s | 13 / 37 mm |
| 2, white 70x100 (`_a`) | 6 | 5.29 | 11.6 / 11.4 s | 0 | 2.1 s | 13 / 40 mm |
| | 7 | 7.26 | 8.4 / 8.0 s | 1 (0.5 s) | 1.1 s | 14 / 56 mm |
| 1, white 70x100 (`_b`) | 6 | 5.43 | 11.3 / 10.9 s | 0 | 13.2 s | 16 / 50 mm |
| | 7 | 7.81 | 8.0 / 7.6 s | 0 | 10.6 s | 16 / 47 mm |
| long white 45x130 | 6 | 6.71 | 9.3 / 8.8 s | 0 | 0.4 s | 13 / 32 mm |
| | 7 | 10.21 | 6.4 / 5.8 s | 0 | 0.0 s | 10 / 26 mm |

### Counter-clockwise

| Board | Version 6 | Version 7 |
|---|---|---|
| 4, pink | fails: 0.6 laps, lane lost | fails: 0.3 laps, lane lost |
| 2, white (`_a`) | 4.6 laps, 9 exits | fails: cuts to another part of the track |
| 1, white (`_b`) | 5.4 laps, 5 exits | 7.8 laps, 2 exits |
| long white | 6.0 laps, 0 exits | 9.1 laps, 0 exits |

The car turns less sharply to the left (radius 15 to 16 cm) than to the right (about 10 cm), and counter-clockwise the
tight hairpins are left turns.

### 4.1 With disturbances

Nine drives of 20 s per board and version, clockwise, with camera noise, changing light and a random start position. One
drive has only these; the others add one or two of: more or less delay, a car 10 % faster or 8 % slower, steering 5 % weaker
or up to 8 % stronger, and a trim error of 2 % to either side. Both versions drive **the same car model**, the one measured
from the overhead films. Laps are per minute, exits are totals of nine drives. These drives were run with the working scripts of
section 2.2; `run_simulator.py --randomize --seed N --latency-frames N` covers noise and delay.

| Board | Laps, v6 | Laps, v7 | Wheels over line per minute, v6 | v7 | Exits, v6 | v7 |
|---|---|---|---|---|---|---|
| 4, pink | 5.5 | 7.5 | 1.8 s | 2.1 s | 1 | 1 |
| 2, white (`_a`) | 5.6 | 7.2 | 6.8 s | 1.7 s | 12 | 2 |
| 1, white (`_b`) | 5.9 | 7.7 | 14.2 s | 10.1 s | 11 | 9 |
| long white | 7.4 | 10.0 | 6.9 s | 0.0 s | 1 | 0 |

**Speed steps of version 7.** The speed limit can be raised step by step in the web page (four drives per board and step):

| Limit | Fastest byte | Laps on board 4 | Wheels over line per minute | Exits |
|---|---|---|---|---|
| 45 % | 155 | 6.8 | 1.7 s | 0 |
| 55 % | 158 | 7.2 | 1.2 s | 0 |
| 100 % | 164 | 7.5 (nine drives) | 2.1 s | 1 |

## 5. Real videos

### 5.1 Course recordings

```powershell
python scripts/run_video_pipeline.py --config configs/config.live_v7.yaml --video reference/videos/4.mp4 --no-record
```

The car in these films is driven by someone else, so they test only what the detector sees, not the driving.

| Video | Frames | v6: coasting / lost | v7: coasting / lost |
|---|---|---|---|
| `4.mp4`, white | 818 | 11 / 0 | 11 / 0 |
| `5.mp4`, white | 1501 | 57 / 4 | 38 / 0 |
| `6.mp4`, white | 595 | 22 / 1 | 25 / 0 |
| `7.mp4`, white | 899 | 3 / 0 | 7 / 0 |
| `8.mp4`, white | 1455 | 4 / 0 | 6 / 0 |
| `dolev0.mp4`, pink | 1377 | 15 / 0 | 28 / 0 |
| `dolev1.mp4`, white | 1387 | 14 / 0 | 0 / 0 |

Version 7 never lost the lane. Whole step including the drawn overlay: 14 to 19 ms per frame on average, 45 to 63 FPS,
with three videos processed at once on the laptop. The target was 20 to 30 FPS.

### 5.2 Our own real-car runs

Four full 60 s drives with version 6:

| Run | Lane seen | Bridged | Lost | Frame rate | Picture to command, median / 95 % |
|---|---|---|---|---|---|
| `live_20261227_054727`, board 4 | 99.1 % | 0.9 % | 0 % | 25.0 FPS | 12 / 44 ms |
| `live_20261227_054949`, board 4 | 97.0 % | 3.0 % | 0 % | 25.0 FPS | 11 / 45 ms |
| `live_20261227_055212`, long white | 98.3 % | 1.7 % | 0 % | 25.0 FPS | 11 / 44 ms |
| `live_20261227_055439`, long white | 97.9 % | 2.1 % | 0 % | 25.0 FPS | 11 / 45 ms |

No video stall above 150 ms and no failed Wi-Fi send in any of them. From a command to the turn appearing in the picture
takes about 0.16 to 0.20 s (estimate); the controller compensates for it.

The first 760 frames of the same recordings, detector only: version 6 bridged 8 to 22 frames per run, version 7 none in
three runs and 12 in the fourth.

**Lap times.** The camera lap counter was compared with films taken from above:

| Run | From the film (s) | Counted by the camera (s) |
|---|---|---|
| `054727` | 11.19, 11.13, 11.27, 10.97, 10.80 | 11.30, 11.14, 11.21, 11.03, 10.85 |
| `054949` | 12.06, 11.74, 11.29, 12.10 | 12.10, 11.71, 11.28, 12.26 |

## 6. Limits of these numbers

- The simulator is a model. It has no wheel slip and no uneven floor, and our throttle curve above byte 160 is estimated.
- The turning radius differed between real runs (left 13 to 16 cm, right 9 to 10 cm), which is why the disturbance test exists.
- The first two real drives of version 7, both on the simple pink board; later ones are in [records.md](records.md). The first (`live_20261227_113401`, a new pink board, limit 45 %): 6 laps counted in 60 s, laps of 7.7 to 8.0 s
  after the first, and the lane left twice in the turn after the left straight. The line left the picture and the wheel jumped from
  full right to full left. Now the last clearly seen turn is kept for 0.25 s (`coast_hold_turn`) and delay compensation cannot steer
  away from a far line (`delay_comp_keep_error`). Simulator, a copy of that board, 24 runs of 15 s with the view blurred for 2 to 4
  frames in turns: runs without leaving the lane went from 7 to 20 at 55 %, and from 1 to 16 at 100 %. With the fix the
  second drive (`live_20261227_122213`, same board and limit) made 7 laps in 60 s, 7.5 to 8.3 s each, without losing the lane and
  without such a jump from right to left. Once, at 38.5 s, it turned in late and touched the outer line. The highest limit driven so far is 60 %.
- On board 1 the wheels cross the inner line in every version we tried.
- Using the learned track map to plan the speed was tested as well and saved no time: the camera already brakes in time.
