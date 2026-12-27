# Records and Measurements

The best 60-second drives of the car, driving by itself, clockwise. Last update: 27 December 2026.

## The boards

| 1 | 4 | 5 | 6 |
|---|---|---|---|
| ![Board 1](images/board_1.jpg) | ![Board 4](images/board_4.jpg) | ![Board 5](images/board_5.jpg) | ![Board 6](images/board_6.jpg) |
| white, 70 x 100 cm | pink, 70 x 100 cm | long white, 45 x 130 cm | simple pink |

Numbers 1 and 4 are written on the boards. The other two have no number, so 5 and 6 are used only on this page.
The pictures come from our films from above, straightened, with the car removed. The photos that the simulator uses, of boards 1, 2, 4 and 5,
are in [`tracks/`](../tracks).

## Real car

| Board | Laps in 60 s | Best lap | Driving version | Speed limit | Did it stay in the lane? | Recording |
|---|---|---|---|---|---|---|
| 6 | **7.7** | 7.5 s | 7 | 45 % | yes, touched the outer line once | `live_20261227_122213` |
| 5 | **6.8** | 8.6 s | 7 | 60 % | yes | `live_20261227_152557` |
| 4 | **5.4** | 10.8 s | 6 | 45 % | yes | `live_20261227_054727` |
| 1 | **2.5** | 21.8 s | 3 | older scale | cut the inner line once, for 0.3 s | `live_20261227_042007` |

**Do not compare boards by laps alone.** Board 6 has the easiest shape, with no hairpin turns. Board 1 was driven only
with an early, slow version. On board 4 a second drive, with a 60 % limit, was slower
(5.0 laps) and left the lane once, for a moment, at the outer line. A third one, at 45 %, made 5.3 laps in the lane. Version 7 with a 45 % limit was faster there (5.8 laps, best
lap 10.0 s), but crossed the outer line three times after the same hairpin, so it is not the record. Board 2 (white, 70 x 100 cm) has not been driven by the real car yet.

Two more drives came close to a record. On board 6 version 6 made about 7 laps with a best lap of 8.0 s, but it cut the inner line for 0.4 s
in the first turn and later touched the outer line (`live_20261227_171435`). On board 5 version 8 was about as fast as the record, 6 full
laps and a best lap of 8.5 s, and seems to have stayed in the lane; that film is too blurred for an exact check (`live_20261227_161252`).

### Best lap by version

| Board | Version 2 | Version 3 | Version 5 | Version 6 | Version 7 | Version 8 |
|---|---|---|---|---|---|---|
| 1 | - | 21.8 s | - | - | 9.2 s, cut the inner line | - |
| 4 | 28.3 s | 20.9 s | 21.3 s | **10.8 s** | 10.0 s, crossed the outer line | - |
| 5 | - | 17.6 s | 18.7 s | 10.6 s | 8.6 s | **8.5 s** |
| 6 | - | - | 16.3 s | 8.0 s, cut the inner line | **7.5 s** | - |

`-` means no full lap was measured.

## Simulator

60 seconds, clockwise, version 7 at full speed, no disturbances.

| Board | Laps | Best lap | Times out of the lane |
|---|---|---|---|
| 1 | 7.8 | 7.6 s | 0, but the wheels cross the inner line |
| 2 | 7.2 | 8.0 s | 1 |
| 4 | 7.6 | 7.8 s | 0 |
| 5 | 10.2 | 5.8 s | 0 |

The simulator is more optimistic than the real car, so these are not records of the car.
[All simulator results](training_and_benchmark.md)

## How it was measured

- Laps and lap times of the real car come from a film from above: the time between two passes of the same place. They are
  accurate to about 0.2 s. The best lap on board 6 was timed by the car's camera, because that film is less sharp.
- Laps are rounded down. The part of the last lap is measured along the car's path.
- "In the lane" means that the middle of the car stayed between the two solid lines. A wheel may still touch a line.
- The recordings stay on our computer and are not in this repository.

**To add a record:** drive for 60 seconds, film from above without stopping, and check the film before writing the result here.
