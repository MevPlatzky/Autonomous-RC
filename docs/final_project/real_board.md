# The Real City Board: How to Draw and Measure It

`python scripts/run_city.py --draw board.png` saves the board below as a picture, 1 pixel = 1 mm.

## Drawing

Two 70 x 100 cm boards side by side (140 x 100 cm), taped from below. All measures are in the simulator, so please keep to them or tell us what changed.

| Part | Size | Why |
|---|---|---|
| Road | 20 cm wide, two lanes of 10 cm | the car is 4 cm wide; on our 11 cm race road it cannot pass a 3 cm obstacle |
| Lines | black, 6 mm; dashes 3 cm, gaps 2.5 cm | like the race boards, which the lane detector knows |
| Corners | radius 20 cm at the middle line | the car turns at 14.3 cm to the left and 11.2 cm to the right |
| Junction | the dashed line of the ring goes on through it | when it is left out, the car drifts up to 3.9 cm instead of 2.9 cm |
| Crosswalk | two bars at each side, none near the dashed line | with bars all across, the car swings out up to 7.8 cm, because a bar looks like the middle line |
| Solid middle line | **do not draw one yet** | the detector takes it for the border; the car left the road in both test drives counter-clockwise |
| Parking bay | on the right of the road, at least 10 cm wide, 13 cm deep | backing in to the left does not work reliably yet |

## Things on the Board

| Thing | Size and place |
|---|---|
| Signs | face 3.5 cm or wider, on a pole of 7 cm, 3 cm beside the road, **on a straight**, facing the car |
| Traffic light | a phone standing upright, 10 cm **behind** its stop line, at the end of a straight. Beside the stop line the waiting car cannot see it |
| Figures | about 7.5 cm high (Playmobil size), a colour that differs from the board |
| Obstacles | 3-4 cm wide, not black: black looks like a line |

## Filming From Above

Camera fixed, straight above the middle, the whole board and all four corners visible, 1080p or better at 30 or 60 pictures a second.
Clap once at the start, so that the film can be matched with the recording of the car.

1. **Stopping distance** (most important). A straight of 1 m with a line across it. Drive at 45 %, send STOP at the line. Five times, then at 30 %.
   The simulator expects 17 cm from 45 % and 10 cm from 30 %. If it is more, the safety distances must grow.
2. **Slowest speed.** Lower the speed in small steps until the car stands, once straight on and once at full lock.
3. **Backwards.** Wheels up in the air first. Then on the floor: reverse for 1 s at bytes 118, 110, 100 and 92; straight, full left, full right.
   Nothing about reversing has been measured on our car. The simulator uses the numbers of a course mate with the same model.
4. **Figures and signs.** The car stands still; put each thing 20, 30, 40, 60 and 80 cm in front of it, straight ahead and at the side, 5 s each.
   Once in daylight and once in lamp light. These pictures are the real test of the detector.
5. **Three laps** without any things on the board.
6. **Lights.** Is there a lamp button in the maker's app or on the remote control? See [feasibility](feasibility.md#lights-of-the-car).
