# What Works, Measured

27 December 2026. Everything here was measured in the simulator or on films of the real car. **Nothing of the city has driven on the real car yet.**
The simulator uses the measured car (delay 0.17 s, turning circles, speeds), but reversing and stopping distance are assumptions.

## The Board

The race driver (version 6), unchanged, on the ring of the city board, 20 s per drive, white and pink:

| Markings | Farthest from the middle line | Left the road |
|---|---|---|
| Crosswalk bars right across, no dashes in the junction | 7.8 cm | 0 of 4 drives |
| Crosswalk bars right across, dashes in the junction | 6.5 cm | 0 of 4 |
| Bars away from the dashed line, no dashes in the junction | 3.9 cm | 0 of 4 |
| **Bars away from the dashed line, dashes in the junction** | **2.9 cm** | 0 of 4 |
| The same with a parking bay | 2.9 cm | 0 of 4 |
| The same with a bay and a solid middle line in one bend | 34.8 cm | **2 of 4** |

So the board is drawn like the bold row. A solid middle line looks like a border to the detector and has to wait until it can tell them apart.

The car can also be told where to drive on the road. Asked for the right lane, 5 cm beside the line, it drives there on the straights. In bends it cuts by a few centimetres.

## Traffic Rules

`python scripts/run_city.py`: 14 scenarios, both directions. The object detector is simulated: 15 % misses, results 3 pictures late, distances 8 % wrong.

| | Usual detector | Weak detector |
|---|---|---|
| Runs passed | 82 of 84 | 50 of 56 |
| Touched something | 0 | 4, all with the obstacle that appears late |
| Ran a red light, missed a stop sign, left the road | 0 | 0 |
| Did not get far enough in time behind a parked car | 1 | 2 |

The other run that did not pass slowed down for the person but never came to a full stop, and touched nothing.
The usual runs were on the white board and the weak ones on the pink one, with random light and start from the second run on.

"Weak detector" means 40 % misses, 6 pictures late, and an obstacle that does not exist in 2 % of the pictures.

What we learned:

- **Speed must stay at about 0.25 m/s.** From the 0.37 m/s of the race, an obstacle that appears 17 cm ahead cannot be avoided: delay, detection and rolling take longer.
- **Driving around something needs about 34 cm** to change from the right lane to the left. A car that has stopped closer has to back up first.
- **A traffic light must stand behind its stop line**, on a straight. Beside the line the waiting car cannot see it turn green.
- A road of 11 cm, as on our race boards, is too narrow for passing a 3 cm obstacle in most places.

## Junctions and Parking

`run_city.py --junctions` and `--park`, with random light, start and calibration errors:

| Manoeuvre | Result |
|---|---|
| Turning at junctions, left and right | 57 turns in 12 drives, never off the road |
| Parking backwards, bay on the right | 12 of 12 between the lines, about 5 s |
| Parking backwards, bay on the left | 2 of 12; the others end up to 19 degrees askew or touch a line |

To the left the car needs a wider arc, and halfway the camera looks at an almost empty part of the board, so its own turning is measured too small.
Real floors show more detail, so this may be better or worse on the real car.

The measuring of motion in the pictures also works backwards: real films played in reverse gave the same distance within 3-4 %.

## Seeing Signs

How well can a 3.5 cm sign be read? Seven drawn signs were pasted into films of the real car. A very small classifier learned them from 12 films and was
tested on 4 others. It was told where the sign is, so this measures reading, not finding:

| Distance | Width in the picture | Signs tested | Right sign | Right number (20, 30, 50) |
|---|---|---|---|---|
| 12-20 cm | 119-199 px | 128 | 83 % | 58 % |
| 20-30 cm | 79-119 px | 87 | 85 % | 69 % |
| 30-45 cm | 53-79 px | 85 | 89 % | 79 % |
| 45-60 cm | 40-53 px | 64 | 92 % | 81 % |
| 60-90 cm | 26-40 px | 81 | 85 % | 75 % |

Guessing would give 14 % and 33 %. So distance is not the problem: at 60 cm the sign is still clear enough, and the car needs less than that to stop.
Numbers are the hard part. Speed signs should differ in more than the number, for example in colour.

**Not measured:** finding the signs in the whole picture. Training a YOLO network was started on the old laptop and stopped: 8 GB of memory are not enough and
one pass over 510 pictures took minutes. This is the first job for the new computer. No printed sign has been filmed yet.

## Lights of the Car

Not solved. What is known:

- The blue light under the car is on in all pictures we looked at (240, from two films).
- The course repository has nothing about lights, in its whole history. Another repository had a "toggle lights" command, marked as a guess, and deleted it four days later.
- A recording of the maker's app driving the car (402 packets) contains only steering and throttle.
- According to web search results (the manuals themselves could not be opened), manuals of this car family list a "light control button" on the **2.4 GHz remote control**. A user review of the app asks for a light control, so the app may not have one.

Next test, two minutes: look for a lamp button in the maker's app. If there is one, record the network traffic while pressing it (PCAPdroid on Android) and
compare the packets. If not, indicators and brake lights can be shown on the web page.

## Speed of the Computer

See [new computer](new_computer.md). On the old laptop the driving loop needs about 16 of the 40 ms per picture, so there is room; the neural detector needs the new one.
