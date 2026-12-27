# Final Project: a Small City

Our car already keeps its lane on its own. The final project puts it in a small city: it stops for people, lights and signs, drives around
obstacles, follows a slower car, turns at junctions and parks backwards. Every decision shows its reason on the screen.

The race version stays as it is. The city uses its own settings (`config.city.yaml`), and without them nothing changes.

## How It Works

1. **Lane keeping** (exists): finds the line and steers.
2. **Object sensor** (new): says *what* is seen, *how far away* and *where on the road*. In the simulator it is a model with mistakes and delay;
   on the car it will be a neural network on its own thread.
3. **City driver** (new, `behavior/city_driver.py`): remembers what was seen, applies the rules, and gives back only two things:
   a highest speed and a place on the road. The lane keeper keeps the wheel.
4. **Manoeuvres** (new): parking and turning at junctions take the wheel for a few seconds and measure their way in the pictures.

The rules know only meanings (*stop*, *speed limit 30*), never pictures. So **everyone can bring their own signs**: a folder with one picture per sign
and a list of what each one means. A script turns it into training pictures, and the network is trained again for that set. [How to](own_signs.md)

## Try It

```powershell
python scripts/run_city.py --scenario rush_hour --show     # watch: speed limit, person, obstacle, stop sign
python scripts/run_city.py                                 # all scenarios, pass or fail
python scripts/run_city.py --junctions
python scripts/run_city.py --park --direction cw
```

New scenarios are a few lines in [`scenarios/city.yaml`](../../scenarios/city.yaml), without programming.

## State on 27 December 2026

| Feature | Simulator | Real car |
|---|---|---|
| Stop sign, speed limit, warning | works | needs the detector |
| Red and green light | works | needs the detector |
| Person crosses or waits | works | needs the detector |
| Drive around an obstacle | works | needs the detector and the 20 cm road |
| Back up when too close, then drive around | mostly | reversing not tried yet |
| Follow a slower car | works | needs a second car |
| Turn left or right at a junction | works | needs to know where the junction is |
| Reverse parking, bay on the right / left | works / not reliable | reversing not tried yet |
| Own sign set | training pictures ready | no real pictures of signs yet |
| Solid middle line, no overtaking | rule ready, **not recognised** | no |
| Lights of the car | - | unknown, see [feasibility](feasibility.md#lights-of-the-car) |

All simulator results use a *simulated* detector. They show that the decisions are right, not that the car can see. Numbers: [feasibility](feasibility.md).

## Next Steps

| # | Step | Who | Done when |
|---|---|---|---|
| 1 | Set up the [new computer](new_computer.md) | A | tests pass, `check_pc.py --yolo` prints times |
| 2 | Draw the [real board](real_board.md), collect figures and signs | A + B | the car drives 5 laps on it with today's version |
| 3 | Film: stopping distance, slowest speed, reversing, things at known distances | A + B | the simulator has the measured numbers |
| 4 | Train the detector on our own signs; test it on the films of step 3 | B | finds signs from 40 cm, and no ghost in a film without signs |
| 5 | Connect the detector to the live drive; first `--dry-run`, then slowly with a finger on ESTOP | A | stops for a sign ten times out of ten |
| 6 | People, obstacles, lights on the real board | A + B | each scenario five times in a row |
| 7 | Junctions and parking on the real board | A | the bay is hit four times out of five |
| 8 | Web page: choose a scenario, show the reason, upload own signs | B | works on a phone |
| 9 | Demo film, tests, README | A + B | |

Steps 1-6 are the project. Step 7 and the ideas below come only when they are done.

## Open Places for Ideas

Partner, please add yours here. Ideas that fit in without changing the rest:

- The learned map marks signs and junctions, so that from the second lap on the car slows down before it sees them.
- "Drive to the parking bay" as a command from the phone: the map gives the way, the junctions give the turns.
- An ambulance with a flashing light: the car moves to the right and waits.
- Indicators and brake lights on the web page, if the real lights cannot be switched.
- A referee film: a camera from above counts mistakes automatically.
- *Your idea:*

## Ask the Lecturer First

- Is building on Ex4 allowed, and what exactly must be new? When is it due?
- May we bring our own board, a phone as a traffic light, and a second car?
- Are ready-made networks allowed? `ultralytics` is AGPL-3.0: code that uses it must stay public.

## Credits

The idea to back up before an obstacle and the reverse byte 92 come from [minion-dog/race-car](https://github.com/minion-dog/race-car),
with the author's personal permission. No code was copied.
