# Autonomous RC Car

**[קראו בעברית](README.he.md)**

[![Watch the video: the driving screen next to the car filmed from above](docs/images/video_en.jpg)](https://youtu.be/wSYryuDO50Y)
*Click to watch (2:15, with sound). Two real 60-second runs, one after the other: 5 laps on board 4, then 6 laps on a simpler pink board.
Left: the driving screen. Right: the same run from above. The screen is a replay of the recorded run, with the steering, speed and lap times measured in it.*

A small Wi-Fi toy car with a camera drives laps on a poster-board track by itself. A program on the PC looks at the live picture, finds the
dashed line, and steers the car about 25 times a second. Nobody touches the controls.

![Real run on board 4: the car's camera with the detected lane, and the same moment from above](docs/images/real_board4.jpg)
*A real run. Left: what the car sees, with the detected line in yellow and the learned map. Right: the same moment from above.
In all real-run pictures here, the current version drew the markings on the recorded film.*

## The Task

**Problem:** drive a small car around a track using only its own camera. The program does not know the shape of the track or its colours in
advance, the video arrives over Wi-Fi with a delay, and the line in the middle is dashed, so part of the time it is not visible.

**In scope:** finding the lane, steering and speed control, a simulator, automatic tuning, recording of every run, and a web page for PC and phone.

**Not in scope:** neural networks and reinforcement learning, avoiding obstacles or other cars, driving backwards during a race, and security.

## Results

| 60 seconds, clockwise | Real car | Simulator |
|---|---|---|
| Pink board (no. 4) | **5.4 laps**, all inside the lane | 5.3 laps |
| Long white board | **about 5.5 laps** | 6.7 laps |
| Simple pink board | **about 7 laps**, cut the inner line once and touched the outer line | not measured |

The goal was one lap in under 60 seconds without leaving the lane. These are the results of driving version 6, the default. We checked the lane on films
from above. In another drive on board 4 the car left the lane once, for a moment. Version 7 is faster but less steady: up to 7.7 laps on the simple pink board.
[Records for each board, with pictures](docs/records.md)

![Real run on the long white board](docs/images/real_long_board.jpg)

## How It Works

1. **See:** find the dashed line and the lane borders by contrast, not by colour, so pink, white and dark boards all work.
2. **Decide:** a PID controller turns the distance from the line into steering, and slows down before turns.
3. **Drive:** send the command to the car over Wi-Fi. If the picture stops for 0.3 seconds, the car stops.

The same program drives the real car and our simulator, so new settings are tuned and tested in the simulator first.

## Run It

You need Python 3.10 or newer.

```powershell
pip install -r requirements.txt
python scripts/run_web.py
```

Open the address it prints, on the PC or on a phone in the same Wi-Fi. Choose the simulator or the real car and press **START**.

| Home | New drive |
|---|---|
| ![Home screen](docs/images/web_home.jpg) | ![Choosing the car, the board and the top speed](docs/images/web_setup.jpg) |

![Driving screen, here with the simulator](docs/images/web_drive.jpg)
*The driving screen, here with the simulator: steering, camera with the detected line and the map, speed, lap and time. The app is in Hebrew.*

- **Real car:** first join the car's Wi-Fi (`FPV-...`). Keep a finger on **ESTOP** (`X`).
- **Simulator:** works right away, with no car. It drives on photos of our four boards, which are in [`tracks/`](tracks).

Every run is recorded and can be replayed in the browser, next to a film from above:

![Replay of a real run in the browser](docs/images/web_replay.jpg)

## More

| Document | What is in it |
|---|---|
| [Guide](docs/guide.md) | every tool, driving versions, code structure, car protocol |
| [Records](docs/records.md) | the best real and simulated drives on each board |
| [Tuning and benchmark](docs/training_and_benchmark.md) | how the parameters were found, all results |
| [Testing](docs/testing_strategy.md) | what is tested and what is not |
| [Requirements (SRS)](docs/SRS.md) | what the system must do |
| [Final project](docs/final_project/plan.md) | the next stage, a small city: traffic rules, junctions and parking, so far only in the simulator |
| [Simulator review](docs/simulator_review.md) | why we built our own simulator |
| [Demo day guide](docs/demo_guide_he.md) | step by step, in Hebrew |

Built for the course *Introduction to Software Engineering*, exercise 4. It uses computer vision and classic control, with no neural network.
