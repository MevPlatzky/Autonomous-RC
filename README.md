# Autonomous RC Car

**[קראו בעברית](README.he.md)**

[![Watch the video: the driving screen next to the car filmed from above](docs/images/video_en.jpg)](https://youtu.be/wSYryuDO50Y)
*Click to watch (2:15, with sound). Two real 60-second runs, one after the other: 5 laps on board 4, then 6 laps on a simpler pink board, filmed live at the class race.
Left: the driving screen. Right: the same run from above. The screen is a replay of the recorded run, with the steering, speed and lap times measured in it.*

A small Wi-Fi toy car with a camera drives laps on a poster-board track by itself. A program on the PC looks at the live picture, finds the
dashed line, and steers the car about 25 times a second. Nobody touches the controls, and there is no neural network.

**You can try it without a car:** the simulator drives on photos of our real tracks. [Run it](#run-it)

![The driving screen while the simulator drives: steering, camera with the detected line, learned map, speed and laps](docs/images/web_drive.webp)
*The driving screen, here with the simulator: steering, the camera with the detected line and the learned map, speed, laps and time. The app is in Hebrew.*

## On the Real Car

![Real run on board 4: the car's camera with the detected lane, and the same moment from above](docs/images/real_board4.jpg)
*A real run. Left: what the car sees, with the detected line in yellow and the learned map. Right: the same moment from above.
The current version drew the markings on the recorded film.*

**[Download the files of a full real run](https://drive.google.com/drive/folders/1oQtg_ZSyH5kcXrpo6jcpEKZP-GmFD_Ci)** (Google Drive): the original video, the video with the detected line, steering and speed,
the table `time,frame,wheel,speed`, and a film from above. The two car videos play a little too fast, about 51 seconds instead of 60. The right times are in the table.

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

```mermaid
flowchart LR
    S[Simulator] --> D
    C[Real car: camera] --> D
    V[Recorded video] --> D
    D[Find the lane] --> P[PID: steering and speed]
    P --> A[Car or simulator]
    P -.-> R[Recording: two videos and a table]
    P -.-> W[Web page on PC and phone]
```

The same program drives the real car and our simulator, so new settings are tuned and tested in the simulator first. Recording and the web page
(dotted) run beside the driving and never hold it up. [More about the structure](docs/guide.md#architecture-overview-hexagonal--ports--adapters)

## Run It

You need Python 3.11 or newer. We built and tested it on Windows 11.

```powershell
git clone https://github.com/MevPlatzky/Autonomous-RC.git
cd Autonomous-RC
pip install -r requirements.txt
python scripts/run_web.py
```

Open the address it prints, on the PC or on a phone in the same Wi-Fi. Choose the simulator or the real car and press **START**.

| 1. Home | 2. New drive |
|---|---|
| ![Home screen](docs/images/web_home.jpg) | ![Choosing the car, the board, the direction and the top speed](docs/images/web_setup.jpg) |
| **3. Start on green** | **4. Result after 60 seconds** |
| ![Traffic light before the start](docs/images/web_start.jpg) | ![Five laps in 60 seconds, with the time of each lap](docs/images/web_finish.jpg) |

- **Simulator:** works right away, with no car. It drives on photos of four boards, which are in [`tracks/`](tracks).
- **Real car:** first join the car's Wi-Fi (`FPV-...`). Keep a finger on **ESTOP** (`X`).
- **Settings:** every driving version is one file in [`configs/`](configs).

The same page in the size of a phone:

![Driving screen in phone size](docs/images/web_phone.jpg)

Every run is recorded and can be replayed in the browser, next to a film from above:

![Replay of a real run on the long white board, 6 laps in 60 seconds](docs/images/web_replay.jpg)
*A real run with driving version 7: the car's camera, the film from above, lap times, speed and steering.*

## What We Learned

- **Measure the car first.** Our first simulator assumed a delay of 0.08 seconds; films of the real car showed about three times as much. Settings became
  useful on the real car only after the simulator had the measured delay, speed and turning circle.
- **Look farther ahead and steer more gently.** Early versions swung from side to side. Looking 20 cm ahead instead of 12 and weaker steering made version 6
  calmer and faster.
- **Contrast beats colour.** The same program drove on white and on pink boards without any change.
- **The simulator chooses, the real car decides.** Version 7 was much faster in the simulator but left the lane on a board with hairpin turns, so version 6 stayed the default.
- **Still open:** driving counter-clockwise is not reliable, one room with strong lamps made the car lose the line, and the battery display is only an estimate.

## Run the Tests

```powershell
python scripts/run_tests.py
```

It takes about a minute and needs no car. Tests on the course films are skipped when the films are missing.

## More

| Document | What is in it |
|---|---|
| [Guide](docs/guide.md) | every tool, driving versions, code structure, car protocol |
| [Records](docs/records.md) | the best real and simulated drives on each board |
| [Tuning and benchmark](docs/training_and_benchmark.md) | how the parameters were found, all results |
| [Testing](docs/testing_strategy.md) | what is tested and what is not |
| [Requirements (SRS)](docs/SRS.md) | what the system must do, use cases, and the proof for each requirement |
| [Design](docs/design.md) | parts, decisions, rejected options and risks |
| [Hardware](docs/hardware.md) | what we measured on the car, the camera and the tracks |
| [Simulator review](docs/simulator_review.md) | why we built our own simulator |
| [Demo day guide](docs/demo_guide_he.md) | step by step, in Hebrew |

Built for the course *Introduction to Software Engineering*, exercise 4.

This project has no open licence. You are welcome to read the code; please ask us before using it, by opening an issue.
