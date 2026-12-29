# Design

How the system is built, and why this way. What it must do is in the [requirements](SRS.md); how to use each tool is in the [guide](guide.md).

## 1. Goals and non-goals

**Goals:** react to every picture of a 25 pictures per second camera, stop safely when anything goes wrong, and run the same driving code in the
simulator and on the real car.

**Non-goals:** neural networks, avoiding obstacles, several cars, security against attackers.

## 2. Context

```mermaid
flowchart LR
    U([Driver, on PC or phone]) -->|start, stop, speed limit| S[Autonomous RC car program]
    S -->|live picture, laps, state| U
    CAR[Wi-Fi toy car] -->|video| S
    S -->|steering and throttle| CAR
    S -->|two videos and a table per run| D[(Folder runs/)]
```

## 3. Parts

One rule shapes the structure: the driving code knows only an interface, never which car is behind it.

```mermaid
flowchart TB
    W[web: page, session, gallery] --> LOOP
    CLI[scripts: command line tools] --> LOOP
    LOOP[driving loop] --> PER[perception: finds the lane]
    LOOP --> CON[control: steering and speed]
    LOOP --> REC[recording]
    LOOP --> MAP[mapping: map and laps]
    LOOP --> IF{{CarBackend}}
    IF --> SIM[simulation]
    IF --> VID[recorded video]
    IF --> REAL[real car]
    REAL --> HW[hardware: UDP commands, video, battery]
```

| Part | Task | Must not |
|---|---|---|
| `core` | the shared types and the `CarBackend` interface | depend on any other part |
| `perception` | picture in, position of the lane out | send commands |
| `control` | position of the lane in, wheel and speed out | know which car is driven |
| `backends`, `simulation` | translate wheel and speed for one kind of car | decide how to drive |
| `mapping` | learn the track, count laps | delay the driving |
| `recording`, `web` | save and show what happened | delay the driving |

### Interface between driving and car

| Call | Meaning |
|---|---|
| `read_frame()` | the newest `FramePacket(timestamp, frame_idx, image)`, or nothing |
| `send_command(ControlCommand(wheel, speed))` | wheel 0-100, where 50 is straight and less is left; speed 0-100, where 0 is stop |
| `emergency_stop()` | stop now, wheels straight |
| `get_battery_status()` | Full, Medium or Empty |

### Interface between page and program

The page uses only these calls. They are meant for our own page, not as a public API.

| Call | Purpose |
|---|---|
| `GET /api/info`, `GET /api/state` | boards and driving versions; state of the current drive |
| `GET /api/events`, `GET /stream/drive` | live state; live pictures with their lane marks |
| `POST /api/session`, `POST /api/session/close` | open or end a drive |
| `POST /api/action`, `POST /api/heartbeat` | start, pause, speed limit and so on; "the page is still here" |
| `POST /api/estop` | emergency stop, from any page |
| `GET /api/runs`, `GET /api/runs/<name>/...` | recorded drives: list, picture, film, table |

### Data of one run

`original.mp4`, `overlay.mp4` and `telemetry.csv` (`time,frame,wheel,speed`, one row per picture) are always saved. Drives from the page and with the
real car add `diagnostics.csv` (what the program saw) and `run_meta.json` (driving version, laps, reasons for stopping).

## 4. One picture, from camera to wheel

```mermaid
sequenceDiagram
    participant C as Car
    participant G as Video thread
    participant L as Driving loop
    participant B as Background threads
    C->>G: picture
    G->>L: only the newest picture
    L->>L: find the lane
    L->>L: compute wheel and speed
    L->>C: command
    L-)B: draw, record, show, learn the map
```

The command goes out before anything is drawn or saved. If the background work is too slow, it skips pictures; the driving does not wait.

## 5. Safety states of the real car

```mermaid
stateDiagram-v2
    [*] --> Ready: connected
    Ready --> Waiting: no picture or link for 0.3 s / stop
    Waiting --> Ready: pictures are fresh again
    Waiting --> Fault: silent for 3.5 s / stop
    Ready --> EmergencyStop: ESTOP / stop
    Waiting --> EmergencyStop: ESTOP / stop
    Fault --> EmergencyStop: ESTOP / stop
    EmergencyStop --> Ready: released by a person, video is healthy
    Fault --> [*]: a person reconnects
```

"Stop" means neutral, repeated, because a single Wi-Fi packet may get lost. On top of this, every drive begins paused and moves only after START.

## 6. Decisions

| Decision | Rejected | Why |
|---|---|---|
| Classic image processing and PID | reinforcement learning | needs much training, hard to say why it fails, often breaks between simulator and car. Here every number can be read and corrected |
| Find lines by contrast | fixed colours | the track and the light may change on the day |
| Own simulator on photos of the boards | Gazebo, Webots, Unity | nothing to install, fast enough for tuning, same picture as our camera. [Comparison](simulator_review.md) |
| Keep only the newest picture | a queue of pictures | a queue turns every short delay into a lasting one |
| Compensate the delay of about 0.17 s in the controller | react only to what is seen now | the car would answer every turn too late and begin to swing |
| One complete settings file per version | one file with switches | an old recording can be analysed with exactly the settings that drove it |
| Web page | app for the phone | nothing to install, one page for PC and phone |
| The map is shown but does not steer | drive by the learned map | tried in the simulator: it saved no time, and a wrong map is a new risk |

## 7. Risks

| Risk | Chance | Damage | What we do |
|---|---|---|---|
| Wi-Fi drops during a drive | high | high | stop after 0.3 s, go on when the picture is back |
| Other light or another track on the day | high | high | contrast instead of colour, surface recognised automatically. One room with strong lamps still failed |
| Simulator nicer than reality | certain | medium | car measured with films from above; every version is tried on the real car before it becomes the default |
| Tight left turns | high | medium | the car turns less sharply to the left, so we drive clockwise |
| Battery empties during a race | medium | medium | estimate on the screen; never checked against a real discharge |

## 8. Open questions

- Why did version 6 lose the line in the room with stronger lamps?
- Can the car drive counter-clockwise reliably with a wider turn entry?
