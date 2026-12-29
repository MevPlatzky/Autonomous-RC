# Software Requirements Specification

**Autonomous RC car** · version 2.0 · 29 December 2026

## 1. Introduction

**Purpose.** This document says what the system must do, in statements that can be tested. How it is built is in the [design](design.md), and what we
measured on the car is in [hardware](hardware.md).

**Goal.** A toy car drives as many laps as possible in 60 seconds on a track it does not know, using only its own camera, without leaving its lane
and without a human touching the controls. **The goal is reached with one full lap in under 60 seconds.**

**Words**

| Word | Meaning |
|---|---|
| Lane | the road between its two outer lines, with a dashed line in the middle |
| Leaving the lane | the middle of the car crosses an outer line; a wheel on the line does not count |
| Wheel | steering in percent: 0 full left, 50 straight, 100 full right |
| Speed | throttle command in percent, 0 is stop; not a measured speed |
| Overlay | the film with the detected line, wheel and speed drawn on it |

## 2. Overall description

### Users

| User | Wants to | Knows |
|---|---|---|
| Driver | start a drive and see it succeed | how to use a phone; no programming |
| Developer | improve the driving and prove that it is better | Python |
| Spectator | follow the drive on an own phone | nothing about the system |

### Environment and limits

- A PC with Windows 11 and Python 3.11 or newer; no graphics card needed.
- A toy car with a Wi-Fi camera, about 25 pictures a second. The car reports neither its speed nor its battery.
- Tracks drawn on boards from 70 x 100 cm, with lines that contrast with the road.

### Not included

Neural networks and reinforcement learning, obstacles and other cars, reversing in a race, protection against attackers.

### Assumptions

The car starts inside the lane, facing clockwise. A person stands beside it during every real drive.

## 3. Functional requirements

Priority: **M** must, **S** should, **C** could.

### Driving

| ID | Requirement | Priority |
|---|---|---|
| REQ-01 | The system shall choose steering and speed from the pictures of the car's camera only. | M |
| REQ-02 | The system shall complete at least one lap in under 60 s, clockwise, without leaving the lane. | M |
| REQ-03 | The system shall drive from START to the end of the race without any human input. | M |
| REQ-04 | The system shall recognise by itself whether the track has dark lines on a light road or light lines on a dark road. | M |
| REQ-05 | The system shall keep following the lane across the gaps of the dashed line. | M |
| REQ-06 | The system shall drive slower in turns than on straights. | M |
| REQ-07 | The system shall end a race after 60 s if the driver chose this. | S |
| REQ-08 | The system shall count the laps and show the time of each one, within 0.5 s of a film from above. | S |

### Films and recordings

| ID | Requirement | Priority |
|---|---|---|
| REQ-10 | The system shall draw the middle of the lane in yellow, and wheel and speed in percent, on every picture in which it sees the lane. | M |
| REQ-11 | The system shall do the same for a recorded film. | M |
| REQ-12 | The system shall save for every recorded drive the original film, the overlay film, and a table with the columns `time,frame,wheel,speed` and one row per saved picture. | M |
| REQ-13 | The system shall list the recorded drives and play them back. | S |

### Simulator and tuning

| ID | Requirement | Priority |
|---|---|---|
| REQ-14 | The system shall offer a simulator that gives the driving part only pictures, as the real car does. | M |
| REQ-15 | The simulator shall report laps, lap times and how often the car left the lane. | M |
| REQ-16 | The system shall search for better driving settings automatically and save them as a new file. | M |

### Web page

| ID | Requirement | Priority |
|---|---|---|
| REQ-17 | The driver shall be able to start, pause and stop a drive in the browser of a PC or a phone, without installing anything on it. | M |
| REQ-18 | The page shall show the live picture, wheel, speed, laps and time during the drive. | M |
| REQ-19 | Only the browser that opened a drive shall be able to change it; every browser shall be able to pause it. | S |

### Safety

| ID | Requirement | Priority |
|---|---|---|
| REQ-20 | The real car shall not move before the driver presses START. | M |
| REQ-21 | On an emergency stop the system shall send the stop command at once and stay stopped until a person releases it. | M |
| REQ-22 | The system shall stop the car when no new picture arrives for 0.3 s. | M |
| REQ-23 | After 3.5 s without pictures the car shall stay stopped until a person reconnects it. | M |
| REQ-24 | The system shall stop the real car when the driver's browser is silent for 2 s. | M |
| REQ-25 | The system shall send the stop command when the program ends or fails. | M |
| REQ-26 | The system shall stop the car when it loses the lane. | M |
| REQ-27 | The system shall show the battery as Full, Medium or Empty. | C |
| REQ-28 | The system shall offer a check of a new car: forward, backward, left, right, camera and emergency stop. | M |

## 4. Non-functional requirements

| ID | Requirement | Priority |
|---|---|---|
| NFR-01 | The system shall process at least 20 pictures a second on a PC without using a graphics card. | M |
| NFR-02 | In a real drive, 95 % of the commands shall be sent within 50 ms after their picture arrived. | M |
| NFR-03 | Recording, map and web page shall not delay a command. | M |
| NFR-04 | A person who does not program shall start a simulated drive within 5 minutes, with only the README and an installed Python. | S |
| NFR-05 | After installation the system shall work without internet. | M |
| NFR-06 | All driving settings shall be in one file per version, and a file with an impossible value shall be refused. | S |
| NFR-07 | No shape and no colour of a particular track shall be stored in the program. | M |

## 5. External interfaces

| Interface | Description |
|---|---|
| Car | commands and video over the car's own Wi-Fi: [hardware](hardware.md#control-protocol) |
| Driver | web page, in Hebrew; keys `SPACE` start and pause, `X` emergency stop |
| Files | one folder per run: [design](design.md#data-of-one-run) |

## 6. Use cases

```mermaid
flowchart LR
    D([Driver]) --- U1(UC-1 Try it in the simulator)
    D --- U2(UC-2 Race with the real car)
    D --- U3(UC-3 Watch an earlier drive)
    S([Spectator]) --- U3
    E([Developer]) --- U4(UC-4 Mark a recorded film)
    E --- U5(UC-5 Find better settings)
```

### UC-1 Try it in the simulator

- **Actor:** driver. **Before:** the program is running and its page is open.
- **Steps:** 1. The driver chooses the simulator and a board. 2. The system shows the starting position. 3. The driver presses START.
  4. The system counts down with a traffic light and drives. 5. After 60 s it stops and shows the laps and their times.
- **Otherwise:** 1a. Another drive is open: the system offers to join it or to end it. 4a. The driver presses START again during the countdown: the start is cancelled.
- **After:** the result is on the screen, and the drive is saved if recording was on.

### UC-2 Race with the real car

- **Actor:** driver. **Before:** the PC is in the car's Wi-Fi, and the car stands inside the lane, facing clockwise.
- **Steps:** 1. The driver chooses the real car. 2. The system connects and shows the live picture with the detected line; the car stands still.
  3. The driver checks the line and presses START. 4. The system drives and counts laps. 5. After 60 s it stops the car and shows the result.
- **Otherwise:**
  - 2a. The car does not answer: the system says so, and nothing is sent.
  - 4a. The picture stops for 0.3 s: the car stops, and goes on by itself when the picture is back. After 3.5 s a person must reconnect.
  - 4b. The lane is lost: the car stops and waits for the driver.
  - 4c. The driver presses ESTOP: the car stops and stays stopped until released.
  - 4d. The page disappears: the car stops after 2 s.
- **After:** the car stands still, and the drive is saved with the reason for every stop.

### UC-3 Watch an earlier drive

- **Actor:** driver or spectator. **Before:** at least one recorded drive.
- **Steps:** 1. The user chooses a drive from the list. 2. The system plays the film with wheel and speed as curves. 3. The user jumps to any moment.
- **Otherwise:** 2a. A film is damaged: the system says so, and the other drives still work. 2b. The real car is driving: playing waits, because the drive comes first.
- **After:** nothing has changed.

### UC-4 Mark a recorded film

- **Actor:** developer. **Before:** a film from the car's camera.
- **Steps:** 1. The developer names the film. 2. The system finds the lane in every picture. 3. It saves the overlay film and the table.
- **Otherwise:** 1a. There is no such file: the system says so. 2a. No track can be seen: the film is saved without a yellow line.
- **After:** three new files; the film itself is unchanged.

### UC-5 Find better settings

- **Actor:** developer. **Before:** a settings file to start from.
- **Steps:** 1. The developer starts the search. 2. The system drives many short simulated drives and scores each one. 3. It compares the best settings
  with the old ones in full drives. 4. It saves them as a new file.
- **Otherwise:** 3a. Nothing is better: the old values remain the best.
- **After:** the starting file is unchanged.

## 7. Traceability

Every requirement with its use case, the part of the program that fulfils it, and its proof. Names that begin with `test_` are automated tests.
**Partly** and **Open** are gaps we know of.

| Requirement | Use case | Part | Proof | Status |
|---|---|---|---|---|
| REQ-01 | UC-1, 2 | perception, control | `test_strict_blindfold_packet_isolation` | Passed |
| REQ-02 | UC-1, 2 | whole system | [simulator benchmark](testing_strategy.md#3-simulator-benchmark), [films from above](records.md) | Passed on boards 4, 5 and 6; not in one room with strong lamps |
| REQ-03 | UC-1, 2 | web | `test_simulator_drives_streams_and_records`, films from above | Passed |
| REQ-04 | UC-1, 2, 4 | perception | `test_auto_decides_the_surface_on_the_first_frame`, `test_auto_surface_never_flips_on_real_video` | Passed; a dark track only on films |
| REQ-05 | UC-1, 2 | perception | `test_gap_coasting_then_lost_fallback` | Passed |
| REQ-06 | UC-1, 2 | control | `test_adaptive_cornering_slowdown_and_no_reverse` | Passed |
| REQ-07 | UC-1, 2 | web | `test_race_stops_after_the_limit_and_start_begins_a_new_one` | Passed |
| REQ-08 | UC-1, 2 | mapping | `test_laps_are_counted_at_the_starting_place_although_the_turn_drifts`, [two drives against films](training_and_benchmark.md#52-our-own-real-car-runs) | Passed |
| REQ-10 | UC-1, 2, 4 | perception | `test_overlay_draws_yellow_centerline_and_preserves_input` | Passed |
| REQ-11 | UC-4 | recorded video | `test_track_b_pipeline_runs_realtime_and_syncs` | Passed |
| REQ-12 | UC-1, 2, 4 | recording | `test_offline_lossless_three_artifact_parity`, `test_live_drop_oldest_stays_synchronized` | Passed |
| REQ-13 | UC-3 | web | `test_gallery_lists_plays_and_survives_corrupt_files` | Passed |
| REQ-14 | UC-1, 5 | simulation | `test_strict_blindfold_blackout_and_blank_board` | Passed |
| REQ-15 | UC-1, 5 | simulation | `test_direction_cw_vs_ccw_and_non_stopping_multi_lap`, `test_shortcut_across_lanes_is_counted_and_not_credited` | Passed |
| REQ-16 | UC-5 | tuner | run by hand; its result is `configs/config.tuned.yaml` | Partly: no automated test |
| REQ-17 | UC-1, 2 | web | `test_simulator_drives_streams_and_records`, tried by hand on a PC | Partly: phone sizes checked in a browser, not on a real phone |
| REQ-18 | UC-1, 2 | web | `test_simulator_drives_streams_and_records` | Passed |
| REQ-19 | UC-2 | web | `test_only_the_controller_may_change_a_moving_car_but_anyone_may_pause` | Passed |
| REQ-20 | UC-2 | web | `test_real_car_starts_paused_and_moves_only_after_start` | Passed |
| REQ-21 | UC-2 | real car | `test_estop_works_from_any_state_and_needs_rearm_then_start`, tried on the real car | Passed |
| REQ-22 | UC-2 | real car | `test_one_second_without_video_stops_the_car_and_driving_resumes_by_itself` | Passed |
| REQ-23 | UC-2 | real car | `test_link_silence_above_the_limit_is_a_latched_fault` | Passed |
| REQ-24 | UC-2 | web | `test_dead_man_pauses_the_real_car_and_reconnect_does_not_resume` | Passed |
| REQ-25 | UC-2 | real car | `test_context_manager_sends_stop_burst_on_unhandled_exception`, `test_shutdown_and_leaving_send_the_stop_burst` | Passed |
| REQ-26 | UC-2 | driving loop | `test_lost_lane_stops_then_pauses_or_auto_resumes` | Passed |
| REQ-27 | UC-2 | hardware | `test_battery_runtime_transitions_pause_and_reset` | Partly: the times are estimates |
| REQ-28 | UC-2 | hardware | [check by hand](testing_strategy.md#41-smoke-test), 24 December 2026 | Passed |
| NFR-01 | UC-2, 4 | perception | `test_track_a_pipeline_runs_realtime_and_syncs`, [measured](training_and_benchmark.md#5-real-videos) | Passed |
| NFR-02 | UC-2 | driving loop | [four real drives](training_and_benchmark.md#52-our-own-real-car-runs): 44 to 45 ms | Passed |
| NFR-03 | UC-2 | driving loop | `test_loop_sends_before_drawing_and_never_reprocesses_a_frame`, `test_a_map_that_is_only_shown_never_delays_the_command` | Passed |
| NFR-04 | UC-1 | README | - | Open: nobody new has tried it with a clock |
| NFR-05 | UC-1, 2 | web | `test_static_pages_hero_fallback_and_traversal` | Passed |
| NFR-06 | UC-5 | settings | `test_invalid_config_values_rejected` | Passed |
| NFR-07 | UC-1, 2 | perception | `test_pink_board_tracking_and_color_sampling`, `test_white_dashes_on_dark_mat_are_not_off_hue` | Passed |
