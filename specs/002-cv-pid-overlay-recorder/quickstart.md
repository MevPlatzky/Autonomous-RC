# Quickstart Validation Guide: Phase 2 (CV, PID, Overlay & Race Recorder)

**Feature**: `002-cv-pid-overlay-recorder`  
**Date**: 2026-12-24  
**Contracts**: [pipeline-contracts.md](./contracts/pipeline-contracts.md) | **Data Model**: [data-model.md](./data-model.md)

---

## Prerequisites

- Python `>= 3.10` with dependencies installed from `requirements.txt` (`opencv-python`, `numpy`, `PyYAML`, `pytest`).
- Local reference media (gitignored) available under:
  - `reference/videos/` (Track A: `2026110811243200.mp4`, `2026110811251900.mp4`, `2026110811270800.mp4`; Track B: `4.mp4`–`8.mp4`).
  - `reference/images/1.jpeg` (Track C: pink `70×100 cm` poster board).
  - Optional smoke-test sample: `runs/smoke_test_20261224_172830/sample.mp4`.

---

## Scenario 1: Offline Unit & Integration Test Suite

```powershell
pytest
```

**Expected outcome**: All unit tests pass — including `test_config.py`, `test_protocol.py` (`min_effective_byte` deadzone & safe cap), `test_lane_detector.py` (dash gap coasting, solid-border rejection, checkered row rejection, Track A/B/C synthetic frames, color sampling), `test_pid_controller.py` (real `dt` clamping, anti-windup, tight-turn slowdown, zero reverse), `test_overlay.py`, and `test_race_recorder.py` (`time,frame,wheel,speed` schema, 1:1 count parity, dual modes). Integration tests pass or skip cleanly if reference media is absent.

---

## Scenario 2: Track A — Large Dark Mat with White Dashes

```powershell
python scripts/run_video_pipeline.py --video reference/videos/2026110811243200.mp4 --profile dark_mat_white_dash
```

**Expected outcome**:
- Prints summary showing sustained processing `>= 25 FPS` on CPU and high lane detection rate.
- Creates a timestamped folder under `runs/` containing playable `original.mp4`, playable `overlay.mp4` (yellow centerline, lookahead dot, `Wheel %`/`Speed %` bars, profile name, `FPS`), and `telemetry.csv` with exact header `time,frame,wheel,speed`.
- Frame count of `original.mp4` == frame count of `overlay.mp4` == data row count of `telemetry.csv`.

---

## Scenario 3: Track B — Tight `70×100 cm` White Poster Board with Black Dashes & Solid Borders

```powershell
python scripts/run_video_pipeline.py --video reference/videos/4.mp4 --profile white_board_black_dash
python scripts/run_video_pipeline.py --video reference/videos/7.mp4 --profile white_board_black_dash
```

**Expected outcome**:
- Same codebase runs unmodified; only `--profile` changes.
- Yellow centerline stays locked on the dashed centerline without snapping to the dark outer floor or long solid black borders during sharp corners.
- `speed` drops noticeably during sharp turns (`|wheel - 50|` high) and never goes negative.

---

## Scenario 4: Track C — Pink `70×100 cm` Poster Board Visual Verification (Still Image)

```powershell
python scripts/run_video_pipeline.py --image reference/images/1.jpeg --profile pink_board_black_dash
```

**Expected outcome**:
- Saves an annotated `overlay.png` inside a timestamped folder under `runs/` showing the detected yellow centerline on the pink track profile with HUD readouts.

---

## Scenario 5: Non-Track Resilience Check (`sample.mp4`)

```powershell
python scripts/run_video_pipeline.py --video runs/smoke_test_20261224_172830/sample.mp4 --profile dark_mat_white_dash
```

**Expected outcome**:
- Completes with exit code `0`, zero crashes, zero `NaN`/`inf` outputs.
- Transitions cleanly to `LOST` fallback and still emits synchronized `original.mp4`, `overlay.mp4`, and `telemetry.csv`.

---

## Scenario 6: Batch Execution & Profile Discovery

```powershell
python scripts/run_video_pipeline.py --list-profiles
python scripts/run_video_pipeline.py --dir reference/videos --profile dark_mat_white_dash --no-record
```

**Expected outcome**: Lists configured profiles (`dark_mat_white_dash`, `white_board_black_dash`, `pink_board_black_dash`, `light_on_dark`, `dark_on_light`) and processes every `.mp4` cleanly with per-video summary statistics.
