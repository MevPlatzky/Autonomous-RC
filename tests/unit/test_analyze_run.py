"""Offline tests for scripts/analyze_run.py on synthetic runs."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

from conftest import make_synthetic_mp4

DIAG_HEADER = (
    "frame,wall_time,state,lane,confidence,lateral_error,edge_bias,preview_heading,"
    "detect_ms,frame_age_ms,send_failures_total,fps"
)


@pytest.fixture(scope="module")
def ar() -> Any:
    path = Path(__file__).resolve().parents[2] / "scripts" / "analyze_run.py"
    spec = importlib.util.spec_from_file_location("analyze_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["analyze_run"] = module
    spec.loader.exec_module(module)
    return module


def make_run(ar: Any, wheel: Any, speed: Any = 50.0, dt: float = 0.04, times: Any = None) -> Any:
    wheel = np.asarray(wheel, dtype=float)
    n = len(wheel)
    t = np.arange(n) * dt if times is None else np.asarray(times, dtype=float)
    return ar.Run(Path("x"), t, np.arange(n), wheel, np.broadcast_to(np.asarray(speed, dtype=float), (n,)).copy())


def write_run(run_dir: Path, rows: list[tuple[float, int, float, float]]) -> Path:
    run_dir.mkdir(parents=True)
    with (run_dir / "telemetry.csv").open("w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(("time", "frame", "wheel", "speed"))
        out.writerows(rows)
    return run_dir


def snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_newest_live_run_uses_the_name_and_ignores_sim(ar: Any, tmp_path: Path) -> None:
    names = ("live_20261225_081902", "live_20261224_235959", "sim_20270101_000000", "live_notes")
    for name in names:  # live_20261224 is created after the newer one: mtime must not matter
        (tmp_path / name).mkdir()
    assert ar.newest_live_run(tmp_path).name == "live_20261225_081902"
    (tmp_path / "live_20261225_081902_1").mkdir()
    assert ar.newest_live_run(tmp_path).name == "live_20261225_081902_1"
    assert ar.newest_live_run(tmp_path / "missing") is None


def test_saturation_is_weighted_by_time_and_ignores_stops(ar: Any) -> None:
    run = make_run(ar, [0, 100, 50, 0, 0], speed=[50, 50, 50, 0, 0], times=[0.0, 0.1, 0.4, 1.0, 5.0])
    left, right = ar.saturation_pct(run)
    assert left == pytest.approx(10.0)
    assert right == pytest.approx(30.0)


def test_reversals_count_only_large_swings(ar: Any) -> None:
    assert ar.reversals(np.array([10, 50, 90, 60, 40, 80, 5.0])) == 2
    assert ar.reversals(np.array([45, 55, 45, 55.0])) == 0


def test_stalls_and_sag_only_while_driving(ar: Any) -> None:
    times = np.concatenate([np.arange(50) * 0.04, 2.2 + np.arange(8) * 0.2, [3.64, 9.0]])
    speed = np.full(len(times), 50.0)
    speed[-2:] = 0.0  # the long gap between the stopped rows is not a stall
    run = make_run(ar, np.full(len(times), 50.0), speed=speed, times=times)
    found = ar.stalls(run)
    assert len(found) == 8
    assert found[0] == (pytest.approx(1.96), pytest.approx(0.24))
    start, end, lowest = ar.fps_sag(run)
    assert 1.5 < start < 2.5 and end > 3.0 and lowest == pytest.approx(5.0, abs=1.0)


def test_stall_that_ended_the_drive_is_reported_with_its_real_length(ar: Any) -> None:
    # The picture froze for 1.2 s and the watchdog stopped the car. telemetry.csv shows at most 0.5 s.
    run = make_run(ar, np.full(4, 50.0), speed=[50, 50, 0, 0], times=[0.0, 0.04, 0.54, 0.58])
    assert ar.stalls(run) == [(pytest.approx(0.04), pytest.approx(0.5))]
    run.diagnostics = {"wall_time": np.array([0.0, 0.04, 1.24, 1.28])}
    assert ar.stalls(run) == [(pytest.approx(0.04), pytest.approx(1.2))]


def test_send_failures_count_only_this_recording(ar: Any) -> None:
    failed, rows = ar.send_failures(np.array([np.nan, 7, 7, 9, 0, 1.0]))  # 7 older ones, then a reconnect
    assert failed == 3 and list(rows) == [3, 5]
    assert ar.send_failures(np.array([4.0]))[0] == 0


def test_short_drive_is_scored_when_there_is_nothing_else(ar: Any) -> None:
    run = make_run(ar, np.full(40, 50.0), speed=[50.0] * 20 + [0.0] * 20)
    run.lane = np.array(["TRACKING"] * 10 + ["LOST"] * 30)
    (moment,) = ar.critical_moments(run)
    assert run.time[moment.row] == pytest.approx(0.4)


def test_warm_up_does_not_reset_the_detector_inside_the_previous_drive(
    ar: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = write_run(tmp_path / "r", [(i * 0.04, i, 50.0, 0.0 if 20 <= i < 25 else 40.0) for i in range(40)])
    make_synthetic_mp4(run_dir / "original.mp4", num_frames=40)
    calls: list[Any] = []
    real = ar.lane_detector.LaneDetector

    class Spy(real):  # type: ignore[misc, valid-type]
        def reset(self) -> None:
            calls.append("reset")
            super().reset()

        def detect(self, packet: Any) -> Any:
            calls.append(packet.frame_idx)
            return super().detect(packet)

    monkeypatch.setattr(ar.lane_detector, "LaneDetector", Spy)
    run = ar.load_run(run_dir)
    ar.redetect(run, ar.load_config(ar.pick_config(run, None)[0]))
    after_reset = [b for a, b in zip(calls, calls[1:]) if a == "reset" and b != "reset"]
    assert after_reset == [0, 20]


def test_slow_start_is_seen_in_the_onboard_video(ar: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "original.mp4").touch()
    run = make_run(ar, np.full(80, 50.0))
    run.path = tmp_path

    def frames(*_: Any) -> Any:  # an edge that creeps 0.4 px per frame from frame 30 on
        for i in range(80):
            image = np.full((202, 360, 3), 200, dtype=np.uint8)
            x = 100 + int(0.4 * max(0, i - 30))
            image[:, x : x + 4] = image[:, x + 100 : x + 104] = 0
            yield i, image

    monkeypatch.setattr(ar, "_read_small", frames)
    ar.redetect(run, ar.load_config(ar.pick_config(run, None)[0]))
    assert run.fpv_motion_s == pytest.approx(30 * 0.04, abs=0.3)


def yaw_response(wheel: np.ndarray, delay_rows: int, lag_s: float, dt: float = 0.04) -> np.ndarray:
    """Yaw rate of a car that turns wider to the left, seen `delay_rows` after each command."""
    out, state = [], 0.0
    for i in range(len(wheel)):
        offset = (wheel[max(0, i - delay_rows)] - 50.0) / 50.0
        state += dt / (lag_s + dt) * (offset - state)
        out.append(state * (0.5 if state < 0.0 else 0.9))
    return np.array(out)


def test_steering_delay_is_recovered_from_the_yaw_rate(ar: Any) -> None:
    rng = np.random.default_rng(3)
    wheel = np.repeat(rng.uniform(0.0, 100.0, 40), 10)
    run = make_run(ar, wheel)
    run.yaw_rate = yaw_response(wheel, 9, 0.12) + rng.normal(0.0, 0.1, len(wheel))
    run.yaw_rate[::50] = 5.0  # wrong matches
    fit = ar.steering_delay(run)
    assert fit.delay_s + fit.lag_s == pytest.approx(0.48, abs=0.08)
    assert fit.r2 > 0.6 and fit.low_s <= fit.delay_s + fit.lag_s <= fit.high_s


def test_no_steering_delay_without_a_clear_answer(ar: Any) -> None:
    rng = np.random.default_rng(3)
    wheel = np.repeat(rng.uniform(0.0, 100.0, 40), 10)
    yaw = yaw_response(wheel, 9, 0.12)
    run = make_run(ar, wheel)
    assert ar.steering_delay(run) is None  # no video
    run.yaw_rate = yaw[::-1].copy()  # the picture does something else
    assert ar.steering_delay(run) is None
    run.yaw_rate = -yaw  # turns against the wheel
    assert ar.steering_delay(run) is None
    straight = make_run(ar, np.full(400, 50.0))
    straight.yaw_rate = yaw
    assert ar.steering_delay(straight) is None
    short = make_run(ar, wheel[:80])
    short.yaw_rate = yaw[:80]
    assert ar.steering_delay(short) is None


def test_yaw_rate_is_positive_when_the_nose_turns_right(ar: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "original.mp4").touch()
    run = make_run(ar, np.full(20, 50.0))
    run.path = tmp_path
    room = np.random.default_rng(1).integers(0, 255, (25, 60, 3), dtype=np.uint8).repeat(8, 0).repeat(8, 1)
    # The scene slides 4 px to the left per frame.
    monkeypatch.setattr(ar, "_read_small", lambda *_: ((i, room[:, 4 * i : 4 * i + 360].copy()) for i in range(20)))
    ar.redetect(run, ar.load_config(ar.pick_config(run, None)[0]))
    assert np.isnan(run.yaw_rate[0])
    assert run.yaw_rate[1:] == pytest.approx(4 / 360 / 0.04, rel=0.1)


def test_critical_moments_rank_the_lane_exit_first_and_ignore_stops(ar: Any) -> None:
    wheel = np.full(500, 50.0)
    wheel[40:50], wheel[55:75] = 0.0, 100.0  # thrown left, then right
    speed = np.full(500, 60.0)
    speed[400:] = 0.0
    run = make_run(ar, wheel, speed)
    run.lane = np.full(500, "TRACKING", dtype="<U8")
    run.lane[410:480] = "LOST"  # the car is already stopped
    run.lane[200:206] = "COASTING"
    run.error = np.zeros(500)
    run.error[300] = -0.9
    run.border = np.full(500, np.nan)
    run.border[58:62], run.border[62:66], run.border[66:70] = -0.05, 0.06, -0.05
    moments = ar.critical_moments(run)
    assert len(moments) == 3
    assert 2.1 < run.time[moments[0].row] < 2.9
    text = " ".join(moments[0].notes)
    assert "went LEFT across it, then back RIGHT" in text and "full LEFT to full RIGHT" in text
    assert [round(float(run.time[m.row])) for m in moments[1:]] == [12, 8]
    assert all(run.speed[m.row] > 0 for m in moments)


def test_one_crossing_in_a_long_episode_is_one_moment(ar: Any) -> None:
    run = make_run(ar, np.full(500, 50.0))
    run.error = np.full(500, 0.9)  # in trouble for 20 s, so the episode is cut at 10 s (row 250)
    run.border = np.full(500, np.nan)
    run.border[200:300] = np.linspace(-0.08, 0.08, 100)
    crossings = [m for m in ar.critical_moments(run) if any("solid line" in note for note in m.notes)]
    assert len(crossings) == 1
    assert run.time[crossings[0].row] == pytest.approx(8.0)


def test_lost_lane_is_a_critical_moment(ar: Any) -> None:
    run = make_run(ar, np.full(100, 50.0))
    run.lane = np.full(100, "TRACKING", dtype="<U8")
    run.lane[50:60] = "LOST"
    (moment,) = ar.critical_moments(run)
    assert run.time[moment.row] == pytest.approx(2.0)
    assert "LOST for 0.40 s from 2.00 s" in moment.notes[0]


def test_bottom_border_offset_needs_a_border_reaching_the_car(ar: Any) -> None:
    from types import SimpleNamespace

    lane = SimpleNamespace(left_border_points=((150, 120), (170, 198)), right_border_points=((190, 150),))
    assert ar.bottom_border_offset(lane, 360, 202) == pytest.approx(170 / 360 - 0.5)
    lane.left_border_points = ()
    assert np.isnan(ar.bottom_border_offset(lane, 360, 202))


def test_diagnostics_are_joined_by_frame_and_reported(ar: Any, tmp_path: Path, capsys: Any) -> None:
    n = 60
    run_dir = write_run(tmp_path / "live_20260101_000000", [(i * 0.04, i + 5, 50.0, 40.0) for i in range(n)])
    rows = [DIAG_HEADER]
    for i in range(n):
        lane = "LOST" if 30 <= i < 45 else "TRACKING"
        failures = "" if i == 0 else (2 if i >= 20 else 0)
        rows.append(f"{i + 5},{i * 0.04},RUNNING,{lane},0.9,0.1,0,0,8.0,,{failures},25")
    (run_dir / "diagnostics.csv").write_text("\n".join(rows), encoding="utf-8")
    stop = {"t": 2.4, "state": "PAUSED", "reason": "lane_lost"}
    meta = {"config": "config.tuned.yaml", "stop_events": [stop]}
    (run_dir / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    before = snapshot(run_dir)
    assert ar.main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "LOST 25.0%  [diagnostics.csv]" in out
    assert "config.tuned.yaml (run_meta.json)" in out
    assert "2 failed at 0.80 s" in out
    assert "Frame age    : not recorded" in out
    assert "2.4 s PAUSED (lane_lost)" in out
    assert "lane LOST for 0.60 s from 1.20 s" in out
    assert snapshot(run_dir) == before


def test_stages_and_waits_are_reported_when_recorded(ar: Any, tmp_path: Path, capsys: Any) -> None:
    n = 20
    run_dir = write_run(tmp_path / "r", [(i * 0.04, i, 50.0, 40.0) for i in range(n)])
    rows = [DIAG_HEADER + ",grab_ms,convert_ms,queue_ms,perceive_ms,control_ms,send_ms"]
    for i in range(n):
        stages = ",,,,," if i == 0 else "30.0,2.0,1.0,8.0,0.1,0.4"  # empty when unknown
        rows.append(f"{i},{i * 0.04},RUNNING,TRACKING,0.9,0.1,0,0,8.5,9,0,25,{stages}")
    (run_dir / "diagnostics.csv").write_text("\n".join(rows), encoding="utf-8")
    meta = {"stop_events": [], "stalls": [{"t": 0.4, "duration": 0.7, "cause": "video"}]}
    (run_dir / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert ar.main([str(run_dir), "--no-sheet"]) == 0
    out = capsys.readouterr().out
    assert "grab 30.0/30.0, convert 2.0/2.0, queue 1.0/1.0, perceive 8.0/8.0, control 0.1/0.1, send 0.4/0.4 ms" in out
    assert "Arrival -> command: p50 12 / p95 12 / max 12 ms" in out
    assert "Waited out   : 0.40 s (0.70 s, video)" in out
    assert "Steer delay  : unknown (no video)" in out


def test_no_stops_is_not_reported_as_unknown(ar: Any, tmp_path: Path, capsys: Any) -> None:
    run_dir = write_run(tmp_path / "r", [(i * 0.04, i, 50.0, 40.0) for i in range(5)])
    (run_dir / "run_meta.json").write_text(json.dumps({"stop_events": []}), encoding="utf-8")
    assert ar.main([str(run_dir), "--no-sheet"]) == 0
    assert "Stop events  : none" in capsys.readouterr().out


def test_missing_video_and_metadata_still_give_a_report(ar: Any, tmp_path: Path, capsys: Any) -> None:
    run_dir = write_run(tmp_path / "r", [(i * 0.04, i, 100.0, 40.0) for i in range(40)])
    assert ar.main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "Wi-Fi sends  : not recorded in this run" in out
    assert "Lane         : unknown" in out
    assert "right 100.0%" in out
    assert "no overhead video" in out


@pytest.mark.parametrize("speed", [0.0, 40.0])
def test_one_row_telemetry(ar: Any, tmp_path: Path, capsys: Any, speed: float) -> None:
    run_dir = write_run(tmp_path / "r", [(0.0, 0, 50.0, speed)])
    make_synthetic_mp4(run_dir / "original.mp4", num_frames=1)
    assert ar.main([str(run_dir)]) == 0
    assert "Critical moments: none found" in capsys.readouterr().out


def test_missing_or_empty_telemetry_is_a_clear_error(ar: Any, tmp_path: Path, capsys: Any) -> None:
    assert ar.main([str(tmp_path)]) == 1
    assert ar.main([str(write_run(tmp_path / "empty", []))]) == 1
    assert "telemetry.csv" in capsys.readouterr().err


def test_sheet_never_overwrites(ar: Any, tmp_path: Path) -> None:
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    target = tmp_path / "debug_sheet.png"
    target.write_bytes(b"mine")
    (tmp_path / "debug_sheet_2.png").write_bytes(b"also mine")
    assert ar.save_new(image, target).name == "debug_sheet_3.png"
    assert target.read_bytes() == b"mine"
    assert (tmp_path / "debug_sheet_2.png").read_bytes() == b"also mine"


def test_video_run_writes_only_a_new_sheet(ar: Any, tmp_path: Path, capsys: Any) -> None:
    n = 60  # full left, then full right: one swing, found without any lane information
    run_dir = write_run(tmp_path / "r", [(i * 0.04, i, 0.0 if i < 30 else 100.0, 40.0) for i in range(n)])
    make_synthetic_mp4(run_dir / "original.mp4", num_frames=n)
    make_synthetic_mp4(run_dir / "OVERHEAD.MP4", num_frames=n)
    before = snapshot(run_dir)
    assert ar.main([str(run_dir), "--overhead-offset", "0.2"]) == 0
    after = snapshot(run_dir)
    assert "re-detected" in capsys.readouterr().out
    assert set(after) - set(before) == {"debug_sheet.png"}
    assert {k: after[k] for k in before} == before
