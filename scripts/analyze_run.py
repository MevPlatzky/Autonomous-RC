"""Fast "what happened in that run" report for one recorded race folder.

Reads telemetry.csv (plus diagnostics.csv and run_meta.json when present), re-runs the lane detector
over the driven part of original.mp4 and prints one compact report. Existing files are never changed;
the only output is a new debug_sheet.png (debug_sheet_2.png, ... if that name is taken).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any, Iterator

import cv2
import numpy as np

# Allow running directly as `python scripts/analyze_run.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception import lane_detector

CONFIG_DIR = _REPO_ROOT / "configs"
CONFIG_ORDER = (
    "config.live_v6.yaml",
    "config.live_v3.yaml",
    "config.live_v2.yaml",
    "config.live_v1.yaml",
    "config.tuned.yaml",
    "config.yaml",
)
OVERHEAD_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

STALL_S = 0.15  # longer frame intervals count as a stream stall
SAT_LEFT, SAT_RIGHT = 1.0, 99.0  # wheel % that counts as pinned
REVERSAL_MIN = 25.0  # both sides of a reversal must be at least this far from 50
SWING_S = 1.0  # pinned on one side, then on the other within this time
MIN_STRETCH_S = 1.0  # shorter drives are failed start attempts, not scored
UNDER_CAR = 0.10  # border this close to the bottom centre (share of width) is under the car
BIG_ERROR = 0.5
MERGE_GAP_S = 1.0  # trouble closer than this is one moment
MAX_EPISODE_S = 10.0
SEPARATION_S = 1.5
SHEET_OFFSETS_S = (-0.8, -0.3, 0.0, 0.5)
MOTION_LAG_S = 0.3  # a slow start is invisible between neighbouring frames
WARMUP_ROWS = 12  # stopped frames fed to the detector before each drive
# Stage timings of diagnostics.csv, in the order in which they happen. The picture arrives after the first.
STAGES = ("grab_ms", "convert_ms", "queue_ms", "perceive_ms", "control_ms", "send_ms")
YAW_STRIP = (0.06, 0.53)  # picture rows (share of height) above the road, where only a yaw moves the scene
FIT_DT = 0.04
FIT_DELAYS = 21  # pure delays 0 .. 0.8 s in steps of FIT_DT
FIT_LAGS_S = np.arange(0.0, 0.61, 0.04)
MIN_FIT_S = 5.0  # driving time needed for a steering delay
MIN_FIT_R2 = 0.35  # five real runs: 0.50 to 0.90, with the commands of another run at most 0.14


@dataclass
class Run:
    """Aligned per-row arrays of one recording (row i = video frame i)."""

    path: Path
    time: np.ndarray
    frame: np.ndarray
    wheel: np.ndarray
    speed: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, np.ndarray] | None = None
    lane: np.ndarray | None = None  # TRACKING / COASTING / LOST, "" = unknown
    error: np.ndarray | None = None
    border: np.ndarray | None = None  # signed bottom border offset from the centre, NaN = none
    profiles: Counter[str] = field(default_factory=Counter)
    fpv_motion_s: float | None = None
    yaw_rate: np.ndarray | None = None  # picture widths per second since the previous row, + = right

    @property
    def driving(self) -> np.ndarray:
        return self.speed > 0.0

    @property
    def dt(self) -> np.ndarray:
        """Time each command was held (the last row holds nothing)."""
        return np.append(np.clip(np.diff(self.time), 0.0, None), 0.0)

    @property
    def gaps(self) -> np.ndarray:
        """Real frame intervals. The clock of telemetry.csv never advances more than 0.5 s per frame."""
        gaps = np.diff(self.time)
        if self.diagnostics is None:
            return gaps
        wall = np.diff(self.diagnostics["wall_time"])
        return np.where(np.isfinite(wall), wall, gaps)


@dataclass(frozen=True)
class SteeringDelay:
    """Time from a wheel command until the picture shows the turn."""

    delay_s: float
    lag_s: float
    r2: float  # share of the yaw rate that the commands explain
    low_s: float  # totals that fit almost as well
    high_s: float


@dataclass
class Moment:
    start: float
    end: float
    row: int  # key row: the crossing, the loss or the largest error
    score: float
    notes: list[str]


# --- loading


def newest_live_run(runs_dir: Path) -> Path | None:
    """Newest live_<date>_<time>[_n] folder by the timestamp in its name."""
    found = []
    for path in runs_dir.glob("live_*"):
        match = re.fullmatch(r"live_(\d{8}_\d{6})(?:_(\d+))?", path.name)
        if match and path.is_dir():
            found.append((match[1], int(match[2] or 0), path))
    return max(found)[2] if found else None


def find_overhead(run_dir: Path) -> Path | None:
    return next(
        (
            p
            for p in sorted(run_dir.iterdir())
            if p.is_file() and p.stem.lower() == "overhead" and p.suffix.lower() in OVERHEAD_EXTS
        ),
        None,
    )


def _float(text: str | None) -> float:
    try:
        return float(text or "nan")
    except ValueError:
        return float("nan")


def load_run(run_dir: Path) -> Run:
    telemetry = run_dir / "telemetry.csv"
    if not telemetry.is_file():
        raise FileNotFoundError(f"no telemetry.csv in {run_dir}")
    with telemetry.open(newline="", encoding="utf-8") as handle:
        rows = [[_float(r.get(k)) for k in ("time", "frame", "wheel", "speed")] for r in csv.DictReader(handle)]
    rows = [r for r in rows if np.all(np.isfinite(r))]  # a killed run can end in half a row
    if not rows:
        raise ValueError(f"telemetry.csv in {run_dir} has no data rows")
    data = np.array(rows)
    run = Run(run_dir, data[:, 0], data[:, 1].astype(int), data[:, 2], data[:, 3])
    try:
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        run.meta = meta if isinstance(meta, dict) else {}
    except (OSError, ValueError):
        pass
    _load_diagnostics(run)
    return run


def _load_diagnostics(run: Run) -> None:
    path = run.path / "diagnostics.csv"
    if not path.is_file():
        return
    with path.open(newline="", encoding="utf-8") as handle:
        by_frame = {int(_float(r.get("frame"))): r for r in csv.DictReader(handle) if np.isfinite(_float(r.get("frame")))}
    if not by_frame:
        return
    rows = [by_frame.get(int(f), {}) for f in run.frame]
    run.diagnostics = {
        key: np.array([_float(r.get(key)) for r in rows])
        for key in ("wall_time", "lateral_error", "detect_ms", "frame_age_ms", "send_failures_total", *STAGES)
    }
    run.diagnostics["state"] = np.array([r.get("state") or "" for r in rows])
    run.lane = np.array([r.get("lane") or "" for r in rows])
    run.error = run.diagnostics["lateral_error"]


def pick_config(run: Run, override: Path | None) -> tuple[Path, str]:
    """Config path and where the choice came from."""
    if override is not None:
        return override, "--config"
    name = run.meta.get("config")
    if name and (CONFIG_DIR / str(name)).is_file():
        return CONFIG_DIR / str(name), "run_meta.json"
    path = next(p for p in (CONFIG_DIR / n for n in CONFIG_ORDER) if p.is_file())
    return path, f"'{name}' not found, using default" if name else "not recorded, assumed"


# --- small metrics


def segments(mask: np.ndarray, t: np.ndarray, merge_gap_s: float = 0.0) -> list[tuple[int, int]]:
    """[first, last] row of every True run; runs at most merge_gap_s apart are joined."""
    out: list[tuple[int, int]] = []
    for i in np.flatnonzero(mask):
        i = int(i)
        if out and (i == out[-1][1] + 1 or t[i] - t[out[-1][1]] <= merge_gap_s):
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def saturation_pct(run: Run) -> tuple[float, float]:
    """% of driving time with the wheel pinned left / right."""
    weight = run.dt * run.driving
    total = max(float(weight.sum()), 1e-9)
    left = float(weight[run.wheel <= SAT_LEFT].sum())
    right = float(weight[run.wheel >= SAT_RIGHT].sum())
    return 100.0 * left / total, 100.0 * right / total


def reversals(wheel: np.ndarray) -> int:
    """Large left/right alternations around 50 (limit-cycle zigzag)."""
    side = np.where(wheel - 50.0 >= REVERSAL_MIN, 1, np.where(wheel - 50.0 <= -REVERSAL_MIN, -1, 0))
    side = side[side != 0]
    return int(np.count_nonzero(np.diff(side)))


def drive_intervals(run: Run) -> tuple[np.ndarray, np.ndarray]:
    """(row, seconds) of every frame interval between two driving rows."""
    rows = np.flatnonzero(run.driving[:-1] & run.driving[1:])
    return rows, run.gaps[rows]


def stalls(run: Run) -> list[tuple[float, float]]:
    """(time, seconds) of long waits for a frame while driving, including one that ended the drive."""
    gaps = run.gaps
    return [(float(run.time[r]), float(gaps[r])) for r in np.flatnonzero(run.driving[:-1] & (gaps > STALL_S))]


def send_failures(total: np.ndarray) -> tuple[int, np.ndarray]:
    """Failures during the recording and the rows where they showed up.

    The counter runs since the connection was made, so it may start above 0 or restart from 0.
    """
    known = np.flatnonzero(np.isfinite(total))
    values = total[known]
    steps = np.where(np.diff(values) >= 0.0, np.diff(values), values[1:])
    return int(steps.sum()), known[1:][steps > 0]


def fps_sag(run: Run) -> tuple[float, float, float] | None:
    """(start, end, lowest FPS) of the longest stretch where the 1 s frame rate is under 60% of normal."""
    rows, gaps = drive_intervals(run)
    if len(rows) < 20:
        return None
    t = run.time[rows]
    normal = 1.0 / max(float(np.median(gaps)), 1e-3)
    lo, hi = np.searchsorted(t, t - 0.5), np.searchsorted(t, t + 0.5)
    total = np.concatenate([[0.0], np.cumsum(gaps)])
    fps = (hi - lo) / np.maximum(total[hi] - total[lo], 1e-3)
    spans = segments(fps < 0.6 * normal, t, 0.5)
    if not spans:
        return None
    a, b = max(spans, key=lambda s: t[s[1]] - t[s[0]])
    return float(t[a]), float(t[b]), float(fps[a : b + 1].min())


def steering_delay(run: Run) -> SteeringDelay | None:
    """Fit yaw rate = commanded wheel * commanded speed, after a pure delay and a first-order lag.

    Left and right get their own gain because the car turns differently to each side. None: not enough
    steering, or the picture does not follow the commands well enough.
    """
    t = run.time
    if run.yaw_rate is None or float(run.dt[run.driving].sum()) < MIN_FIT_S:
        return None
    grid = np.arange(t[0], t[-1], FIT_DT)
    held = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
    speed = run.speed[held] / 100.0
    wheel = (run.wheel[held] - 50.0) / 50.0
    inputs = np.stack([np.minimum(wheel, 0.0) * speed, np.maximum(wheel, 0.0) * speed, speed], axis=1)
    if np.any(np.abs(inputs[:, :2]).sum(axis=0) * FIT_DT < 0.1):
        return None  # one side was hardly used

    rate = np.pad(run.yaw_rate[1:], 1, mode="edge")
    rate = np.median(np.stack([rate[:-2], rate[1:-1], rate[2:]]), axis=0)  # drops single wrong matches
    yaw = np.interp(grid, (t[1:] + t[:-1]) / 2.0, rate)  # NaN next to a missing value
    rows = np.flatnonzero(np.isfinite(yaw) & (speed > 0.0))
    if len(rows) * FIT_DT < MIN_FIT_S:
        return None
    alpha = (FIT_DT / (FIT_LAGS_S + FIT_DT))[:, None]
    lagged = np.zeros((len(grid), len(FIT_LAGS_S), inputs.shape[1]))
    state = lagged[0]
    for i, now in enumerate(inputs):
        state = lagged[i] = state + alpha * (now - state)

    target = yaw[rows]
    power = max(float(np.sum((target - target.mean()) ** 2)), 1e-9)
    fits = []
    for k in range(FIT_DELAYS):
        padded = np.concatenate([np.zeros((k, *lagged.shape[1:])), lagged])[rows]
        for j, lag in enumerate(FIT_LAGS_S):
            gains = np.linalg.lstsq(padded[:, j], target, rcond=None)[0]
            r2 = 1.0 - float(np.sum((target - padded[:, j] @ gains) ** 2)) / power
            fits.append((r2, k * FIT_DT, float(lag), gains))
    r2, delay, lag, gains = max(fits, key=lambda f: f[0])
    if r2 < MIN_FIT_R2 or min(gains[:2]) <= 0.0 or delay >= (FIT_DELAYS - 1) * FIT_DT:
        return None
    close = [f[1] + f[2] for f in fits if f[0] >= r2 - 0.01]
    return SteeringDelay(delay, lag, r2, min(close), max(close))


# --- re-detection


def _read_small(path: Path, wanted: np.ndarray, size_cfg: Any) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (row, working-size frame) of the wanted rows, decoding and resizing on helper threads."""
    out: queue.Queue[tuple[int, Future[np.ndarray]] | None] = queue.Queue(maxsize=32)
    interp = cv2.INTER_AREA if size_cfg.resize_interpolation == "area" else cv2.INTER_LINEAR
    last = int(np.flatnonzero(wanted)[-1]) if wanted.any() else -1

    def work() -> None:
        cap = cv2.VideoCapture(str(path))
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            for i in range(last + 1):
                if not cap.grab():
                    break
                if wanted[i]:
                    ok, image = cap.retrieve()
                    if ok:
                        h, w = image.shape[:2]
                        work_w = min(size_cfg.working_width, w)
                        size = (work_w, max(2, round(h * work_w / w)))
                        out.put((i, pool.submit(cv2.resize, image, size, interpolation=interp)))
        finally:
            pool.shutdown()
            cap.release()
            out.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (item := out.get()) is not None:
        yield item[0], item[1].result()


def bottom_border_offset(estimate: Any, width: int, height: int) -> float:
    """Signed offset (share of width) of the solid border nearest to the bottom centre, else NaN."""
    offsets = [
        x / width - 0.5
        for border in (estimate.left_border_points, estimate.right_border_points)
        if border
        for x, y in [max(border, key=lambda p: p[1])]
        if y >= 0.93 * height
    ]
    return min(offsets, key=abs) if offsets else float("nan")


def _yaw_strip(small: np.ndarray) -> np.ndarray:
    top, bottom = (int(share * small.shape[0]) for share in YAW_STRIP)
    return np.float32(cv2.cvtColor(small[top:bottom], cv2.COLOR_BGR2GRAY))


def redetect(run: Run, cfg: AppConfig) -> str | None:
    """Fill lane, error (unless diagnostics gave them), borders, first motion and yaw rate. Returns the profile."""
    video = run.path / "original.mp4"
    if not video.is_file():
        return None
    wanted = run.driving.copy()
    resets = []  # each drive starts with a fresh detector, like a new session
    free = 0  # first row after the previous drive: the warm-up must not cut into it
    for a, b in segments(run.driving, run.time):
        first = max(free, a - WARMUP_ROWS)
        wanted[first:a] = True
        resets.append(first)
        free = b + 1
    scored = wanted.copy()
    if run.lane is not None:
        scored[1::2] = False  # only the line crossings are needed: half the frames show them
    profile = getattr(lane_detector, "AUTO_PROFILE", None)
    if profile is None:
        recorded = run.meta.get("profile")
        profile = recorded if recorded in cfg.perception.profiles else cfg.perception.default_profile
    detector = lane_detector.LaneDetector(cfg.perception, profile_name=profile)

    n = len(run.time)
    lane, error, border = np.full(n, "", dtype="<U8"), np.full(n, np.nan), np.full(n, np.nan)
    past: list[tuple[float, np.ndarray]] = []  # the last MOTION_LAG_S of pictures
    since, moving = 0.0, 0
    yaw_rate = np.full(n, np.nan)
    before: tuple[int, np.ndarray] | None = None
    window: np.ndarray | None = None
    for i, small in _read_small(video, wanted, cfg.perception):
        strip = _yaw_strip(small)
        if window is None:
            window = cv2.createHanningWindow(strip.shape[::-1], cv2.CV_32F)
        gap = run.time[i] - run.time[i - 1] if i else 0.0
        if before is not None and before[0] == i - 1 and 0.005 < gap < 2.0 * STALL_S:
            (shift, _), response = cv2.phaseCorrelate(before[1], strip, window)
            if response > 0.05:
                yaw_rate[i] = -shift / small.shape[1] / gap  # the scene moves against the nose
        before = (i, strip)
        if not scored[i]:
            continue
        if resets and i >= resets[0]:
            resets.pop(0)
            detector.reset()
        estimate = detector.detect(FramePacket(float(run.time[i]), int(run.frame[i]), small))
        lane[i], error[i] = estimate.status.value, estimate.lateral_error
        border[i] = bottom_border_offset(estimate, small.shape[1], small.shape[0])
        run.profiles[estimate.profile_name] += 1
        if run.fpv_motion_s is None and run.driving[i]:
            gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            now = float(run.time[i])
            while len(past) > 1 and now - past[1][0] >= MOTION_LAG_S:
                past.pop(0)
            if past:
                changed = float(np.mean(cv2.absdiff(gray, past[0][1]) > 12))
                since = since if moving else now
                moving = moving + 1 if changed > 0.01 else 0
                if moving == 3:
                    run.fpv_motion_s = since
            past.append((now, gray))
    if not run.profiles:
        return None  # unreadable video
    if run.lane is None:
        run.lane, run.error = lane, error
    run.border = border
    run.yaw_rate = yaw_rate
    return profile


# --- critical moments


def _swings(run: Run) -> list[int]:
    """Rows where the wheel got pinned within SWING_S of being pinned on the other side."""
    out, last_side, last_t = [], 0, 0.0
    for i in np.flatnonzero(run.driving & ((run.wheel <= SAT_LEFT) | (run.wheel >= SAT_RIGHT))):
        side = 1 if run.wheel[i] >= SAT_RIGHT else -1
        if side == -last_side and run.time[i] - last_t <= SWING_S:
            out.append(int(i))
        last_side, last_t = side, run.time[i]
    return out


def _border_note(offsets: np.ndarray, t0: float, t1: float) -> str:
    # Offsets next to zero are ambiguous: jitter there must not read as crossing back and forth.
    seen = offsets[(np.abs(offsets) >= 0.3 * UNDER_CAR) & (np.abs(offsets) <= 1.5 * UNDER_CAR)]
    span = f"solid line under the nose {t0:.2f}-{t1:.2f} s"
    flips = np.flatnonzero(np.diff(np.sign(seen)))
    if not len(flips):
        return span
    # The line moving left to right in the picture means that the nose moved or turned left across it.
    way, back = ("LEFT", "RIGHT") if seen[flips[0]] < 0.0 else ("RIGHT", "LEFT")
    return f"{span}: nose went {way} across it" + (f", then back {back}" if len(flips) > 1 else "")


def critical_moments(run: Run, count: int = 3) -> list[Moment]:
    """Worst moments first. Trouble less than MERGE_GAP_S apart is reported as one moment."""
    t, n = run.time, len(run.time)
    active = np.zeros(n, dtype=bool)
    drives = [(a, b) for a, b in segments(run.driving, t) if b > a]
    long = [(a, b) for a, b in drives if t[b] - t[a] >= MIN_STRETCH_S]
    for a, b in long or drives:  # nothing but short attempts: then they are the story of this run
        active[a : b + 1] = True

    lane = run.lane if run.lane is not None else np.full(n, "")
    error = np.nan_to_num(np.abs(run.error)) if run.error is not None else np.zeros(n)
    border = run.border if run.border is not None else np.full(n, np.nan)
    under = np.zeros(n, dtype=bool)
    for a, b in segments(np.nan_to_num(np.abs(border), nan=1.0) < UNDER_CAR, t, 0.3):
        if t[b] - t[a] >= 0.1:
            under[a : b + 1] = True
    coast = np.zeros(n, dtype=bool)
    for a, b in segments(lane == "COASTING", t):
        coast[a : b + 1] = b - a >= 2  # single coasted frames are normal between dashes
    swing = np.zeros(n, dtype=bool)
    swing[_swings(run)] = True
    parts = {
        "lost": 3.0 * (lane == "LOST"),
        "border": 3.0 * under,
        "swing": 1.5 * swing,
        "error": 1.5 * np.clip((error - BIG_ERROR) / (1.0 - BIG_ERROR), 0.0, 1.0),
        "coast": 0.5 * coast,
    }
    severity = sum(parts.values()) * active

    episodes: list[tuple[int, int]] = []
    for a, b in segments(severity > 0.0, t, MERGE_GAP_S):
        # A run that is in trouble all the time still gets several distinct moments.
        edges = np.arange(t[a], t[b], MAX_EPISODE_S) if t[b] - t[a] > 1.5 * MAX_EPISODE_S else [t[a]]
        cuts = [int(np.searchsorted(t, e)) for e in edges] + [b + 1]
        for k in range(1, len(cuts) - 1):  # one line crossing must not become two moments
            while cuts[k] > a and under[cuts[k]] and under[cuts[k] - 1]:
                cuts[k] -= 1
        episodes += [(p, q - 1) for p, q in zip(cuts, cuts[1:]) if q > p]

    found = []
    for a, b in episodes:
        rows = slice(a, b + 1)
        peak = {k: float((v * active)[rows].max()) for k, v in parts.items()}
        if not any(peak.values()):
            continue
        main = max(("lost", "border", "swing", "error", "coast"), key=lambda k: peak[k])
        row = a + int(np.argmax((parts[main] * active)[rows]))
        notes = []
        if peak["lost"]:
            lost = np.flatnonzero((lane == "LOST") & active & (np.arange(n) >= a) & (np.arange(n) <= b))
            notes.append(f"lane LOST for {run.dt[lost].sum():.2f} s from {t[lost[0]]:.2f} s")
        for p, q in segments(under[rows], t[rows]):
            notes.append(_border_note(border[a + p : a + q + 1], t[a + p], t[a + q]))
        for i in np.flatnonzero(swing[rows]) + a:
            way = "full LEFT to full RIGHT" if run.wheel[i] >= SAT_RIGHT else "full RIGHT to full LEFT"
            notes.append(f"wheel thrown from {way} by {t[i]:.2f} s")
        if peak["error"]:
            i = a + int(np.argmax(error[rows] * active[rows]))
            notes.append(f"line far off centre: error {run.error[i]:+.2f} at {t[i]:.2f} s")
        if peak["coast"]:
            notes.append(f"coasting without a line for {(run.dt * coast)[rows].sum():.2f} s")
        found.append(Moment(float(t[a]), float(t[b]), row, sum(peak.values()), notes))

    chosen: list[Moment] = []
    for moment in sorted(found, key=lambda m: (-round(m.score, 1), m.start)):
        if all(abs(t[moment.row] - t[c.row]) >= SEPARATION_S for c in chosen):
            chosen.append(moment)
        if len(chosen) == count:
            break
    return chosen


# --- contact sheet


def overhead_first_motion(path: Path, max_s: float = 40.0) -> float | None:
    """Rough time the car starts to move in a (possibly hand-held) overhead video.

    Frames 1/3 s apart are aligned to cancel camera motion; what still differs is the car.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / 15.0))
        history: list[np.ndarray] = []
        since: float | None = None
        hits = 0
        index = 0
        while cap.grab():
            now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            index += 1
            if now > max_s:
                break
            if (index - 1) % step:
                continue
            ok, image = cap.retrieve()
            if not ok:
                break
            h, w = image.shape[:2]
            scale = 512.0 / max(h, w)
            gray = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            history.append(gray)
            if len(history) <= 5:
                continue
            if _moving_blob(history.pop(0), gray) >= 12:
                since = now if since is None else since
                hits += 1
                if hits == 4:
                    return since
            else:
                since, hits = None, 0
        return None
    finally:
        cap.release()


def _moving_blob(before: np.ndarray, after: np.ndarray) -> int:
    """Largest changed area (pixels) between two frames after cancelling the camera motion."""
    points = cv2.goodFeaturesToTrack(before, 150, 0.01, 8)
    if points is None or len(points) < 8:
        return 0
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
    good = status.ravel() == 1
    if np.count_nonzero(good) < 8:
        return 0
    matrix, _ = cv2.estimateAffinePartial2D(points[good], tracked[good], ransacReprojThreshold=1.0)
    if matrix is None:
        return 0
    size = (after.shape[1], after.shape[0])
    aligned = cv2.warpAffine(before, matrix, size, dst=after.copy(), borderMode=cv2.BORDER_TRANSPARENT)
    changed = cv2.erode((cv2.absdiff(aligned, after) > 40).astype(np.uint8), np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(changed)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def _fetch(path: Path, targets: list[float], by_time: bool) -> dict[float, np.ndarray]:
    """Frames at the given indices (or seconds) in one forward pass."""
    out: dict[float, np.ndarray] = {}
    pending = sorted(set(targets))
    cap = cv2.VideoCapture(str(path))
    index = 0
    try:
        while pending and cap.grab():
            now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if by_time else index
            index += 1
            if now < pending[0]:
                continue
            ok, image = cap.retrieve()
            while pending and now >= pending[0]:
                target = pending.pop(0)
                if ok:
                    out[target] = image
    finally:
        cap.release()
    return out


def _tile(image: np.ndarray | None, label: str, width: int = 400, height: int = 225) -> np.ndarray:
    tile = np.full((height, width, 3), 40, dtype=np.uint8)
    if image is not None:
        scale = min(width / image.shape[1], height / image.shape[0])
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[:height, :width]
        x = (width - small.shape[1]) // 2
        tile[: small.shape[0], x : x + small.shape[1]] = small
    cv2.rectangle(tile, (0, height - 22), (width, height), (0, 0, 0), -1)
    cv2.putText(tile, label, (6, height - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def build_sheet(run: Run, moments: list[Moment], overhead: Path | None, offset_s: float | None) -> np.ndarray | None:
    """One block per moment (in time order): FPV frames, and overhead frames below them."""
    video = next((p for p in (run.path / "overlay.mp4", run.path / "original.mp4") if p.is_file()), None)
    if video is None or not moments:
        return None
    ordered = sorted(moments, key=lambda m: m.row)
    last = len(run.time) - 1
    rows = [
        [min(last, int(np.searchsorted(run.time, max(0.0, run.time[m.row] + d)))) for d in SHEET_OFFSETS_S]
        for m in ordered
    ]
    fpv = _fetch(video, [i for block in rows for i in block], by_time=False)
    top: dict[float, np.ndarray] = {}
    if overhead is not None and offset_s is not None:
        top = _fetch(overhead, [run.time[i] + offset_s for block in rows for i in block], by_time=True)
    blocks = []
    for moment, block in zip(ordered, rows):
        header = np.zeros((26, 400 * len(block), 3), dtype=np.uint8)
        text = f"#{moments.index(moment) + 1}  t={run.time[moment.row]:.2f} s  " + "; ".join(moment.notes)
        cv2.putText(header, text[:190], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
        blocks.append(header)
        blocks.append(
            np.hstack(
                [_tile(fpv.get(i), f"t={run.time[i]:.2f}s wheel={run.wheel[i]:.0f} speed={run.speed[i]:.0f}") for i in block]
            )
        )
        if top:
            stamps = [run.time[i] + offset_s for i in block]
            blocks.append(np.hstack([_tile(top.get(s), f"overhead {s:.2f}s (approx. sync)") for s in stamps]))
    return np.vstack(blocks)


def save_new(image: np.ndarray, path: Path) -> Path:
    """Write a PNG under the first free name; an existing file is never overwritten."""
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    number = 1
    while True:
        target = path if number == 1 else path.with_name(f"{path.stem}_{number}{path.suffix}")
        try:
            with target.open("xb") as handle:
                handle.write(data.tobytes())
            return target
        except FileExistsError:
            number += 1


# --- report


def _percentiles(values: np.ndarray, unit: str = "ms") -> str:
    values = values[np.isfinite(values)]
    if not len(values):
        return "not recorded in this run"
    p50, p95 = np.percentile(values, [50, 95])
    return f"p50 {p50:.0f} / p95 {p95:.0f} / max {values.max():.0f} {unit}"


def _pinned_text(run: Run) -> str:
    spans = []
    for name, mask in (("L", run.wheel <= SAT_LEFT), ("R", run.wheel >= SAT_RIGHT)):
        for a, b in segments(mask & run.driving, run.time, 0.1):
            if run.time[b] - run.time[a] >= 0.1:
                spans.append((run.time[a], f"{name} {run.time[a]:.1f}-{run.time[b]:.1f}"))
    spans.sort()
    text = ", ".join(s for _, s in spans[:12])
    return (text or "none") + (f" (+{len(spans) - 12} more)" if len(spans) > 12 else "")


def _stage_lines(diag: dict[str, np.ndarray], driving: np.ndarray) -> list[str]:
    """Where the time of a frame goes; nothing for runs that were recorded without the stage columns."""
    stages = {key: diag[key][driving] for key in STAGES if key in diag}
    known = {key: v[np.isfinite(v)] for key, v in stages.items() if np.any(np.isfinite(v))}
    if not known:
        return []
    parts = [f"{k.removesuffix('_ms')} {np.percentile(v, 50):.1f}/{np.percentile(v, 95):.1f}" for k, v in known.items()]
    total = np.sum([v for k, v in stages.items() if k != "grab_ms"], axis=0)
    return ["Stages       : " + ", ".join(parts) + " ms (p50/p95)", "  Arrival -> command: " + _percentiles(total)]


def _video_stall_text(run: Run) -> str | None:
    """Short waits that the car recovered from by itself, as logged in run_meta.json."""
    logged = run.meta.get("stalls")
    if not isinstance(logged, list):
        return None
    items = [
        f"{_float(str(s.get('t'))):.2f} s ({_float(str(s.get('duration'))):.2f} s, {s.get('cause') or 'unknown'})"
        for s in logged
        if isinstance(s, dict)
    ]
    return (", ".join(items[:8]) or "none") + (f" (+{len(items) - 8} more)" if len(items) > 8 else "")


def _stop_text(run: Run) -> list[str]:
    lines = []
    for key, value in run.meta.items():
        if "stop" in key.lower() and value:
            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, dict) and {"t", "state", "reason"} <= item.keys():
                    lines.append(f"{item['t']} s {item['state']} ({item['reason']})")
                else:
                    lines.append(f"{key}: {json.dumps(item)}")
    if not lines and run.diagnostics is not None:
        states = run.diagnostics["state"]
        for i in range(1, len(states)):
            if states[i - 1] == "RUNNING" and states[i] not in ("RUNNING", ""):
                lines.append(f"{run.time[i]:.2f} s: RUNNING -> {states[i]}")
    return lines


def report_lines(run: Run, config_text: str, lane_source: str, moments: list[Moment], overhead: Path | None) -> list[str]:
    t, driving = run.time, run.driving
    total = float(run.dt[driving].sum())
    out = [f"=== {run.path.name} ===", f"Config       : {config_text}"]
    out.append(f"Duration     : {t[-1] - t[0]:.1f} s recorded ({len(t)} frames), {total:.1f} s driving")
    stretches = segments(driving, t)
    if stretches:
        shown = []
        for a, b in stretches:
            lost = run.lane is not None and np.mean(run.lane[a : b + 1] == "LOST") > 0.5
            tags = ["short attempt"] * int(t[b] - t[a] < MIN_STRETCH_S) + ["lane LOST"] * int(lost)
            shown.append(f"{t[a]:.2f}-{t[b]:.2f}" + (f" ({', '.join(tags)})" if tags else ""))
        out.append("Drives       : " + ", ".join(shown[:8]) + (" ..." if len(shown) > 8 else "") + " s")

    if run.lane is None or not np.any(run.lane[driving] != ""):
        out.append("Lane         : unknown (no diagnostics.csv and no readable original.mp4)")
    else:
        lane = run.lane[driving]
        lane = lane[lane != ""]
        shares = " / ".join(f"{s} {100.0 * np.mean(lane == s):.1f}%" for s in ("TRACKING", "COASTING", "LOST"))
        out.append(f"Lane         : {shares}  [{lane_source}]")
    if run.profiles:
        out.append("Surface      : " + ", ".join(f"{k} ({v} frames)" for k, v in run.profiles.most_common()) + "  [re-detected]")

    rows, gaps = drive_intervals(run)
    if len(gaps):
        out.append(f"Frame rate   : {len(gaps) / max(float(gaps.sum()), 1e-9):.1f} FPS mean; interval {_percentiles(gaps * 1000.0)}")
        sag = fps_sag(run)
        if sag:
            out.append(f"  FPS sag    : {sag[0]:.1f}-{sag[1]:.1f} s, down to {sag[2]:.1f} FPS")
        pauses = stalls(run)
        text = ", ".join(f"{a:.2f} s ({g * 1000.0:.0f} ms)" for a, g in pauses[:8]) or "none"
        out.append(f"  Stalls>{STALL_S * 1000.0:.0f}ms: {text}" + (f" (+{len(pauses) - 8} more)" if len(pauses) > 8 else ""))
    dropped = int(run.meta.get("record_dropped") or run.frame[-1] - run.frame[0] + 1 - len(run.frame))
    if dropped > 0:
        out.append(f"  Recorder   : {dropped} frame(s) missing from the recording")

    diag = run.diagnostics
    missing = "not recorded in this run"
    out.append("Detect time  : " + (_percentiles(diag["detect_ms"][driving]) if diag else missing))
    out.append("Frame age    : " + (_percentiles(diag["frame_age_ms"][driving]) if diag else missing))
    out += _stage_lines(diag, driving) if diag else []
    waits = _video_stall_text(run)
    if waits is not None:
        out.append(f"Waited out   : {waits}")
    fit = steering_delay(run)
    if fit is not None:
        out.append(
            f"Steer delay  : {fit.delay_s + fit.lag_s:.2f} s from command to turning picture, ESTIMATE "
            f"({fit.delay_s:.2f} pure delay + {fit.lag_s:.2f} lag; {fit.low_s:.2f}-{fit.high_s:.2f} fit alike; R2 {fit.r2:.2f})"
        )
    else:
        out.append("Steer delay  : " + ("unknown (no video)" if run.yaw_rate is None else "not enough steering for an estimate"))
    if diag and np.any(np.isfinite(diag["send_failures_total"])):
        failed, grew = send_failures(diag["send_failures_total"])
        when = " at " + ", ".join(f"{t[i]:.2f}" for i in grew[:8]) + " s" if len(grew) else ""
        out.append(f"Wi-Fi sends  : {failed} failed{when}")
    else:
        out.append(f"Wi-Fi sends  : {missing}")

    if total > 0.0:
        left, right = saturation_pct(run)
        turns = sum(reversals(run.wheel[a : b + 1]) for a, b in stretches)
        out.append(f"Wheel pinned : left {left:.1f}% / right {right:.1f}% of driving time")
        out.append(f"  When (s)   : {_pinned_text(run)}")
        out.append(f"Zigzag       : {turns} large reversals, {turns / total:.2f} per second")
        out.append(f"Mean speed   : {float((run.speed * run.dt)[driving].sum()) / total:.1f}% (commanded, not measured)")
    stops = _stop_text(run)
    out.append("Stop events  : " + ("; ".join(stops[:8]) if stops else "none" if diag or "stop_events" in run.meta else missing))

    out.append("Critical moments, worst first:" if moments else "Critical moments: none found")
    for rank, moment in enumerate(moments, 1):
        i = moment.row
        error = "" if run.error is None or not np.isfinite(run.error[i]) else f", error {run.error[i]:+.2f}"
        out.append(
            f"  {rank}. t={t[i]:.2f} s, video frame {i} ({moment.start:.1f}-{moment.end:.1f}): "
            f"wheel {run.wheel[i]:.0f}, speed {run.speed[i]:.0f}{error}"
        )
        out += [f"     - {note}" for note in moment.notes[:5]]
    if moments and run.border is None:
        out.append("  (line crossings unknown: original.mp4 was not readable)")
    out.append(f"Overhead     : {overhead.name if overhead else 'no overhead video in this run'}")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fast report of one recorded run.")
    parser.add_argument("run_dir", nargs="?", type=Path, help="Run folder (default: newest runs/live_*).")
    parser.add_argument("--config", type=Path, default=None, help="Config for re-detection (default: the run's own).")
    parser.add_argument("--no-sheet", action="store_true", help="Do not write the contact sheet.")
    parser.add_argument("--sheet", type=Path, default=None, help="Contact sheet path (default: <run>/debug_sheet.png).")
    parser.add_argument(
        "--overhead-offset",
        type=float,
        default=None,
        help="Overhead time minus telemetry time in seconds, when the automatic estimate is wrong.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    started = time.perf_counter()
    cv2.setNumThreads(1)  # tiny working frames: decode, resize and detect already run in parallel
    run_dir = args.run_dir or newest_live_run(_REPO_ROOT / "runs")
    if run_dir is None:
        print("ERROR: no runs/live_* folder found", file=sys.stderr)
        return 1
    try:
        run = load_run(run_dir)
        config_path, origin = pick_config(run, args.config)
        cfg = load_config(config_path)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    profile = redetect(run, cfg) if run.driving.any() else None
    lane_source = "diagnostics.csv" if run.diagnostics is not None else f"re-detected, profile {profile}"
    moments = critical_moments(run)
    overhead = find_overhead(run.path)
    print("\n".join(report_lines(run, f"{config_path.name} ({origin})", lane_source, moments, overhead)))

    if not args.no_sheet:
        offset = args.overhead_offset
        if overhead is not None and moments and offset is None:
            seen = overhead_first_motion(overhead)
            if seen is None or run.fpv_motion_s is None:
                print("  Sync       : first motion not found, pass --overhead-offset to add overhead frames")
            else:
                offset = seen - run.fpv_motion_s
                print(
                    f"  Sync       : overhead = telemetry {offset:+.2f} s, ESTIMATE from first motion "
                    f"(overhead {seen:.2f} s, FPV {run.fpv_motion_s:.2f} s)"
                )
        sheet = build_sheet(run, moments, overhead, offset)
        if sheet is None:
            print("Sheet        : not written (no critical moments or no video)")
        else:
            try:
                print(f"Sheet        : {save_new(sheet, args.sheet or run.path / 'debug_sheet.png')}")
            except OSError as exc:
                print(f"Sheet        : not written ({exc})")
    print(f"Analyzed in {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
