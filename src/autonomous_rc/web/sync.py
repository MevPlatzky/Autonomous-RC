"""Rough time offset between the overhead film of a run and its onboard video.

Both show the car starting to move. From above that is one small spot that travels while the rest only
shakes with the hand holding the camera; from the car the whole picture changes.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
import time

import cv2
import numpy as np

SAMPLE_HZ = 10.0
WIDTH = 256  # working size of the longer picture side
LAG = 3  # compare pictures 0.3 s apart, so that a slow start is still visible
DIFF_LEVEL = 14
SPOT_AREA = (0.0005, 0.08)  # share of the picture: a moving toy car, not noise and not a person
SPOT_SAMPLES = 8  # the spot must exist this long...
SPOT_TRAVEL_PX = (4.0, 20.0)  # ...travel at least this far in total, and never jump further than this
ONBOARD_AREA = 0.01
ONBOARD_SAMPLES = 4
OVERHEAD_SEARCH_S = 45.0
ONBOARD_SEARCH_S = 6.0
TIME_BUDGET_S = 10.0


class OutOfTime(Exception):
    """The search was given up, so nothing is known about the films."""


def _samples(file: Path, end_s: float, check: Callable[[], None]) -> Iterator[tuple[int, float, np.ndarray]]:
    """(frame index, video time, small grey picture) at SAMPLE_HZ."""
    cap = cv2.VideoCapture(str(file))
    started, index, due = time.monotonic(), 0, 0.0
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t > end_s:
                return
            if time.monotonic() - started > TIME_BUDGET_S:
                raise OutOfTime
            if t >= due - 1e-3:
                check()
                due += 1.0 / SAMPLE_HZ
                ok, image = cap.retrieve()
                if ok:
                    h, w = image.shape[:2]
                    k = WIDTH / max(h, w)
                    small = cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
                    yield index, t, cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            index += 1
    finally:
        cap.release()


def _without_shake(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Move the old picture to where the camera pointed when the new one was taken."""
    points = cv2.goodFeaturesToTrack(old, 150, 0.01, 6)
    if points is None:
        return old
    moved, status, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None)
    good = status.ravel() == 1
    if good.sum() < 8:
        return old
    matrix, _ = cv2.estimateAffinePartial2D(points[good], moved[good], ransacReprojThreshold=1.0)
    if matrix is None:
        return old
    return cv2.warpAffine(old, matrix, old.shape[::-1], borderMode=cv2.BORDER_REPLICATE)


def overhead_start(file: Path, check: Callable[[], None] = lambda: None) -> float | None:
    """Video time at which a small spot begins to travel over a (shaking) background."""
    past: deque[np.ndarray] = deque(maxlen=LAG)
    spots: list[tuple[float, np.ndarray]] = []
    for _, t, image in _samples(file, OVERHEAD_SEARCH_S, check):
        if len(past) == LAG:
            diff = cv2.absdiff(_without_shake(past[0], image), image)[6:-6, 6:-6]
            mask = cv2.morphologyEx((diff > DIFF_LEVEL).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
            big = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax()) if count > 1 else 0
            is_spot = big > 0 and SPOT_AREA[0] <= stats[big, cv2.CC_STAT_AREA] / mask.size and mask.mean() <= SPOT_AREA[1]
            if not is_spot or (spots and np.linalg.norm(centres[big] - spots[-1][1]) > SPOT_TRAVEL_PX[1]):
                spots.clear()
            if is_spot:
                spots.append((t, centres[big]))
            if len(spots) >= SPOT_SAMPLES:
                if np.linalg.norm(spots[-1][1] - spots[0][1]) >= SPOT_TRAVEL_PX[0]:
                    return spots[0][0]
                spots.pop(0)  # flicker or a reflection in one place
        past.append(image)
    return None


def onboard_start(
    file: Path, times: Sequence[float], speeds: Sequence[float], check: Callable[[], None] = lambda: None
) -> float | None:
    """Run time at which the car's own picture begins to change (else: the first motion command)."""
    commanded = next((t - times[0] for t, v in zip(times, speeds) if v > 0.0), None)
    if times and commanded is None:
        return None
    past: deque[np.ndarray] = deque(maxlen=LAG)
    first, streak = 0.0, 0
    for index, t, image in _samples(file, (commanded or 0.0) + ONBOARD_SEARCH_S, check):
        if times:  # row i of telemetry.csv belongs to frame i and has the true clock
            t = times[min(index, len(times) - 1)] - times[0]
        if len(past) == LAG and t >= (commanded or 0.0):
            changed = float((cv2.absdiff(past[0], image) > DIFF_LEVEL).mean())
            streak = streak + 1 if changed >= ONBOARD_AREA else 0
            first = t if streak == 1 else first
            if streak >= ONBOARD_SAMPLES:
                return first
        past.append(image)
    return commanded
