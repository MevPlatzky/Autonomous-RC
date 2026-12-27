"""Counts laps of the real car: one more full turn, and the view of the starting place is back.

Either sign alone is weak. The measured turn drifts by up to 30 degrees per lap, so it cannot tell where a lap
ends, and similar corners look alike. Together they found every lap of the two
drives checked against a film from above (27 December 2026), each lap time within 0.2 s. The track map only
lends the measured turn; it need not be closed or locked.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

_SIZE = (64, 36)  # tiny picture: the scene and its light, no details
_MAX_SHIFT = 5  # columns: the car comes back at a slightly different angle
_FROM_RAD, _TO_RAD = math.radians(285.0), math.radians(430.0)  # turn since the last pass
_SURE = 0.8  # correlation with the starting view; other places reach about 0.6
_DROP = 0.12  # the best view is behind us once the correlation fell by this much
_WEAK = 0.55  # enough when the turn alone already proves the lap


class LapCounter:
    """Call update() for every picture of a drive; `passes` holds when the starting place was passed again."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.passes: list[float] = []  # on the clock of the pictures
        self._start: np.ndarray | None = None
        self._turn = 0.0
        self._best = (0.0, 0.0, 0.0)  # correlation, time, turn
        self._full_turn = (math.inf, 0.0, 0.0)  # distance from 360 degrees, time, turn

    def update(self, gray: np.ndarray, turn: float, timestamp: float) -> bool:
        """`turn` in radians since the last picture. True when a lap was completed a moment ago."""
        view = cv2.resize(gray, _SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._start is None:
            self._start = view
            return False
        self._turn += turn
        turned = abs(self._turn)
        if turned < _FROM_RAD:
            return False
        off = abs(turned - 2.0 * math.pi)
        if off < self._full_turn[0]:
            self._full_turn = off, timestamp, self._turn
        match = _similarity(self._start, view)
        if match > self._best[0]:
            self._best = match, timestamp, self._turn
        best, when, at = self._best
        if turned > _TO_RAD:
            if best < _WEAK:
                _, when, at = self._full_turn
        elif best < _SURE or match > best - _DROP:
            return False
        self.passes.append(when)
        self._turn -= at
        self._best, self._full_turn = (0.0, 0.0, 0.0), (math.inf, 0.0, 0.0)
        return True


def _similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Best correlation (-1..1) over small sideways shifts; brightness and contrast do not matter."""
    width = a.shape[1]
    best = -1.0
    for shift in range(-_MAX_SHIFT, _MAX_SHIFT + 1):
        left = a[:, max(0, shift) : width + min(0, shift)]
        right = b[:, max(0, -shift) : width - max(0, shift)]
        left, right = left - left.mean(), right - right.mean()
        norm = math.sqrt(float((left * left).sum()) * float((right * right).sum()))
        if norm > 0.0:
            best = max(best, float((left * right).sum()) / norm)
    return best
