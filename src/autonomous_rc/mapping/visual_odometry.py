"""Measures how the car really moved between two pictures, from the pictures alone.

The car has no wheel sensor. Computing its motion from the commands goes wrong exactly where it matters:
when the wheels swing from lock to lock, slip, or almost stop in a hairpin. The camera sees the truth:

* The background above the horizon shifts sideways when the car turns: a first guess of the turn.
* Corners of the marks on the floor (dash ends, line bends) lie at known distances, so the way they move
  gives both the driven distance and the exact turn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

_WIDTH = 480  # working picture; the shifts are measured far below one pixel
_MIN_TURN_POINTS, _MIN_FLOOR_POINTS = 5, 3
_MAX_LK_ERROR = 25.0
_NEAR_ROW = 0.12  # tangent below the horizon: floor points farther ahead than 1 / 0.12 camera heights are ignored
_FLOOR_NOISE = 0.006  # tangent: error of a tracked floor point, about 1.5 pixels
_TURN_NOISE = 0.02  # rad: error of the turn seen in the background, where near furniture misleads
_BLIND_TURN_NOISE = 0.2  # the same when the background showed nothing
_ITERATIONS = 6
_GRIP_PX = 4
_CORNER_SHARE = 0.3  # a point with this ratio of weak to strong contrast direction counts as a full corner
_FAR_Z = 2.5  # camera heights ahead (about 10 cm)
_MAX_STEP = 0.8  # camera heights per picture


@dataclass(frozen=True)
class Lens:
    """Picture geometry as shares of the picture size, measured against a film from above."""

    horizon: float  # row of the horizon, share of the height
    focal: float  # focal length in the middle, share of the width
    k1: float = 0.0  # > 0: the edges of the picture are squeezed (wide-angle barrel distortion)

    def tangents(self, points: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """(right, down) of each viewing direction per unit straight ahead; down = 0 is the horizon."""
        u = (points[:, 0] - 0.5 * width) / width
        v = (points[:, 1] - 0.5 * height) / width
        stretch = 1.0 + 4.0 * self.k1 * (u * u + v * v)
        return u * stretch / self.focal, (v * stretch - (self.horizon - 0.5) * height / width) / self.focal

    def pixels(self, right: np.ndarray, down: np.ndarray, width: int, height: int) -> np.ndarray:
        """Inverse of tangents()."""
        x = right * self.focal
        y = down * self.focal + (self.horizon - 0.5) * height / width
        # Newton's method for the radius r in r * (1 + 4 * k1 * r^2) = wanted.
        wanted = np.hypot(x, y)
        r = np.minimum(wanted, 0.6)
        for _ in range(6):
            r = r - (r + 4.0 * self.k1 * r**3 - wanted) / np.maximum(1.0 + 12.0 * self.k1 * r**2, 0.1)
        shrink = r / np.maximum(wanted, 1e-9)
        u, v = x * shrink, y * shrink
        return np.column_stack([u * width + 0.5 * width, v * width + 0.5 * height]).astype(np.float32)


def working_picture(image: np.ndarray) -> np.ndarray:
    """The small grey picture everything is measured in. A working picture stays as it is."""
    h, w = image.shape[:2]
    while image.shape[1] >= 2.5 * _WIDTH:  # halving is fast and, unlike skipping pixels, keeps edges smooth
        image = cv2.resize(image, (image.shape[1] // 2, image.shape[0] // 2), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.shape[1] == _WIDTH:
        return gray
    return cv2.resize(gray, (_WIDTH, round(_WIDTH * h / w)), interpolation=cv2.INTER_LINEAR)


class VisualMotion(NamedTuple):
    """Movement since the previous picture; None where the picture did not show it."""

    yaw: float | None = None  # rad, > 0 right
    forward: float | None = None  # metres


class VisualOdometry:
    """Call step() once per picture, in order."""

    def __init__(
        self,
        lens: Lens,
        camera_height_m: float,
        camera_forward_m: float = 0.0,
        yaw_scale: float = 1.0,
        forward_scale: float = 1.0,
    ) -> None:
        self._lens = lens
        self._height = camera_height_m
        self._lever = camera_forward_m / camera_height_m
        self._yaw_scale = yaw_scale
        self._forward_scale = forward_scale
        self.reset()

    def reset(self) -> None:
        self._last: np.ndarray | None = None
        self._last_yaw = 0.0  # rad
        self._last_step = 0.0  # camera heights
        self._least_step = 0.0
        self._turn_noise = _TURN_NOISE

    def step(self, image: np.ndarray, *, reversing: bool = False) -> VisualMotion:
        """Movement since the last picture. Only with `reversing` may `forward` be negative: while the car
        drives forwards, a step back can only be a wrong reading."""
        self._least_step = -_MAX_STEP if reversing else 0.0
        gray = working_picture(image)
        last, self._last = self._last, gray
        if last is None or last.shape != gray.shape:
            return VisualMotion()
        yaw = self._turn(last, gray)
        # In front of a bare wall the floor has to show the turn alone, starting from the last one.
        self._turn_noise = _TURN_NOISE if yaw is not None else _BLIND_TURN_NOISE
        floor = self._drive(last, gray, self._last_yaw if yaw is None else yaw)
        if floor is None:
            self._last_yaw = yaw or 0.0
            return VisualMotion() if yaw is None else VisualMotion(yaw * self._yaw_scale)
        yaw, self._last_step = floor
        self._last_yaw = yaw
        return VisualMotion(yaw * self._yaw_scale, self._last_step * self._height * self._forward_scale)

    def _turn(self, last: np.ndarray, now: np.ndarray) -> float | None:
        """Yaw (rad, > 0 right) from the background above the horizon."""
        h, w = last.shape
        rows = int((self._lens.horizon - 0.06) * h)
        found = cv2.goodFeaturesToTrack(last[:rows], 40, 0.02, w // 45)
        if found is None or len(found) < _MIN_TURN_POINTS:
            return None
        found = found.reshape(-1, 1, 2)
        strip = rows + h // 18
        moved, ok, error = cv2.calcOpticalFlowPyrLK(last[:strip], now[:strip], found, None, winSize=(15, 15), maxLevel=3)
        good = (ok.ravel() == 1) & (error.ravel() < _MAX_LK_ERROR)
        if np.count_nonzero(good) < _MIN_TURN_POINTS:
            return None
        before, _ = self._lens.tangents(found.reshape(-1, 2)[good], w, h)
        after, _ = self._lens.tangents(moved.reshape(-1, 2)[good], w, h)
        turns = np.arctan(before) - np.arctan(after)
        middle = float(np.median(turns))
        # People walking by move differently from the room, so only the majority counts.
        away = np.abs(turns - middle)
        return float(turns[away <= max(0.003, 2.0 * float(np.median(away)))].mean())

    def _drive(self, last: np.ndarray, now: np.ndarray, yaw: float) -> tuple[float, float] | None:
        """(yaw, forward step in camera heights) from corners on the floor; `yaw` is the first guess."""
        h, w = last.shape
        top = int((self._lens.horizon + 0.07) * h)
        found = cv2.goodFeaturesToTrack(last[top:], 40, 0.05, w // 80)
        if found is None or len(found) < _MIN_FLOOR_POINTS:
            return None
        found = found.reshape(-1, 2)
        grip = self._grip(last[top:], found)
        found = found + np.float32([0, top])
        right, down = self._lens.tangents(found, w, h)
        near = down > _NEAR_ROW
        if np.count_nonzero(near) < _MIN_FLOOR_POINTS:
            return None
        found, grip, z, x = found[near], grip[near], 1.0 / down[near], right[near] / down[near]
        # Near the car the marks jump by many pixels per picture. The far ones move little and tell
        # roughly how far the car drove, so that the near ones, which are more exact, can be found.
        far = z > _FAR_Z
        first = None
        if np.count_nonzero(far) >= _MIN_FLOOR_POINTS:
            first = self._follow(last, now, found[far], grip[far], z[far], x[far], yaw, self._last_step)
        guess = (yaw, self._last_step) if first is None else first
        return self._follow(last, now, found, grip, z, x, *guess) or first

    def _follow(
        self,
        last: np.ndarray,
        now: np.ndarray,
        found: np.ndarray,
        grip: np.ndarray,
        z: np.ndarray,
        x: np.ndarray,
        yaw: float,
        step: float,
    ) -> tuple[float, float] | None:
        """(yaw, step) from floor points at (x right, z ahead), searched where the given motion puts them."""
        h, w = last.shape
        start = self._lens.pixels(*self._expected(z, x, yaw, step), w, h)
        moved, ok, error = cv2.calcOpticalFlowPyrLK(
            last,
            now,
            found.reshape(-1, 1, 2),
            start.reshape(-1, 1, 2),
            winSize=(13, 13),
            maxLevel=2,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        right, down = self._lens.tangents(moved.reshape(-1, 2), w, h)
        good = (ok.ravel() == 1) & (error.ravel() < _MAX_LK_ERROR) & (down > _NEAR_ROW)
        if np.count_nonzero(good) < _MIN_FLOOR_POINTS:
            return None
        grip, z, x, right, down = grip[good], z[good], x[good], right[good], down[good]
        # The distance of floor points is known, so unlike the background they show the turn exactly.
        guess = yaw
        for _ in range(_ITERATIONS):
            r0, d0 = self._expected(z, x, yaw, step)
            r1, d1 = self._expected(z, x, yaw + 1e-3, step)
            r2, d2 = self._expected(z, x, yaw, step + 1e-3)
            miss = np.stack([right - r0, down - d0], axis=1)
            slope = 1e3 * np.stack([np.stack([r1 - r0, r2 - r0], axis=1), np.stack([d1 - d0, d2 - d0], axis=1)], axis=1)
            miss, slope = np.einsum("nij,nj->ni", grip, miss), np.einsum("nij,njk->nik", grip, slope)
            off = np.hypot(miss[:, 0], miss[:, 1])
            weight = np.repeat(1.0 / (1.0 + (off / _FLOOR_NOISE) ** 2) ** 2, 2)  # mismatches lose their say
            miss, slope = miss.ravel(), slope.reshape(-1, 2)
            normal = (slope * weight[:, None]).T @ slope + np.diag([(_FLOOR_NOISE / self._turn_noise) ** 2, 1e-6])
            change = np.linalg.solve(normal, slope.T @ (weight * miss) + [(_FLOOR_NOISE / self._turn_noise) ** 2 * (guess - yaw), 0.0])
            yaw, step = yaw + float(change[0]), step + float(change[1])
        miss = np.einsum("nij,nj->ni", grip, np.stack([right, down], axis=1) - np.stack(self._expected(z, x, yaw, step), axis=1))
        off = np.hypot(miss[:, 0], miss[:, 1])
        if np.count_nonzero(off < 2.0 * _FLOOR_NOISE) < _MIN_FLOOR_POINTS or not self._least_step - 0.1 < step < _MAX_STEP:
            return None
        return yaw, max(self._least_step, step)

    @staticmethod
    def _grip(picture: np.ndarray, points: np.ndarray) -> np.ndarray:
        """(n, 2, 2) matrices that keep only the part of a point's movement the picture can show.

        A point on a long line looks the same after sliding along it, so it seems to stand still in that
        direction. Counting it there would make the car look slower on straights.
        """
        half = _GRIP_PX
        col = np.clip(np.rint(points[:, 0]).astype(int), half + 1, picture.shape[1] - half - 2)
        row = np.clip(np.rint(points[:, 1]).astype(int), half + 1, picture.shape[0] - half - 2)
        near = np.arange(-half - 1, half + 2)
        patch = picture[row[:, None, None] + near[:, None], col[:, None, None] + near].astype(np.float64)
        gx = (patch[:, 1:-1, 2:] - patch[:, 1:-1, :-2]).reshape(len(points), -1)
        gy = (patch[:, 2:, 1:-1] - patch[:, :-2, 1:-1]).reshape(len(points), -1)
        xx, yy, xy = (gx * gx).sum(axis=1), (gy * gy).sum(axis=1), (gx * gy).sum(axis=1)
        mean, spread = 0.5 * (xx + yy), np.hypot(0.5 * (xx - yy), xy)
        share = np.clip((mean - spread) / np.maximum(mean + spread, 1e-9) / _CORNER_SHARE, 0.0, 1.0)
        angle = 0.5 * np.arctan2(2.0 * xy, xx - yy)  # direction of the strongest contrast
        x1, y1 = np.cos(angle), np.sin(angle)
        x2, y2 = -y1, x1
        across, along = np.stack([x1, y1], axis=1), np.stack([x2, y2], axis=1)
        return across[:, :, None] * across[:, None, :] + share[:, None, None] * along[:, :, None] * along[:, None, :]

    def _expected(self, z: np.ndarray, x: np.ndarray, yaw: float, step: float) -> tuple[np.ndarray, np.ndarray]:
        """Tangents (right, down) at which floor points of the last picture appear after this motion."""
        cos, sin = np.cos(yaw), np.sin(yaw)
        # The camera sits in front of the axle, so a turn also swings it sideways.
        dz, dx = z - step, x - self._lever * yaw
        ahead = np.maximum(cos * dz + sin * dx, 0.3)
        return (cos * dx - sin * dz) / ahead, 1.0 / ahead
