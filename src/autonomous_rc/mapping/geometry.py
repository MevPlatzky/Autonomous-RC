"""Small geometry helpers for the track map: poses, polylines, and matching a view to a map.

World frame: metres, x forward and y left of the start pose, yaw counter-clockwise.
Car frame: x forward, y left, origin under the camera.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

_SMOOTH_POINTS = 5  # border pixels averaged to hide the one-pixel rows of the picture


@dataclass(frozen=True)
class LineSet:
    """Oriented points of border lines: position (n, 2) and unit normal (n, 2)."""

    xy: np.ndarray
    normal: np.ndarray

    def __len__(self) -> int:
        return len(self.xy)

    @classmethod
    def empty(cls) -> LineSet:
        return cls(np.empty((0, 2)), np.empty((0, 2)))

    @classmethod
    def join(cls, parts: Sequence[LineSet]) -> LineSet:
        if not parts:
            return cls.empty()
        return cls(np.concatenate([p.xy for p in parts]), np.concatenate([p.normal for p in parts]))

    @classmethod
    def from_polyline(cls, xy: np.ndarray) -> LineSet:
        step = np.empty_like(xy)
        step[1:-1] = xy[2:] - xy[:-2]
        step[0], step[-1] = xy[1] - xy[0], xy[-1] - xy[-2]
        length = np.maximum(np.hypot(step[:, 0], step[:, 1]), 1e-9)
        return cls(xy, np.column_stack([-step[:, 1], step[:, 0]]) / length[:, None])

    def moved(self, pose: np.ndarray) -> LineSet:
        rot = rotation(pose[2])
        return LineSet(self.xy @ rot.T + pose[:2], self.normal @ rot.T)

    def take(self, index: np.ndarray) -> LineSet:
        return LineSet(self.xy[index], self.normal[index])


@dataclass(frozen=True)
class Match:
    """Result of aligning one camera view with map borders."""

    pose: np.ndarray
    covariance: np.ndarray
    points: int
    inlier_ratio: float
    rms_m: float


def rotation(yaw: float) -> np.ndarray:
    """2 x 2 matrix that turns points left by yaw (radians)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def wrap_angle(angle: float) -> float:
    """The same angle between -pi and pi."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def compose(pose: np.ndarray, forward: float, left: float, yaw: float) -> np.ndarray:
    """Pose after moving forward and left, seen from the car, and turning by yaw."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * forward - s * left, pose[1] + s * forward + c * left, pose[2] + yaw])


def transform_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rigid transform (x, y, yaw) that moves the pose `source` onto the pose `target`."""
    yaw = target[2] - source[2]
    shift = target[:2] - rotation(yaw) @ source[:2]
    return np.array([shift[0], shift[1], yaw])


def apply_transform(transform: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """Move poses (x, y, yaw) by a rigid transform."""
    out = np.array(poses, dtype=float)
    out[..., :2] = out[..., :2] @ rotation(transform[2]).T + transform[:2]
    out[..., 2] += transform[2]
    return out


def project_border(
    pixels: Sequence[tuple[int, int]],
    frame_size: tuple[int, int],
    horizon_ratio: float,
    focal_ratio: float,
    camera_height_m: float,
    max_range_m: float,
    barrel_k1: float = 0.0,
) -> LineSet:
    """Ground-project one detected border (full-frame pixels) into the car frame."""
    if len(pixels) < _SMOOTH_POINTS + 3:
        return LineSet.empty()
    width, height = frame_size
    px = np.asarray(pixels, dtype=float)
    kernel = np.ones(_SMOOTH_POINTS) / _SMOOTH_POINTS
    u = np.convolve(px[:, 0], kernel, mode="valid")
    v = np.convolve(px[:, 1], kernel, mode="valid")
    side, down = 0.5 * width - u, v - 0.5 * height
    if barrel_k1 != 0.0:  # undo the squeezed edges (same formula as visual_odometry.Lens)
        stretch = 1.0 + 4.0 * barrel_k1 * (side * side + down * down) / width**2
        side, down = side * stretch, down * stretch
    depth = np.maximum(down - (horizon_ratio - 0.5) * height, 1.0)
    xy = camera_height_m * np.column_stack([focal_ratio * width / depth, side / depth])
    lines = LineSet.from_polyline(xy)
    return lines.take(np.hypot(xy[:, 0], xy[:, 1]) <= max_range_m)


def match_view(
    view: LineSet,
    target: LineSet,
    guess: np.ndarray,
    prior: np.ndarray,
    *,
    gate_m: float,
    sigma_m: float,
    iterations: int = 3,
) -> Match:
    """Move the car pose so the seen borders fall on the target borders (point to line).

    `prior` is the covariance of `guess`: directions the borders do not show (along a straight)
    keep the odometry value. Points outside the gate or with another direction are ignored.
    """
    pose = guess.copy()
    if len(view) < 4 or len(target) < 4:
        return Match(pose, prior, 0, 0.0, 0.0)
    info_prior = np.linalg.inv(prior)
    info = info_prior
    good = np.zeros(len(view), dtype=bool)
    residual = np.zeros(len(view))
    # Neighbouring pixels share their error, so many points count like a handful.
    point_info = 1.0 / sigma_m**2 * min(1.0, 8.0 / len(view))
    for _ in range(iterations):
        seen = view.moved(pose)
        dx = seen.xy[:, None, 0] - target.xy[None, :, 0]
        dy = seen.xy[:, None, 1] - target.xy[None, :, 1]
        dist2 = dx * dx + dy * dy
        nearest = np.argmin(dist2, axis=1)
        row = np.arange(len(view))
        normal = target.normal[nearest]
        residual = dx[row, nearest] * normal[:, 0] + dy[row, nearest] * normal[:, 1]
        aligned = np.abs(np.einsum("ij,ij->i", seen.normal, normal)) > 0.8
        good = aligned & (dist2[row, nearest] < gate_m**2)
        if np.count_nonzero(good) < 4:
            break
        n, r = normal[good], residual[good]
        arm = seen.xy[good] - pose[:2]
        jac = np.column_stack([n, n[:, 1] * arm[:, 0] - n[:, 0] * arm[:, 1]])
        weight = point_info / (1.0 + (r / (2.0 * sigma_m)) ** 2)
        info = info_prior + (jac * weight[:, None]).T @ jac
        step = np.linalg.solve(info, info_prior @ (guess - pose) - jac.T @ (weight * r))
        pose = pose + step
        if abs(step[0]) + abs(step[1]) < 2e-4 and abs(step[2]) < 1e-3:
            break
    count = int(np.count_nonzero(good))
    rms = float(np.sqrt(np.mean(residual[good] ** 2))) if count else 0.0
    return Match(pose, np.linalg.inv(info), len(view), count / len(view), rms)


def resample(xy: np.ndarray, step_m: float, *, closed: bool) -> np.ndarray:
    """Points at equal distances along a polyline (a closed one is returned without a repeated end)."""
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    count = max(4, int(round(s[-1] / step_m)))
    at = np.arange(count) * s[-1] / count if closed else np.linspace(0.0, s[-1], count + 1)
    return np.column_stack([np.interp(at, s, pts[:, k]) for k in (0, 1)])


def smooth(values: np.ndarray, half: int, *, closed: bool) -> np.ndarray:
    """Moving average over 2 * half + 1 samples along the first axis."""
    if half <= 0 or len(values) <= 2 * half:
        return values
    pad = [(half, half)] + [(0, 0)] * (values.ndim - 1)
    padded = np.pad(values, pad, mode="wrap" if closed else "edge")
    total = np.cumsum(np.concatenate([np.zeros_like(padded[:1]), padded]), axis=0)
    return (total[2 * half + 1 :] - total[: -(2 * half + 1)]) / (2 * half + 1)


def tangents(xy: np.ndarray, *, closed: bool) -> np.ndarray:
    """Direction (unit vectors) of a polyline at each point."""
    if closed:
        step = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    else:
        step = np.gradient(xy, axis=0)
    return step / np.maximum(np.hypot(step[:, 0], step[:, 1]), 1e-9)[:, None]


def curvature(xy: np.ndarray) -> np.ndarray:
    """Signed curvature (1/m, > 0 left) of a closed polyline."""
    a, b, c = np.roll(xy, 1, axis=0), xy, np.roll(xy, -1, axis=0)
    ab, bc, ac = b - a, c - b, c - a
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    norm = np.hypot(*ab.T) * np.hypot(*bc.T) * np.hypot(*ac.T)
    return 2.0 * cross / np.maximum(norm, 1e-12)
