"""Virtual road: borders and usable corridor built from views, and the detection of the closed lap."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from autonomous_rc.mapping.geometry import (
    LineSet,
    Match,
    apply_transform,
    curvature,
    match_view,
    resample,
    smooth,
    tangents,
    transform_between,
)

_MIN_OFFSET_M, _MAX_OFFSET_M = 0.015, 0.13  # plausible distance of a border from the driven path
_DEFAULT_HALF_WIDTH_M = 0.065  # used only until both borders have been seen
_MIN_POINTS_PER_BIN = 3
_CLOSE_YAW_TOL = math.radians(50.0)
_CLOSE_MIN_OVERLAP_M = 0.25
_CLOSE_MIN_BEND = math.radians(45.0)  # a straight overlap does not tell where along it the car is
_CLOSE_MAX_BEND_RMS = math.radians(11.0)
_CLOSE_MAX_WIDTH_RMS_M = 0.02
_CLOSE_MIN_INLIERS = 0.6
_MAX_LAP_WEIGHT = 3.0  # older laps together never count more than this many
_MAX_LAP_CHANGE_M = 0.01  # largest border shift one lap may claim


@dataclass(frozen=True)
class KeyFrame:
    """One camera view kept for the map."""

    time: float
    s: float  # distance driven since START
    pose: np.ndarray
    view: LineSet  # car frame


@dataclass(frozen=True)
class RoadMap:
    """Lane centre with the distance to both borders, one row per s-bin."""

    center: np.ndarray  # (n, 2)
    normal: np.ndarray  # (n, 2), pointing left
    left: np.ndarray  # distance centre -> left border
    right: np.ndarray
    left_inferred: np.ndarray  # True where the border was not seen but filled in
    right_inferred: np.ndarray
    s: np.ndarray
    length: float
    closed: bool
    laps: np.ndarray  # how many clean laps stand behind each bin

    @property
    def left_border(self) -> np.ndarray:
        return self.center + self.left[:, None] * self.normal

    @property
    def right_border(self) -> np.ndarray:
        return self.center - self.right[:, None] * self.normal

    @property
    def heading(self) -> np.ndarray:
        """Unwrapped lane direction per bin."""
        return np.unwrap(np.arctan2(-self.normal[:, 0], self.normal[:, 1]))

    def usable(self, clearance_m: float) -> tuple[np.ndarray, np.ndarray]:
        """How far the car centre may move left / right of the lane centre."""
        return np.maximum(self.left - clearance_m, 0.0), np.maximum(self.right - clearance_m, 0.0)


@dataclass(frozen=True)
class Closure:
    """The car is back: driving `length` metres leads from `start` to the same place again."""

    length: float
    transform: np.ndarray  # moves second-lap poses onto the first lap
    yaw_turns: int  # +1 counter-clockwise, -1 clockwise
    score: float


def build_road(frames: Sequence[KeyFrame], bin_m: float, *, closed: bool, max_range_m: float) -> RoadMap | None:
    """Fuse all views into one border point per bin and side."""
    if len(frames) < 5:
        return None
    path = np.array([f.pose[:2] for f in frames])
    path = smooth(resample(path, bin_m, closed=closed), 3, closed=closed)
    views = [f.view.moved(f.pose) for f in frames]
    counts = np.array([len(v) for v in views])
    if counts.sum() < 20:
        return None
    points = LineSet.join(views)
    distance = np.concatenate([np.hypot(*f.view.xy.T) for f in frames])
    owner = np.repeat(np.array([f.pose[:2] for f in frames]), counts, axis=0)
    # The first pass measures from the driven path, the second one from the lane centre.
    for last in (False, True):
        normal = _left_normals(path, closed)
        left, right = _border_offsets(path, normal, points, distance, owner, bin_m, max_range_m, closed)
        seen_left, seen_right = np.isfinite(left), np.isfinite(right)
        left, right = _fill_hidden(left, right, closed)
        if not last:
            path = path + (0.5 * (left - right))[:, None] * normal
            path = smooth(resample(path, bin_m, closed=closed), 3, closed=closed)
    step = np.hypot(*np.diff(np.vstack([path, path[:1]]) if closed else path, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(step)])
    return RoadMap(
        center=path,
        normal=normal,
        left=left,
        right=right,
        left_inferred=~seen_left,
        right_inferred=~seen_right,
        s=s[: len(path)],
        length=float(s[-1]),
        closed=closed,
        laps=np.ones(len(path)),
    )


def refine_road(road: RoadMap, frames: Sequence[KeyFrame], max_range_m: float) -> RoadMap:
    """Average the views of one more lap into the closed road, bin by bin.

    `frames` are only the clean ones (the lane tracked and the borders in agreement with the map).
    Bins they did not see keep their old value, so a bad stretch teaches nothing. The weight of the
    old value is the number of clean laps behind it, capped so that the map keeps adapting.
    """
    if len(frames) < 5:
        return road
    views = [f.view.moved(f.pose) for f in frames]
    counts = np.array([len(v) for v in views])
    if counts.sum() < 20:
        return road
    distance = np.concatenate([np.hypot(*f.view.xy.T) for f in frames])
    owner = np.repeat(np.array([f.pose[:2] for f in frames]), counts, axis=0)
    bin_m = road.length / len(road.s)
    seen = _border_offsets(
        road.center, road.normal, LineSet.join(views), distance, owner, bin_m, max_range_m, road.closed
    )
    old_weight = np.minimum(road.laps, _MAX_LAP_WEIGHT)
    fused, inferred = [], []
    for old, new, guessed in zip((road.left, road.right), seen, (road.left_inferred, road.right_inferred)):
        found = np.isfinite(new)
        change = np.where(found, np.nan_to_num(new) - old, 0.0)
        # A guessed border gives way to the first real view of it; a seen one moves in small steps.
        step = np.where(guessed, change, np.clip(change, -_MAX_LAP_CHANGE_M, _MAX_LAP_CHANGE_M) / (old_weight + 1.0))
        fused.append(smooth(_median_filter(old + step, 1, road.closed), 1, closed=road.closed))
        inferred.append(guessed & ~found)
    left, right = fused
    center = road.center + smooth(0.5 * (left - right), 1, closed=road.closed)[:, None] * road.normal
    half = 0.5 * (left + right)
    step_m = np.hypot(*np.diff(np.vstack([center, center[:1]]), axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(step_m)])
    clean = np.isfinite(seen[0]) | np.isfinite(seen[1])
    return RoadMap(
        center=center,
        normal=_left_normals(center, road.closed),
        left=half,
        right=half.copy(),
        left_inferred=inferred[0],
        right_inferred=inferred[1],
        s=s[: len(center)],
        length=float(s[-1]),
        closed=road.closed,
        laps=np.where(clean, road.laps + 1.0, road.laps),
    )


def _left_normals(path: np.ndarray, closed: bool) -> np.ndarray:
    t = tangents(path, closed=closed)
    return np.column_stack([-t[:, 1], t[:, 0]])


def _border_offsets(
    path: np.ndarray,
    normal: np.ndarray,
    points: LineSet,
    distance: np.ndarray,
    owner: np.ndarray,
    bin_m: float,
    max_range_m: float,
    closed: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Median distance of the border points left and right of each path bin (NaN: nothing seen)."""
    n = len(path)
    # Compare a point only with the road just ahead of the car that saw it, never with another
    # part of the track that happens to pass nearby.
    start = np.argmin(_dist2(owner, path), axis=1)
    reach = int(math.ceil((max_range_m + 0.05) / bin_m))
    index = start[:, None] + np.arange(-2, reach)
    index = index % n if closed else np.clip(index, 0, n - 1)
    dx = points.xy[:, None, 0] - path[index, 0]
    dy = points.xy[:, None, 1] - path[index, 1]
    lateral = dx * normal[index, 0] + dy * normal[index, 1]
    along = dx * normal[index, 1] - dy * normal[index, 0]
    parallel = np.abs(
        points.normal[:, None, 0] * normal[index, 0] + points.normal[:, None, 1] * normal[index, 1]
    )
    valid = (np.abs(along) <= 0.6 * bin_m) & (parallel > 0.6)
    valid &= (np.abs(lateral) >= _MIN_OFFSET_M) & (np.abs(lateral) <= _MAX_OFFSET_M)
    cost = np.where(valid, np.abs(lateral), np.inf)
    column = np.argmin(cost, axis=1)
    row = np.flatnonzero(np.isfinite(cost[np.arange(len(cost)), column]))
    bins, offsets = index[row, column[row]], lateral[row, column[row]]
    weights = 1.0 / np.maximum(distance[row], 0.05) ** 2
    return tuple(  # type: ignore[return-value]
        _weighted_median(bins[side], np.abs(offsets[side]), weights[side], n)
        for side in (offsets > 0.0, offsets < 0.0)
    )


def _dist2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dx, dy = a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]
    return dx * dx + dy * dy


def _weighted_median(bins: np.ndarray, values: np.ndarray, weights: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    order = np.lexsort((values, bins))
    bins, values, weights = bins[order], values[order], weights[order]
    edges = np.searchsorted(bins, np.arange(n + 1))
    for i in range(n):
        lo, hi = edges[i], edges[i + 1]
        if hi - lo >= _MIN_POINTS_PER_BIN:
            total = np.cumsum(weights[lo:hi])
            out[i] = values[lo + int(np.searchsorted(total, 0.5 * total[-1]))]
    return out


def _fill_hidden(left: np.ndarray, right: np.ndarray, closed: bool) -> tuple[np.ndarray, np.ndarray]:
    """Fill unseen borders from the opposite one and the typical width, then remove outliers."""
    width = left + right
    known = np.isfinite(width)
    typical = float(np.median(width[known])) if np.any(known) else 2.0 * _DEFAULT_HALF_WIDTH_M
    floor = 0.25 * typical
    out = []
    for own, other in ((left, right), (right, left)):
        # Conservative: a guessed border never makes the road wider than usual.
        filled = np.where(np.isfinite(own), own, np.maximum(0.95 * typical - other, floor))
        gap = ~np.isfinite(filled)
        if np.all(gap):
            filled = np.full(len(own), 0.5 * typical)
        elif np.any(gap):
            idx = np.arange(len(own))
            filled[gap] = np.interp(idx[gap], idx[~gap], filled[~gap], period=len(own) if closed else None)
        out.append(smooth(_median_filter(filled, 2, closed), 1, closed=closed))
    return out[0], out[1]


def _median_filter(values: np.ndarray, half: int, closed: bool) -> np.ndarray:
    padded = np.pad(values, half, mode="wrap" if closed else "edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=1)


def find_closure(road: RoadMap, frames: Sequence[KeyFrame], min_lap_m: float) -> Closure | None:
    """Look for a lap length after which the lane repeats itself.

    The bends and the width of the newest stretch must repeat the first stretch of the map, the
    direction must have turned by a full circle, and the place must be roughly the same. A half
    lap on a symmetric board repeats the bends but has turned by 180 degrees only.
    """
    heading, width, s = road.heading, road.left + road.right, road.s
    step = road.length / max(len(s) - 1, 1)
    first = int(math.ceil(min_lap_m / step))
    last = len(s) - int(math.ceil(_CLOSE_MIN_OVERLAP_M / step))
    best: tuple[float, int, int] | None = None
    for shift in range(first, last):
        early, late = heading[: len(s) - shift], heading[shift:]
        turned = late - early
        mean = float(np.mean(turned))
        if abs(abs(mean) - 2.0 * math.pi) > _CLOSE_YAW_TOL:
            continue
        if float(np.ptp(late)) < _CLOSE_MIN_BEND:
            continue
        gap = float(np.hypot(*(road.center[shift:] - road.center[: len(s) - shift]).mean(axis=0)))
        if gap > 0.12 + 0.10 * shift * step:  # weak evidence: only excludes impossible places
            continue
        bend = float(np.sqrt(np.mean((turned - mean) ** 2)))
        both = ~(road.left_inferred | road.right_inferred)
        both = both[shift:] & both[: len(s) - shift]
        spread = float(np.sqrt(np.mean((width[shift:] - width[: len(s) - shift])[both] ** 2))) if np.any(both) else 0.0
        if bend > _CLOSE_MAX_BEND_RMS or spread > _CLOSE_MAX_WIDTH_RMS_M:
            continue
        score = bend / _CLOSE_MAX_BEND_RMS + 0.5 * spread / _CLOSE_MAX_WIDTH_RMS_M
        if best is None or score < best[0]:
            best = score, shift, 1 if mean > 0.0 else -1
    if best is None:
        return None
    score, shift, turns = best
    return _refine_closure(road, frames, shift, turns, score)


def _refine_closure(
    road: RoadMap, frames: Sequence[KeyFrame], shift: int, turns: int, score: float
) -> Closure | None:
    """Place the newest views on the first borders; accept only a good geometric fit."""
    overlap = len(road.s) - shift
    mid = overlap // 2
    early = np.array([*road.center[mid], road.heading[mid]])
    late = np.array([*road.center[shift + mid], road.heading[shift + mid] - turns * 2.0 * math.pi])
    rough = transform_between(late, early)
    borders = border_lines(road, slice(0, overlap + 1))
    overlap_m = float(road.s[overlap - 1])
    recent = [f for f in frames if f.s > frames[-1].s - overlap_m]
    recent = recent[:: max(1, len(recent) // 12)]
    seen = LineSet.join([f.view.moved(f.pose) for f in recent])
    seen = seen.take(np.arange(0, len(seen), max(1, len(seen) // 250)))
    # Align around the middle of the overlap so that rotation and shift stay independent.
    anchor = np.array([*early[:2], 0.0])
    local = seen.moved(rough).moved(np.array([*(-anchor[:2]), 0.0]))
    fit = match_view(local, borders, anchor, np.diag([0.03**2, 0.03**2, 0.15**2]), gate_m=0.025, sigma_m=0.004, iterations=12)
    if fit.inlier_ratio < _CLOSE_MIN_INLIERS:
        return None
    transform = _chain(fit, anchor, rough)
    transform[2] -= turns * 2.0 * math.pi
    return Closure(float(road.s[shift]), transform, turns, score)


def _chain(fit: Match, anchor: np.ndarray, rough: np.ndarray) -> np.ndarray:
    return apply_transform(transform_between(anchor, fit.pose), rough)


def border_lines(road: RoadMap, part: slice = slice(None)) -> LineSet:
    """Both borders as oriented points, for matching camera views."""
    left = LineSet.from_polyline(road.left_border)
    right = LineSet.from_polyline(road.right_border)
    index = np.arange(len(road.s))[part]
    keep_left = index[~road.left_inferred[index]]
    keep_right = index[~road.right_inferred[index]]
    return LineSet.join([left.take(keep_left), right.take(keep_right)])


@dataclass(frozen=True)
class ClosedLap:
    """Drift-free views of the first lap, and how to continue from it."""

    frames: list[KeyFrame]
    end_s: float  # driven distance at which the start was passed again
    scale: float  # factor by which odometry distances have to be multiplied
    transform: np.ndarray  # moves the latest poses into the closed map
    yaw_gap: float  # rad, what the odometry was off by at the start line: it is spread over the lap
    position_gap_m: float
    raw_scale: float  # scale before it was limited


def close_loop(frames: Sequence[KeyFrame], closure: Closure) -> ClosedLap:
    """Spread the closing error over the first lap.

    A full lap must turn by exactly 360 degrees. In a bend the turn seen is the bend of the lane
    times the distance driven, so a missing part of the circle is also a missing part of the
    distance: distances are scaled by the same factor, and the rest is spread over s.
    """
    s = np.array([f.s for f in frames])
    poses = np.array([f.pose for f in frames])
    back = apply_transform(closure.transform, poses)
    start = poses[0]
    ahead = (back[:, :2] - start[:2]) @ np.array([math.cos(start[2]), math.sin(start[2])])
    near = np.hypot(*(back[:, :2] - start[:2]).T) < 0.15
    crossed = np.flatnonzero(near & (ahead >= 0.0) & (s > 0.5 * s[-1]))
    end = int(crossed[0]) if len(crossed) else len(frames) - 1

    circle = closure.yaw_turns * 2.0 * math.pi
    missing = closure.transform[2] + circle  # yaw to add over the lap
    raw_scale = circle / (circle - missing)
    scale = float(np.clip(raw_scale, 0.8, 1.25))
    share = np.clip(s / max(s[end], 1e-6), 0.0, 1.0)
    turn = 0.5 * (share[1:] + share[:-1]) * missing
    step = scale * np.diff(poses[: , :2], axis=0)
    c, sn = np.cos(turn), np.sin(turn)
    fixed = poses.copy()
    fixed[1:, 0] = start[0] + np.cumsum(c * step[:, 0] - sn * step[:, 1])
    fixed[1:, 1] = start[1] + np.cumsum(sn * step[:, 0] + c * step[:, 1])
    fixed[:, 2] += share * missing
    # Where the car really was when it passed the start: beside it by the same amount as `back`.
    miss = back[end, :2] - fixed[end, :2]
    fixed[:, :2] += share[:, None] * miss
    lap = [KeyFrame(f.time, f.s, p, f.view) for f, p in zip(frames[: end + 1], fixed[: end + 1])]
    return ClosedLap(
        frames=lap,
        end_s=float(s[end]),
        scale=scale,
        transform=transform_between(poses[-1], fixed[-1]),
        yaw_gap=float(missing),
        position_gap_m=float(np.hypot(*(back[end, :2] - poses[end, :2]))),
        raw_scale=float(raw_scale),
    )


def lane_curvature(road: RoadMap) -> np.ndarray:
    return smooth(curvature(road.center), 2, closed=road.closed)
