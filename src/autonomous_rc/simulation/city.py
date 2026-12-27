"""Drawn city boards for the simulator: a wide road, two junctions, a crosswalk, stop lines and parking bays.

The board is as large as two 70 x 100 cm poster boards side by side, so the real one can be made at home.
Everything is drawn in code from the numbers below; `scripts/run_city.py --draw` saves it as a picture to copy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import cv2
import numpy as np

from autonomous_rc.simulation.tracks import (
    TrackWorld,
    _embed_board_on_floor,
    _ensure_ccw,
    _resample_closed_polyline,
)

BOARD_W_M, BOARD_H_M = 1.40, 1.00
HALF_ROAD_M = 0.10  # middle of the road to its solid line
_LEFT, _RIGHT, _LOW, _HIGH, _MIDDLE = 0.15, 1.25, 0.15, 0.85, 0.70  # middle lines of the streets
JUNCTIONS = ((_MIDDLE, _LOW), (_MIDDLE, _HIGH))  # where the middle street meets the ring
_CORNER_M = 0.20  # radius of the middle line in a corner
_LINE_M = 0.006
_DASH_M, _GAP_M = 0.030, 0.025
_PX = 1000.0  # pixels per metre
_FLOOR_BGR = (58, 62, 68)
_INK = (28, 26, 26)

BOARD_COLORS = {"white": (226, 230, 232), "pink": (178, 130, 226), "dark": (52, 50, 50)}


@dataclass(frozen=True)
class Bay:
    """A parking bay: middle of its entrance on the road's solid line, and the direction into it."""

    x_m: float
    y_m: float
    into_rad: float
    width_m: float = 0.10
    depth_m: float = 0.13

    @property
    def centre(self) -> tuple[float, float]:
        d = 0.5 * self.depth_m
        return self.x_m + d * math.cos(self.into_rad), self.y_m + d * math.sin(self.into_rad)


@dataclass(frozen=True)
class CityMarkings:
    """What is painted on the road besides its lines."""

    crosswalks: tuple[tuple[float, float, float], ...] = ()  # x, y and direction of the road there
    solid_centre: tuple[tuple[float, float, float], ...] = ()  # x, y, radius: the middle line is solid here
    bays: tuple[Bay, ...] = ()
    # Two choices that decide whether the lane detector stays calm (docs/final_project/feasibility.md):
    line_through_crosswalk: bool = True  # the dashed line goes on between the bars, which keep away from it
    ring_line_through_junctions: bool = True  # the main road keeps its dashed line where a street joins


# Bays lie inside the two blocks; the crosswalk is on the left street.
PARKING_BAY = Bay(0.88, _LOW + HALF_ROAD_M, math.pi / 2.0)
CROSSWALK = (_LEFT, 0.50, math.pi / 2.0)
CITY_MARKINGS = CityMarkings(crosswalks=(CROSSWALK,), bays=(PARKING_BAY,))


def _rounded_rectangle(x1: float, y1: float, x2: float, y2: float, radius: float) -> np.ndarray:
    corners = ((x2 - radius, y1 + radius, -90), (x2 - radius, y2 - radius, 0), (x1 + radius, y2 - radius, 90), (x1 + radius, y1 + radius, 180))
    points = []
    for cx, cy, start in corners:
        for a in np.radians(np.linspace(start, start + 90, 40)):
            points.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    return np.array(points)


# Closed ways through the streets. The simulator measures laps and exits along the chosen one.
_ROUTES = {
    "ring": _rounded_rectangle(_LEFT, _LOW, _RIGHT, _HIGH, _CORNER_M),
    "left": _rounded_rectangle(_LEFT, _LOW, _MIDDLE, _HIGH, _CORNER_M),
    "right": _rounded_rectangle(_MIDDLE, _LOW, _RIGHT, _HIGH, _CORNER_M),
}
CITY_ROUTES = tuple(_ROUTES)


def _px(xy: np.ndarray) -> np.ndarray:
    """Board metres to pixels with 4 extra bits, for smooth lines."""
    return np.round(np.column_stack([xy[:, 0], BOARD_H_M - xy[:, 1]]) * _PX * 16.0).astype(np.int32).reshape(-1, 1, 2)


def _poly(image: np.ndarray, xy: Sequence[tuple[float, float]] | np.ndarray, color: tuple[int, int, int], width_m: float = 0.0, closed: bool = False) -> None:
    points = _px(np.asarray(xy, dtype=float))
    if width_m > 0.0:
        cv2.polylines(image, [points], closed, color, max(1, round(width_m * _PX)), cv2.LINE_AA, 4)
    else:
        cv2.fillPoly(image, [points], color, cv2.LINE_AA, 4)


def _box(x: float, y: float, along: float, length: float, width: float) -> np.ndarray:
    a, b = np.array([math.cos(along), math.sin(along)]) * 0.5 * length, np.array([-math.sin(along), math.cos(along)]) * 0.5 * width
    c = np.array([x, y])
    return np.array([c - a - b, c + a - b, c + a + b, c - a + b])


def _streets(with_middle: bool) -> list[tuple[np.ndarray, bool]]:
    streets = [(_ROUTES["ring"], True)]
    if with_middle:
        streets.append((np.array([[_MIDDLE, _LOW], [_MIDDLE, _HIGH]]), False))
    return streets


def draw_city_board(color: str = "white", *, junctions: bool = True, markings: CityMarkings = CITY_MARKINGS) -> np.ndarray:
    """The board from above (BGR, 1 mm per pixel)."""
    if color not in BOARD_COLORS:
        raise ValueError(f"Unknown board color '{color}'. Available: {', '.join(BOARD_COLORS)}")
    ink = (235, 235, 235) if color == "dark" else _INK
    h, w = round(BOARD_H_M * _PX), round(BOARD_W_M * _PX)
    board = np.full((h, w, 3), BOARD_COLORS[color], dtype=np.uint8)
    streets = _streets(junctions)

    # The solid lines are the outline of all streets together, so they open by themselves at a junction.
    road = np.zeros((h, w), np.uint8)
    for line, closed in streets:
        cv2.polylines(road, [_px(line)], closed, 255, round(2.0 * HALF_ROAD_M * _PX), cv2.LINE_AA, 4)
    outline, _ = cv2.findContours((road > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.polylines(board, outline, True, ink, round(_LINE_M * _PX), cv2.LINE_AA)

    # Dashed middle line, left out where streets meet and on a crosswalk.
    solid = [np.array(c) for c in markings.solid_centre]
    joins = [((_MIDDLE, y), HALF_ROAD_M + 0.04) for y in (_LOW, _HIGH)] if junctions else []
    walks = [] if markings.line_through_crosswalk else [((x, y), 0.055) for x, y, _ in markings.crosswalks]
    for line, closed in streets:
        clear = walks + ([] if closed and markings.ring_line_through_junctions else joins)
        points = np.vstack([line, line[:1]]) if closed else line
        steps = np.hypot(*np.diff(points, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(steps)])
        grid = np.arange(0.0, s[-1], 0.002)
        xy = np.column_stack([np.interp(grid, s, points[:, k]) for k in (0, 1)])
        drawn = grid % (_DASH_M + _GAP_M) < _DASH_M
        for x, y, r in solid:
            drawn |= np.hypot(xy[:, 0] - x, xy[:, 1] - y) < r
        for (x, y), r in clear:
            drawn &= np.hypot(xy[:, 0] - x, xy[:, 1] - y) > r
        edges = np.flatnonzero(np.diff(np.concatenate([[0], drawn.astype(int), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a > 2:
                _poly(board, xy[a:b], ink, _LINE_M)

    for x, y, along in markings.crosswalks:
        side = np.array([-math.sin(along), math.cos(along)])
        for k in (-0.082, -0.054, 0.054, 0.082) if markings.line_through_crosswalk else np.arange(-0.08, 0.081, 0.032):
            _poly(board, _box(*(np.array([x, y]) + k * side), along, 0.07, 0.016), ink)
    for bay in markings.bays:
        a, b = np.array([math.cos(bay.into_rad), math.sin(bay.into_rad)]), np.array([-math.sin(bay.into_rad), math.cos(bay.into_rad)])
        mouth = np.array([bay.x_m, bay.y_m])
        left, right = mouth + 0.5 * bay.width_m * b, mouth - 0.5 * bay.width_m * b
        _poly(board, [mouth + (0.5 * bay.width_m - 0.004) * b, mouth - (0.5 * bay.width_m - 0.004) * b], BOARD_COLORS[color], 0.010)  # opens the solid line
        _poly(board, [left, left + bay.depth_m * a, right + bay.depth_m * a, right], ink, _LINE_M)
    return board


def build_city_track(route: str = "ring", *, direction: str = "ccw", color: str = "white", junctions: bool = True, markings: CityMarkings = CITY_MARKINGS) -> TrackWorld:
    """A city board as a TrackWorld; laps and exits are measured along `route`."""
    if route not in _ROUTES:
        raise ValueError(f"Unknown city route '{route}'. Available: {', '.join(CITY_ROUTES)}")
    if route != "ring" and not junctions:
        raise ValueError("Only the ring exists on a board without junctions")
    line, _, _, _ = _resample_closed_polyline(_ensure_ccw(_ROUTES[route]))
    margin = 0.60
    return TrackWorld(
        name=f"city_{route}",
        direction=direction,
        board_width_m=BOARD_W_M,
        board_height_m=BOARD_H_M,
        default_profile="dark_mat_white_dash" if color == "dark" else f"{color}_board_black_dash",
        floor_margin_m=margin,
        px_per_m=_PX,
        texture_bgr=_embed_board_on_floor(draw_city_board(color, junctions=junctions, markings=markings), floor_margin_m=margin, px_per_m=_PX, floor_bgr=_FLOOR_BGR),
        centerline_xy=line,
        local_half_width_m=np.full(len(line), HALF_ROAD_M),
        floor_bgr=_FLOOR_BGR,
    )
