"""Small top view of the learned track, drawn into a corner of the overlay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import cv2
import numpy as np

_BORDER_BGR = (235, 235, 235)
_LINE_BGR = (90, 230, 90)
_CAR_BGR = (0, 165, 255)
_STATE_BGR = {"LEARNING": (0, 200, 255), "LOCKED": (60, 210, 60), "RELOCKING": (60, 60, 240)}
_BACKGROUND = 0.40  # brightness left of the picture behind the panel


class MiniMap:
    """Draws the snapshot of a TrackMapper; the lines are only redrawn when the map changed."""

    def __init__(self) -> None:
        self._key: tuple[Any, ...] | None = None
        self._lines = np.empty((0, 0, 3), dtype=np.uint8)
        self._drawn = np.empty((0, 0), dtype=bool)
        self._scale = 1.0
        self._middle = (0.0, 0.0)

    def draw(self, out: np.ndarray, track_map: Mapping[str, Any], top: int) -> None:
        """Draw in place into the right corner of a BGR frame, below the row `top`."""
        h, w = out.shape[:2]
        size = int(min(0.24 * w, 0.42 * h))
        if size < 60 or top + size + 4 > h:
            return
        x0, y0 = w - size - 6, top + 6
        panel = out[y0 : y0 + size, x0 : x0 + size]
        size_v = panel.shape[0]
        text_h = max(12, size // 8)
        self._prepare(track_map, size, size_v, text_h)
        panel[:] = cv2.convertScaleAbs(panel, alpha=_BACKGROUND)
        panel[self._drawn] = self._lines[self._drawn]

        x, y, yaw = track_map["pose"]
        # Up on the map is the direction the car had at START.
        tip = self._to_panel(x, y, size, size_v, text_h)
        if not track_map["closed"] and not (6 < tip[0] < size - 6 and text_h < tip[1] < size_v - 6):
            self._prepare(track_map, size, size_v, text_h, car=(x, y))  # ahead of the borders learned so far
            tip = self._to_panel(x, y, size, size_v, text_h)
        tip = np.clip(tip, 4.0, size - 4.0)
        heading = np.array([-math.sin(yaw), -math.cos(yaw)])
        side = np.array([-heading[1], heading[0]])
        reach = max(5.0, size * 0.055)
        arrow = np.array([tip + heading * reach, tip - heading * reach * 0.7 + side * reach * 0.6,
                          tip - heading * reach * 0.3, tip - heading * reach * 0.7 - side * reach * 0.6])
        cv2.fillPoly(panel, [np.rint(arrow).astype(np.int32)], _CAR_BGR, cv2.LINE_AA)

        state = str(track_map["state"])
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, size / 420.0
        cv2.putText(panel, state, (4, text_h - 2), font, scale, _STATE_BGR.get(state, _BORDER_BGR), 1, cv2.LINE_AA)
        lap = f"LAP {int(track_map['laps']) + 1}"
        text_w = cv2.getTextSize(lap, font, scale, 1)[0][0]
        cv2.putText(panel, lap, (size - text_w - 4, text_h - 2), font, scale, _BORDER_BGR, 1, cv2.LINE_AA)

    def _to_panel(self, x: float, y: float, width: int, height: int, text_h: int) -> np.ndarray:
        cx, cy = self._middle
        return np.array(
            [0.5 * width - self._scale * (y - cy), 0.5 * (height + text_h) - self._scale * (x - cx)]
        )

    def _prepare(
        self, track_map: Mapping[str, Any], width: int, height: int, text_h: int,
        car: tuple[float, float] | None = None,
    ) -> None:
        key = (track_map["rev"], track_map["closed"], id(track_map["left"]), width, height)
        if key == self._key and car is None:
            return
        self._key = key
        borders = [np.array(track_map[name], dtype=float).reshape(-1, 2) for name in ("left", "right")]
        line = np.array(track_map["line"], dtype=float)
        points = np.vstack([*borders, [[-0.2, -0.2], [0.2, 0.2]]]) if not len(borders[0]) else np.vstack(borders)
        if car is not None:
            points = np.vstack([points, [car]])
        low, high = points.min(axis=0), points.max(axis=0)
        self._middle = (float(0.5 * (low[0] + high[0])), float(0.5 * (low[1] + high[1])))
        room = np.array([height - text_h, width]) - 14.0
        self._scale = float(np.min(room / np.maximum(high - low, 0.25)))
        self._lines = np.zeros((height, width, 3), dtype=np.uint8)
        thick = max(1, width // 150)
        shapes: list[tuple[Sequence[Any] | np.ndarray, tuple[int, int, int]]] = [(b, _BORDER_BGR) for b in borders]
        if line.ndim == 2 and len(line):
            shapes.append((line[:, :2], _LINE_BGR))
        for shape, color in shapes:
            if len(shape) < 2:
                continue
            pts = np.array([self._to_panel(px, py, width, height, text_h) for px, py in shape])
            cv2.polylines(
                self._lines, [np.rint(pts).astype(np.int32)], bool(track_map["closed"]), color, thick, cv2.LINE_AA
            )
        self._drawn = self._lines.any(axis=2)
