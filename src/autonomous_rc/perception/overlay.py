"""Full-resolution visual telemetry overlay renderer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from autonomous_rc.config import OverlayConfig
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.perception.hud_text import DIM, GREEN, INK, ORANGE, PANEL, RED, YELLOW, put_text, text_width
from autonomous_rc.perception.mini_map import MiniMap
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus


_STATUS_COLORS_BGR: dict[TrackingStatus, tuple[int, int, int]] = {
    TrackingStatus.TRACKING: GREEN,
    TrackingStatus.COASTING: YELLOW,
    TrackingStatus.LOST: RED,
}
_TROUGH = (60, 45, 37)
_SUBPIXEL = 3  # cv2 takes points in 1/8 pixel, which keeps slanted lines smooth


def _rounded(points: Any) -> np.ndarray:
    """Cut the corners of a polyline twice (Chaikin), so it is drawn as a curve."""
    line = np.asarray(points, dtype=float).reshape(-1, 2)
    for _ in range(2):
        if len(line) < 3:
            break
        a, b = line[:-1], line[1:]
        cut = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1).reshape(-1, 2)
        line = np.vstack([line[:1], cut[1:-1], line[-1:]])
    return line


def _stroke(out: np.ndarray, points: Any, color: tuple[int, int, int], thickness: int) -> None:
    """Line with a dark edge, visible on any board colour."""
    pts = [np.rint(_rounded(points) * (1 << _SUBPIXEL)).astype(np.int32).reshape(-1, 1, 2)]
    for tint, width in ((PANEL, thickness + 2 + thickness // 3), (color, thickness)):
        cv2.polylines(out, pts, False, tint, width, cv2.LINE_AA, _SUBPIXEL)


def _dot(out: np.ndarray, center: tuple[int, int], radius: int, color: tuple[int, int, int]) -> None:
    cv2.circle(out, center, radius + 2, PANEL, -1, cv2.LINE_AA)
    cv2.circle(out, center, radius, color, -1, cv2.LINE_AA)


class OverlayRenderer:
    """Draws the yellow centerline, the lane marks and the HUD onto a full-resolution copy of the frame."""

    def __init__(self, overlay_cfg: OverlayConfig) -> None:
        self._cfg = overlay_cfg
        self._mini_map = MiniMap()

    def render(
        self,
        image: np.ndarray,
        lane: LaneEstimate,
        command: ControlCommand,
        fps: float,
        profile_name: str,
        track_map: Mapping[str, Any] | None = None,
        note: str | None = None,
    ) -> np.ndarray:
        """Return a new annotated BGR frame without mutating the input image.

        `track_map` is TrackMapper.snapshot(); None draws no mini-map. `note` says why the car does what it does.

        Note: In live driving, call render() strictly AFTER dispatching the control
        command (or on a decoupled thread) so visualization adds zero actuation latency.
        """
        out = image.copy()
        h, w = out.shape[:2]
        if self._cfg.show_roi_guide:
            x1, y1, x2, y2 = lane.roi_box
            cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), (120, 120, 120), 1)
        self._draw_lane(out, lane)
        hud_h = max(40, round(0.1 * h))
        if w >= 200:
            self._draw_hud(out[:hud_h], lane, command.clamped(), fps, profile_name)
        if track_map is not None:
            self._mini_map.draw(out, track_map, hud_h)
        if note:
            size = 0.05 * h
            x, y = round(0.02 * w), h - round(0.04 * h)
            cv2.rectangle(out, (x // 2, round(y - 1.2 * size)), (round(x + text_width(note, size, bold=True) + x / 2), round(y + 0.4 * size)), PANEL, -1)
            put_text(out, note, (x, y), size, YELLOW, bold=True)
        return out

    def _draw_lane(self, out: np.ndarray, lane: LaneEstimate) -> None:
        h, w = out.shape[:2]
        thick = self._cfg.centerline_thickness
        # Borders first, so that the yellow centerline stays on top.
        for border in (lane.left_border_points, lane.right_border_points):
            if len(border) >= 2:
                _stroke(out, border, self._cfg.border_color_bgr, max(2, thick // 2))
        if not lane.valid:
            return
        if len(lane.centerline_points) >= 2:
            _stroke(out, lane.centerline_points, self._cfg.centerline_color_bgr, max(thick, w // 160))
        if lane.preview_point is not None:
            _dot(out, lane.preview_point, max(3, self._cfg.lookahead_radius // 2), ORANGE)
        if lane.lookahead_point is not None:
            lx, ly = lane.lookahead_point
            middle = w // 2  # the car itself
            _stroke(out, ((middle, max(0, ly - 16)), (middle, min(h - 1, ly + 16))), INK, 2)
            _stroke(out, ((middle, ly), (lx, ly)), ORANGE, 2)
            _dot(out, (lx, ly), self._cfg.lookahead_radius, self._cfg.centerline_color_bgr)

    def _draw_hud(
        self, strip: np.ndarray, lane: LaneEstimate, command: ControlCommand, fps: float, profile_name: str
    ) -> None:
        """Strip along the top: status, wheel, speed, frame rate."""
        h, w = strip.shape[:2]
        if self._cfg.hud_alpha > 0.0:
            dark = np.full_like(strip, PANEL)
            cv2.addWeighted(dark, self._cfg.hud_alpha, strip, 1.0 - self._cfg.hud_alpha, 0, dst=strip)
        big, small = min(0.36 * h, 0.022 * w), min(0.24 * h, 0.016 * w)
        top, bottom, pad = round(0.46 * h), round(0.82 * h), round(0.015 * w)
        radius = max(3, round(0.09 * h))
        cv2.circle(strip, (pad + radius, top - round(0.35 * big)), radius, _STATUS_COLORS_BGR[lane.status], -1, cv2.LINE_AA)
        put_text(strip, lane.status.value, (pad + 3 * radius, top), big, INK, bold=True)
        put_text(strip, profile_name, (pad, bottom), small, DIM)

        bar_w, y1, y2 = round(0.2 * w), round(0.62 * h), round(0.84 * h)
        for x, name, value in ((round(0.3 * w), "WHEEL", command.wheel), (round(0.56 * w), "REVERSE" if command.reverse else "SPEED", command.speed)):
            put_text(strip, name, (x, top), small, DIM)
            number = f"{value:.0f}%"
            put_text(strip, number, (x + bar_w - text_width(number, big, bold=True), top), big, INK, bold=True)
            cv2.rectangle(strip, (x, y1), (x + bar_w, y2), _TROUGH, -1)
            start = x + bar_w // 2 if name == "WHEEL" else x  # the wheel turns left or right of its middle
            end = x + round(value / 100.0 * bar_w)
            if start != end:
                cv2.rectangle(strip, (min(start, end), y1), (max(start, end), y2), YELLOW if value <= 80.0 or name == "WHEEL" else ORANGE, -1)
            if name == "WHEEL":
                cv2.line(strip, (start, y1 - 2), (start, y2 + 2), INK, 2)

        for text, y, size, color in ((f"{fps:.0f} FPS", top, big, INK), (f"{100 * lane.confidence:.0f}% sure", bottom, small, DIM)):
            put_text(strip, text, (w - pad - text_width(text, size), y), size, color)
