"""Full-resolution visual telemetry overlay renderer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from autonomous_rc.config import OverlayConfig
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.perception.mini_map import MiniMap
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus


_STATUS_COLORS_BGR: dict[TrackingStatus, tuple[int, int, int]] = {
    TrackingStatus.TRACKING: (60, 210, 60),
    TrackingStatus.COASTING: (0, 200, 255),
    TrackingStatus.LOST: (50, 50, 235),
}


class OverlayRenderer:
    """Renders prominent yellow centerline and HUD readouts onto a full-res frame copy."""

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
    ) -> np.ndarray:
        """Return a new annotated BGR frame without mutating the input image.

        `track_map` is TrackMapper.snapshot(); None draws no mini-map.

        Note: In live driving, call render() strictly AFTER dispatching the control
        command (or on a decoupled thread) so visualization adds zero actuation latency.
        """
        out = image.copy()
        h, w = out.shape[:2]
        safe_cmd = command.clamped()

        # Optional subtle ROI box guide
        if self._cfg.show_roi_guide:
            x1, y1, x2, y2 = lane.roi_box
            cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), (120, 120, 120), 1)

        # Solid lane borders (drawn first so the yellow centerline stays on top)
        for border in (lane.left_border_points, lane.right_border_points):
            if len(border) >= 2:
                cv2.polylines(
                    out,
                    [np.array(border, dtype=np.int32).reshape((-1, 1, 2))],
                    isClosed=False,
                    color=self._cfg.border_color_bgr,
                    thickness=max(1, self._cfg.centerline_thickness // 2),
                    lineType=cv2.LINE_AA,
                )

        # Draw prominent yellow centerline, lookahead point & lateral error vector
        center_x = w // 2
        if lane.valid and lane.centerline_points:
            pts = np.array(lane.centerline_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                out,
                [pts],
                isClosed=False,
                color=self._cfg.centerline_color_bgr,
                thickness=self._cfg.centerline_thickness,
                lineType=cv2.LINE_AA,
            )

        if lane.valid and lane.lookahead_point is not None:
            lx, ly = lane.lookahead_point
            # Vehicle reference vertical center line inside lookahead region
            cv2.line(
                out,
                (center_x, max(0, ly - 18)),
                (center_x, min(h - 1, ly + 18)),
                (220, 220, 220),
                2,
            )
            # Lateral error vector
            cv2.line(out, (center_x, ly), (lx, ly), (255, 160, 0), 2, cv2.LINE_AA)
            cv2.circle(
                out,
                (lx, ly),
                self._cfg.lookahead_radius,
                self._cfg.centerline_color_bgr,
                -1,
                cv2.LINE_AA,
            )
            cv2.circle(
                out,
                (lx, ly),
                self._cfg.lookahead_radius + 2,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        if lane.valid and lane.preview_point is not None:
            cv2.circle(out, lane.preview_point, max(3, self._cfg.lookahead_radius // 2), (0, 140, 255), -1, cv2.LINE_AA)

        # Blend ONLY the small top HUD strip for high CPU throughput on 1080p frames
        hud_h = max(44, min(72, int(h * 0.09)))
        if self._cfg.hud_alpha > 0.0 and w >= 200:
            strip = out[:hud_h, :]
            dark = np.zeros_like(strip)
            cv2.addWeighted(dark, self._cfg.hud_alpha, strip, 1.0 - self._cfg.hud_alpha, 0, dst=strip)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.42, min(0.70, w / 1500.0))
        thick = 1 if font_scale < 0.55 else 2
        pad_x = max(8, w // 80)

        # Status badge (left)
        badge_color = _STATUS_COLORS_BGR[lane.status]
        badge_text = lane.status.value
        cv2.putText(
            out,
            badge_text,
            (pad_x, int(hud_h * 0.42)),
            font,
            font_scale,
            badge_color,
            thick,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"PROF: {profile_name}",
            (pad_x, int(hud_h * 0.82)),
            font,
            font_scale * 0.85,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )

        # Wheel (%) centered left/right bar (center-left)
        bar_w = max(80, min(180, int(w * 0.16)))
        bar_h = max(8, int(hud_h * 0.22))
        wheel_x = int(w * 0.34)
        wheel_y = int(hud_h * 0.56)
        cv2.putText(
            out,
            f"WHEEL: {safe_cmd.wheel:5.1f}%",
            (wheel_x, int(hud_h * 0.40)),
            font,
            font_scale * 0.9,
            (255, 255, 255),
            thick,
            cv2.LINE_AA,
        )
        cv2.rectangle(out, (wheel_x, wheel_y), (wheel_x + bar_w, wheel_y + bar_h), (180, 180, 180), 1)
        mid_x = wheel_x + bar_w // 2
        cv2.line(out, (mid_x, wheel_y - 2), (mid_x, wheel_y + bar_h + 2), (255, 255, 255), 1)
        fill_x = int(round(wheel_x + (safe_cmd.wheel / 100.0) * bar_w))
        if fill_x >= mid_x:
            cv2.rectangle(out, (mid_x, wheel_y + 1), (fill_x, wheel_y + bar_h - 1), (0, 220, 255), -1)
        else:
            cv2.rectangle(out, (fill_x, wheel_y + 1), (mid_x, wheel_y + bar_h - 1), (0, 220, 255), -1)

        # Speed (%) fill bar (center-right)
        speed_x = int(w * 0.58)
        cv2.putText(
            out,
            f"SPEED: {safe_cmd.speed:5.1f}%",
            (speed_x, int(hud_h * 0.40)),
            font,
            font_scale * 0.9,
            (255, 255, 255),
            thick,
            cv2.LINE_AA,
        )
        cv2.rectangle(out, (speed_x, wheel_y), (speed_x + bar_w, wheel_y + bar_h), (180, 180, 180), 1)
        speed_fill = int(round((safe_cmd.speed / 100.0) * bar_w))
        cv2.rectangle(
            out,
            (speed_x, wheel_y + 1),
            (speed_x + speed_fill, wheel_y + bar_h - 1),
            (80, 230, 100),
            -1,
        )

        # FPS & confidence (right)
        right_x = int(w * 0.82)
        cv2.putText(
            out,
            f"FPS: {fps:5.1f}",
            (right_x, int(hud_h * 0.42)),
            font,
            font_scale,
            (255, 255, 160),
            thick,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"CONF: {lane.confidence * 100:4.0f}%",
            (right_x, int(hud_h * 0.82)),
            font,
            font_scale * 0.85,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )

        if track_map is not None:
            self._mini_map.draw(out, track_map, hud_h)
        return out
