"""Domain types for lane perception and color calibration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TrackingStatus(str, Enum):
    """Discrete lane tracking state."""

    TRACKING = "TRACKING"
    COASTING = "COASTING"
    LOST = "LOST"


@dataclass(frozen=True)
class LaneEstimate:
    """Structured perception output for a single frame (full-frame coordinates)."""

    status: TrackingStatus
    valid: bool
    lateral_error: float
    curvature: float
    confidence: float
    lookahead_point: tuple[int, int] | None
    centerline_points: tuple[tuple[int, int], ...]
    roi_box: tuple[int, int, int, int]
    matched_scanlines: int
    total_scanlines: int
    profile_name: str
    used_border_fallback: bool = False
    left_border_points: tuple[tuple[int, int], ...] = ()
    right_border_points: tuple[tuple[int, int], ...] = ()
    edge_bias: float = 0.0  # > 0 pushes right (left border too close), < 0 pushes left
    preview_turn: float = 0.0  # [0, 1] sharpness/proximity of the upcoming turn (speed only)
    preview_point: tuple[int, int] | None = None
    preview_heading: float = 0.0  # [-1, 1] signed heading of the lane ahead (+/-1 = 45 deg, > 0 right)
    clear_ahead: float = 0.0  # free road seen straight ahead, in camera heights; 0 = unknown


@dataclass(frozen=True)
class SurfaceInfo:
    """Which kind of road the detector is following (read-only status for UIs and logs)."""

    auto: bool
    road_is_dark: bool | None  # None: not decided yet
    road_bgr: tuple[int, int, int] | None  # median road color currently used as the reference
    confidence: float  # [0, 1]


@dataclass(frozen=True)
class ColorSample:
    """Sampled road/marking median colors for track-color-agnostic calibration."""

    road_color_bgr: tuple[int, int, int]
    marking_color_bgr: tuple[int, int, int]
    suggested_polarity: str
