"""Track-color-agnostic lane perception and overlay rendering."""

from autonomous_rc.perception.lane_detector import (
    AUTO_PROFILE,
    LaneDetector,
    profile_from_color_sample,
    sample_track_colors,
)
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.perception.types import ColorSample, LaneEstimate, SurfaceInfo, TrackingStatus

__all__ = [
    "AUTO_PROFILE",
    "ColorSample",
    "LaneDetector",
    "LaneEstimate",
    "OverlayRenderer",
    "SurfaceInfo",
    "TrackingStatus",
    "profile_from_color_sample",
    "sample_track_colors",
]
