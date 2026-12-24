"""Track-color-agnostic lane perception and overlay rendering."""

from autonomous_rc.perception.lane_detector import (
    LaneDetector,
    profile_from_color_sample,
    sample_track_colors,
)
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.perception.types import ColorSample, LaneEstimate, TrackingStatus

__all__ = [
    "ColorSample",
    "LaneDetector",
    "LaneEstimate",
    "OverlayRenderer",
    "TrackingStatus",
    "profile_from_color_sample",
    "sample_track_colors",
]
