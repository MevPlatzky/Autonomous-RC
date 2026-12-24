"""3D perspective FPV simulator package implementing CarBackend."""

from autonomous_rc.simulation.backend import (
    EpisodeReport,
    FailureLocation,
    SimulatorBackend,
    compute_episode_score,
)
from autonomous_rc.simulation.physics import BicycleCarPhysics, CarState
from autonomous_rc.simulation.renderer import LightingProfile, PerspectiveCameraRenderer
from autonomous_rc.simulation.tracks import (
    TRACK_DEFAULT_PROFILES,
    StartPoseOverride,
    TrackManifestEntry,
    TrackProjection,
    TrackWorld,
    build_track,
    detect_board_corners,
    list_available_tracks,
    load_track_manifest,
    rectify_board_image,
    resolve_track_name,
    save_track_previews,
)

__all__ = [
    "BicycleCarPhysics",
    "CarState",
    "EpisodeReport",
    "FailureLocation",
    "LightingProfile",
    "PerspectiveCameraRenderer",
    "SimulatorBackend",
    "StartPoseOverride",
    "TRACK_DEFAULT_PROFILES",
    "TrackManifestEntry",
    "TrackProjection",
    "TrackWorld",
    "build_track",
    "detect_board_corners",
    "list_available_tracks",
    "load_track_manifest",
    "rectify_board_image",
    "resolve_track_name",
    "save_track_previews",
    "compute_episode_score",
]
