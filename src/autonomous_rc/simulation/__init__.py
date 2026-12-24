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
    TrackProjection,
    TrackWorld,
    build_track,
)

__all__ = [
    "BicycleCarPhysics",
    "CarState",
    "EpisodeReport",
    "FailureLocation",
    "LightingProfile",
    "PerspectiveCameraRenderer",
    "SimulatorBackend",
    "TRACK_DEFAULT_PROFILES",
    "TrackProjection",
    "TrackWorld",
    "build_track",
    "compute_episode_score",
]
