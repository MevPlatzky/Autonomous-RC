"""Concrete CarBackend adapters (physical car, recorded videos, and FPV simulator)."""

from autonomous_rc.backends.physical import PhysicalCarBackend
from autonomous_rc.backends.video_file import VideoFileBackend
from autonomous_rc.simulation.backend import SimulatorBackend

__all__ = ["PhysicalCarBackend", "SimulatorBackend", "VideoFileBackend"]
