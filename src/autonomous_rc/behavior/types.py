"""What the car may meet in the city, described by meaning and not by looks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception.types import LaneEstimate


class Meaning(str, Enum):
    """The rules depend only on this. Which picture stands for it is decided by the user's sign set."""

    OBSTACLE = "obstacle"
    PERSON = "person"
    CAR = "car"
    STOP = "stop"
    RED_LIGHT = "red_light"
    GREEN_LIGHT = "green_light"
    SPEED_LIMIT = "speed_limit"  # needs a value
    END_LIMIT = "end_limit"
    WARNING = "warning"  # slow down for a while
    PARKING = "parking"


@dataclass(frozen=True)
class Sighting:
    """One thing seen in one picture."""

    meaning: Meaning
    distance_m: float  # from the camera, along the road
    offset_m: float  # from the middle line of the road, > 0 right
    seen_at: float  # time of the picture, which may be older than now
    width_m: float = 0.0
    value: float | None = None  # the number on a speed sign


class ObjectSensor(Protocol):
    """Anything that reports things: the simulator, a neural network, a colour detector.

    It must return at once. A slow detector works on its own thread and returns what it has finished
    since the last call; `Sighting.seen_at` lets the driver correct for the way driven meanwhile.
    """

    def look(self, packet: FramePacket, lane: LaneEstimate) -> Sequence[Sighting]: ...


@dataclass(frozen=True)
class Decision:
    """What the rules ask of the lane keeper."""

    speed_cap_mps: float | None = None  # None: drive as usual
    offset_m: float = 0.0  # where to drive, from the middle line, > 0 right
    reason: str = "free road"
    reverse: bool = False  # back up slowly; the config must allow reverse
