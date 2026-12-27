"""The detector beside the driving loop, and the way from boxes to places on the road."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from autonomous_rc.behavior import Meaning, Sighting
from autonomous_rc.behavior.async_sensor import AsyncSensor
from autonomous_rc.behavior.boxes import Box, BoxReader
from autonomous_rc.behavior.sign_set import drawn_sign_set
from autonomous_rc.core.types import FramePacket
from autonomous_rc.mapping.visual_odometry import Lens
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus

W, H, HEIGHT_M = 1280, 720, 0.039
LENS = Lens(0.51, 0.532, 0.403)


def _pixel(ahead: float, right: float, up: float) -> tuple[float, float]:
    x, y = LENS.pixels(np.array([right / ahead]), np.array([(HEIGHT_M - up) / ahead]), W, H)[0]
    return float(x), float(y)


def _packet(k: int = 0) -> FramePacket:
    return FramePacket(0.04 * k, k, np.zeros((H, W, 3), np.uint8))


def _lane(line_right_m: float) -> LaneEstimate:
    points = tuple((round(x), round(y)) for x, y in (_pixel(z, line_right_m, 0.0) for z in (0.10, 0.15, 0.20, 0.25)))
    return LaneEstimate(TrackingStatus.TRACKING, True, 0.0, 0.0, 1.0, points[1], points, (0, 0, W, H), 4, 4, "x")


def _box(name: str, ahead: float, right: float, width: float, low: float, high: float) -> Box:
    x1, _ = _pixel(ahead, right - 0.5 * width, 0.5 * (low + high))
    x2, _ = _pixel(ahead, right + 0.5 * width, 0.5 * (low + high))
    return Box(name, x1, _pixel(ahead, right, high)[1], x2, _pixel(ahead, right, low)[1])


@pytest.mark.parametrize("ahead", [0.2, 0.4, 0.7])
def test_a_sign_is_placed_by_its_known_width(ahead: float) -> None:
    reader = BoxReader(LENS, HEIGHT_M, drawn_sign_set())
    # The car drives 5 cm right of the line; the sign stands 8 cm right of the car.
    seen = reader.read([_box("limit_30", ahead, 0.08, 0.035, 0.035, 0.07)], _packet(), _lane(-0.05))[0]
    assert (seen.meaning, seen.value) == (Meaning.SPEED_LIMIT, 30.0)
    assert seen.distance_m == pytest.approx(ahead, rel=0.03)
    assert seen.offset_m == pytest.approx(0.13, abs=0.012)


def test_a_person_is_placed_by_the_feet() -> None:
    seen = BoxReader(LENS, HEIGHT_M).read([_box("person", 0.3, 0.02, 0.03, 0.0, 0.075)], _packet(), _lane(0.0))[0]
    assert seen.meaning is Meaning.PERSON
    assert seen.distance_m == pytest.approx(0.3, rel=0.03)
    assert seen.offset_m == pytest.approx(0.02, abs=0.005) and seen.width_m == pytest.approx(0.03, abs=0.003)


def test_something_above_the_horizon_is_not_on_the_road() -> None:
    assert BoxReader(LENS, HEIGHT_M).read([_box("person", 0.5, 0.0, 0.03, 0.05, 0.10)], _packet(), _lane(0.0)) == []


def test_the_loop_never_waits_and_old_pictures_are_dropped() -> None:
    seen: list[int] = []

    def slow(packet: FramePacket, _lane_: LaneEstimate) -> list[Sighting]:
        seen.append(packet.frame_idx)
        time.sleep(0.05)
        return [Sighting(Meaning.STOP, 0.5, 0.1, packet.timestamp)]

    results, longest = [], 0.0
    with AsyncSensor(slow) as sensor:
        for k in range(30):
            start = time.perf_counter()
            results += sensor.look(_packet(k), _lane(0.0))
            longest = max(longest, time.perf_counter() - start)
            time.sleep(0.01)
    assert longest < 0.04
    assert 3 <= len(seen) < 15 and seen == sorted(seen)
    assert results and all(round(s.seen_at / 0.04) in seen for s in results)


def test_a_broken_detector_does_not_stop_the_drive() -> None:
    called = threading.Event()

    def broken(*_: object) -> list[Sighting]:
        called.set()
        raise RuntimeError("no GPU")

    with AsyncSensor(broken) as sensor:
        assert sensor.look(_packet(), _lane(0.0)) == []
        assert called.wait(2.0)
        assert sensor.look(_packet(1), _lane(0.0)) == []
    assert sensor.failures >= 1
