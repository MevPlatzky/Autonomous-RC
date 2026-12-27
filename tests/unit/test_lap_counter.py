"""Laps of the real car are counted from the pictures: a full turn, and the starting view is back."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autonomous_rc.mapping.lap_counter import LapCounter

LAP_FRAMES = 280
DT = 0.04


def _panorama() -> np.ndarray:
    """Smooth random scenery all around the car, one row per direction."""
    rng = np.random.default_rng(3)
    wide = np.zeros((90, 720))
    x = np.arange(720) / 720.0 * 2.0 * math.pi
    for row in range(0, 90, 15):
        for k in range(1, 7):
            wide[row : row + 15] += rng.normal() * np.cos(k * x + rng.uniform(0.0, 6.3))
    return np.interp(wide, (wide.min(), wide.max()), (40, 220)).astype(np.uint8)


def _drive(counter: LapCounter, frames: int, *, drift: float = 1.0, sign: float = 1.0, start: int = 0) -> list[float]:
    """`drift` scales the measured turn, as the visual odometry of the real car does."""
    scenery, told = np.tile(_panorama(), 2), []
    for i in range(start, start + frames):
        column = int(sign * i / LAP_FRAMES * 720) % 720
        view = scenery[:, column : column + 160]
        if counter.update(view, sign * drift * 2.0 * math.pi / LAP_FRAMES, i * DT):
            told.append(i * DT)
    return told


@pytest.mark.parametrize("sign", (1.0, -1.0))
@pytest.mark.parametrize("drift", (0.9, 1.0, 1.08))
def test_laps_are_counted_at_the_starting_place_although_the_turn_drifts(sign: float, drift: float) -> None:
    counter = LapCounter()
    told = _drive(counter, 5 * LAP_FRAMES + LAP_FRAMES // 2, drift=drift, sign=sign)
    assert counter.passes == pytest.approx([n * LAP_FRAMES * DT for n in range(1, 6)], abs=0.15)
    assert all(0.0 <= late - when < 1.5 for late, when in zip(told, counter.passes))


def test_turning_on_without_ever_seeing_the_start_again_still_counts() -> None:
    counter = LapCounter()
    blank = np.random.default_rng(1).integers(0, 255, (90, 160), dtype=np.uint8)
    counter.update(blank, 0.0, 0.0)
    for i in range(1, LAP_FRAMES + 80):
        counter.update(np.random.default_rng(i + 5).integers(0, 255, (90, 160), dtype=np.uint8), 2 * math.pi / LAP_FRAMES, i * DT)
    assert counter.passes == pytest.approx([LAP_FRAMES * DT], abs=0.1)


def test_half_a_lap_and_a_wiggle_are_no_lap_and_reset_forgets() -> None:
    counter = LapCounter()
    _drive(counter, LAP_FRAMES // 2)
    assert counter.passes == []
    _drive(counter, 2 * LAP_FRAMES, start=LAP_FRAMES // 2)
    assert len(counter.passes) == 2
    counter.reset()
    assert counter.passes == []
    counter.update(np.zeros((90, 160), dtype=np.uint8), 0.0, 0.0)
    assert counter.passes == []
