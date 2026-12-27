"""Driving backwards: off by default, never mistaken for forwards, and visible to the camera."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.hardware.protocol import UdpCommandClient
from autonomous_rc.mapping.visual_odometry import VisualOdometry
from autonomous_rc.simulation.physics import BicycleCarPhysics
from conftest import FakeClock, FakeVideoCapture, MockUdpTransport, make_test_frame
from test_physical_backend import _make_backend
from test_visual_odometry import _drive, _odometry, renderer  # noqa: F401 (fixture)

BACK = ControlCommand(wheel=50.0, speed=100.0, reverse=True)


@pytest.fixture
def reversing(default_config: AppConfig) -> AppConfig:
    return replace(default_config, throttle=replace(default_config.throttle, allow_reverse=True))


def _client(config: AppConfig) -> UdpCommandClient:
    return UdpCommandClient(config, transport=MockUdpTransport(), sleep_fn=lambda _: None)


def test_reverse_is_a_stop_unless_the_config_allows_it(repo_root: Path, default_config: AppConfig) -> None:
    assert _client(default_config).encode(BACK).throttle == 128
    for path in [repo_root / "config.tuned.yaml", *repo_root.glob("config.live_v*.yaml")]:
        assert not load_config(path).throttle.allow_reverse, path.name


def test_reverse_bytes(reversing: AppConfig) -> None:
    client = _client(reversing)
    assert [client.encode(replace(BACK, speed=s)).throttle for s in (0.0, 1e-6, 100.0, 500.0)] == [128, 118, 92, 92]
    assert client.encode(replace(BACK, reverse=False)).throttle > 128


@pytest.mark.parametrize("allowed", [False, True])
def test_the_real_backend_never_turns_reverse_into_forward(default_config: AppConfig, allowed: bool) -> None:
    config = replace(default_config, throttle=replace(default_config.throttle, allow_reverse=allowed))
    clock = FakeClock()
    backend, transport = _make_backend(config, cap=FakeVideoCapture([make_test_frame(1)], loop=True, read_delay_s=0.002), clock=clock)
    with backend:
        backend.send_command(BACK)
        bytes_sent = {packet[10] for packet, _ in transport.snapshot()}
    assert max(bytes_sent) <= 128
    assert (92 in bytes_sent) is allowed


def test_config_rejects_reverse_bytes_that_drive_forward(repo_root: Path, tmp_path: Path) -> None:
    raw = yaml.safe_load((repo_root / "config.yaml").read_text(encoding="utf-8"))
    raw["throttle"].update(allow_reverse=True, reverse_min_byte=140)
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="reverse_min_byte"):
        load_config(path)


def test_simulated_car_brakes_then_rolls_back_on_the_same_circle(reversing: AppConfig) -> None:
    sim = replace(reversing.simulation, latency_frames=0)
    car = BicycleCarPhysics(sim, reversing.steering, reversing.throttle)
    car.reset(0.0, 0.0, 0.0)
    for _ in range(30):
        car.step(ControlCommand(speed=100.0), 0.04)
    top = car.state.speed_mps
    speeds = [car.step(replace(BACK, wheel=100.0), 0.04).speed_mps for _ in range(60)]
    assert 0.0 < speeds[0] < top and speeds[-1] < -0.02
    assert all(b <= a + 1e-9 for a, b in zip(speeds, speeds[1:]))
    # Wheels to the right while rolling back: the nose turns left (counter-clockwise).
    before = car.state.yaw_rad
    assert math.sin(car.step(replace(BACK, wheel=100.0), 0.04).yaw_rad - before) > 0.0


def test_camera_measures_reverse_only_when_asked(renderer) -> None:  # noqa: F811
    class Reversing(VisualOdometry):
        def step(self, image, *, reversing=True):
            return super().step(image, reversing=reversing)

    plain = _odometry()
    eyes = Reversing(plain._lens, plain._height, plain._lever * plain._height)
    found = _drive(renderer, eyes, -0.006, math.radians(2.0))
    assert np.median(found[:, 1]) == pytest.approx(-0.006, abs=6e-4)
    assert math.degrees(np.median(found[:, 0])) == pytest.approx(2.0, abs=0.35)
