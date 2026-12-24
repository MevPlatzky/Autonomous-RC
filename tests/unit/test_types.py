"""Unit tests for core domain types and CarBackend context-manager contract."""

from __future__ import annotations

import numpy as np
import pytest

from autonomous_rc.core import (
    BatteryLevel,
    CameraProfileReport,
    CarBackend,
    ControlCommand,
    FramePacket,
    VideoMetadata,
)


def test_control_command_clamping_and_stop() -> None:
    assert ControlCommand.stop() == ControlCommand(wheel=50.0, speed=0.0)
    assert ControlCommand(wheel=-10.0, speed=150.0).clamped() == ControlCommand(
        wheel=0.0, speed=100.0
    )
    assert ControlCommand(wheel=120.0, speed=-5.0).clamped() == ControlCommand(
        wheel=100.0, speed=0.0
    )
    assert ControlCommand(wheel=42.5, speed=60.0).clamped() == ControlCommand(
        wheel=42.5, speed=60.0
    )


@pytest.mark.parametrize(
    ("wheel", "speed"),
    [
        (float("nan"), 0.0),
        (50.0, float("nan")),
        (float("inf"), 0.0),
        (50.0, float("-inf")),
    ],
)
def test_control_command_rejects_non_finite(wheel: float, speed: float) -> None:
    with pytest.raises(ValueError):
        ControlCommand(wheel=wheel, speed=speed).clamped()


def test_battery_level_values() -> None:
    assert BatteryLevel.FULL.value == "Full"
    assert BatteryLevel.MEDIUM.value == "Medium"
    assert BatteryLevel.EMPTY.value == "Empty"


def test_frame_packet_and_report_fields() -> None:
    img = np.zeros((10, 20, 3), dtype=np.uint8)
    pkt = FramePacket(timestamp=1.25, frame_idx=3, image=img)
    assert pkt.timestamp == 1.25
    assert pkt.frame_idx == 3
    assert pkt.image.shape == (10, 20, 3)

    report = CameraProfileReport(
        clip_path="runs/sample.mp4",
        width=640,
        height=360,
        frame_count=100,
        duration_s=4.0,
        effective_fps=25.0,
    )
    assert report.effective_fps == 25.0


class _DummyBackend(CarBackend):
    def __init__(self) -> None:
        self.events: list[str] = []

    def open(self) -> None:
        self.events.append("open")

    def read_frame(self) -> FramePacket | None:
        return None

    def get_metadata(self) -> VideoMetadata:
        return VideoMetadata(width=0, height=0, fps=25.0, frame_count=None)

    def send_command(self, command: ControlCommand) -> None:
        self.events.append(f"cmd:{command.wheel},{command.speed}")

    def emergency_stop(self) -> None:
        self.events.append("estop")

    def get_battery_status(self) -> BatteryLevel:
        return BatteryLevel.FULL

    def close(self) -> None:
        self.events.append("close")


def test_car_backend_context_manager_closes_on_exception() -> None:
    backend = _DummyBackend()
    with pytest.raises(RuntimeError, match="boom"):
        with backend as active:
            assert active is backend
            raise RuntimeError("boom")
    assert backend.events == ["open", "close"]
