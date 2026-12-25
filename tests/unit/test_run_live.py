"""Offline safety tests for scripts/run_live.py (no camera, no UDP, no window)."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

from autonomous_rc.backends.physical import PhysicalCarBackend
from autonomous_rc.config import AppConfig
from autonomous_rc.control import PidSpeedController
from autonomous_rc.core.types import ControlCommand, FramePacket
from autonomous_rc.hardware.protocol import UdpCommandClient
from autonomous_rc.hardware.rtsp_reader import LatestFrameGrabber
from autonomous_rc.perception import LaneDetector, OverlayRenderer
from conftest import FakeVideoCapture, MockUdpTransport, make_white_board_frame


@pytest.fixture
def live(repo_root: Path) -> Any:
    spec = importlib.util.spec_from_file_location("run_live", repo_root / "scripts" / "run_live.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_live"] = module  # dataclass/enum resolution
    spec.loader.exec_module(module)
    return module


class FakeBackend:
    """Physical-backend stand-in that logs every call in order."""

    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.commands: list[ControlCommand] = []
        self.packets: list[FramePacket] = []
        self.is_faulted = False
        self.fault_reason: str | None = None
        self.estops = 0
        self.closed = False
        self.can_rearm = True

    def open(self) -> None:
        self.log.append("open")

    def close(self) -> None:
        self.closed = True

    def wait_for_new_frame(self, last_frame_idx: int, timeout_s: float = 0.02) -> FramePacket | None:
        fresh = [p for p in self.packets if p.frame_idx > last_frame_idx]
        return fresh[0] if fresh else None

    def send_command(self, command: ControlCommand) -> None:
        self.log.append("send")
        self.commands.append(command)

    def emergency_stop(self) -> None:
        self.estops += 1

    def clear_emergency_stop(self) -> bool:
        return self.can_rearm

    def frame_age_ms(self) -> float:
        return 5.0


GOOD = make_white_board_frame()
BLANK = np.full((360, 640, 3), 228, dtype=np.uint8)


def _session(live: Any, cfg: AppConfig, **kwargs: Any) -> tuple[Any, list[FakeBackend]]:
    made: list[FakeBackend] = []

    def factory() -> FakeBackend:
        made.append(FakeBackend([]))
        return made[-1]

    detector = LaneDetector(cfg.perception, profile_name="white_board_black_dash")
    return live.LiveSession(factory, detector, PidSpeedController(cfg.control), **kwargs), made


def _feed(session: Any, image: np.ndarray, start: int, count: int) -> list[ControlCommand]:
    return [session.process(FramePacket(i * 0.04, i, image))[1] for i in range(start, start + count)]


def test_no_motion_until_space_and_cap_applies(live: Any, default_config: AppConfig) -> None:
    session, made = _session(live, default_config)
    assert session.state == live.LiveState.PAUSED
    assert all(c == ControlCommand.stop() for c in _feed(session, GOOD, 0, 5))
    session.handle_key(ord(" "))
    speeds = [c.speed for c in _feed(session, GOOD, 5, 5)]
    assert all(0.0 < s <= 35.0 for s in speeds)
    session.handle_key(ord(" "))
    assert session.state == live.LiveState.PAUSED
    assert made[0].commands[-1] == ControlCommand.stop()


def test_speed_cap_keys_step_by_five_and_clamp(live: Any, default_config: AppConfig) -> None:
    session, _ = _session(live, default_config)
    session.handle_key(ord("+"))
    assert session.speed_cap == 40.0
    session.handle_key(ord("-"))
    session.handle_key(ord("-"))
    assert session.speed_cap == 30.0
    for _ in range(30):
        session.handle_key(ord("-"))
    assert session.speed_cap == 0.0
    session.handle_key(ord(" "))
    assert all(c.speed == 0.0 for c in _feed(session, GOOD, 0, 3))
    for _ in range(30):
        session.handle_key(ord("="))
    assert session.speed_cap == 100.0


def test_estop_requires_rearm_and_returns_to_paused(live: Any, default_config: AppConfig) -> None:
    session, made = _session(live, default_config)
    session.handle_key(ord(" "))
    session.handle_key(ord("x"))
    assert session.state == live.LiveState.ESTOP and made[0].estops == 1
    session.handle_key(ord(" "))
    assert session.state == live.LiveState.ESTOP
    made[0].can_rearm = False
    session.handle_key(ord("e"))
    assert session.state == live.LiveState.ESTOP
    made[0].can_rearm = True
    session.handle_key(ord("e"))
    assert session.state == live.LiveState.PAUSED


def test_no_profile_key_and_quit_keys(live: Any, default_config: AppConfig) -> None:
    session, _ = _session(live, default_config)
    session.handle_key(ord(" "))
    for key in "mM":  # the former white/pink toggle: the surface is detected automatically now
        assert session.handle_key(ord(key)) is True
        assert session.state == live.LiveState.RUNNING
        assert session._detector.profile_name == "white_board_black_dash"
    assert session.handle_key(ord("q")) is False
    assert session.handle_key(27) is False


@pytest.mark.parametrize("pause_on_lost", [True, False])
def test_lost_lane_stops_then_pauses_or_auto_resumes(
    live: Any, default_config: AppConfig, pause_on_lost: bool
) -> None:
    session, _ = _session(live, default_config, pause_on_lost=pause_on_lost)
    session.handle_key(ord(" "))
    _feed(session, GOOD, 0, 5)
    # 6 coasting frames, then LOST for more than 0.5 s
    lost = _feed(session, BLANK, 5, 25)
    assert lost[-1] == ControlCommand.stop()
    back = _feed(session, GOOD, 30, 5)
    if pause_on_lost:
        assert session.state == live.LiveState.PAUSED
        assert all(c.speed == 0.0 for c in back)
    else:
        assert session.state == live.LiveState.RUNNING
        assert back[-1].speed > 0.0


def test_fault_blocks_driving_and_e_reconnects_with_new_backend(live: Any, default_config: AppConfig) -> None:
    session, made = _session(live, default_config)
    session.handle_key(ord(" "))
    made[0].is_faulted, made[0].fault_reason = True, "video frame timeout"
    assert session.poll_fault() is True
    session.handle_key(ord(" "))
    assert session.state == live.LiveState.FAULT
    session.handle_key(ord("e"))
    assert len(made) == 2 and made[0].closed
    assert session.state == live.LiveState.PAUSED


def test_loop_sends_before_drawing_and_never_reprocesses_a_frame(live: Any, default_config: AppConfig) -> None:
    session, made = _session(live, default_config)
    backend = made[0]
    backend.packets = [FramePacket(i * 0.04, i, GOOD) for i in range(3)]
    renderer = OverlayRenderer(default_config.overlay)
    original = renderer.render

    def logged_render(*args: Any, **kwargs: Any) -> np.ndarray:
        backend.log.append("render")
        return original(*args, **kwargs)

    renderer.render = logged_render  # type: ignore[method-assign]

    class Recorder:
        rows: list[tuple[float, int, ControlCommand]] = []

        def record(self, packet: FramePacket, _view: np.ndarray, command: ControlCommand) -> None:
            backend.log.append("record")
            self.rows.append((packet.timestamp, packet.frame_idx, command))

    keys = iter([-1] * 7 + [ord("q")])  # more iterations than frames
    recorder = Recorder()
    live.run_loop(
        session, renderer, recorder=recorder, show=lambda _: backend.log.append("show"), read_key=lambda: next(keys)
    )
    first = backend.log[: backend.log.index("show") + 1]
    assert first == ["send", "render", "record", "show"]
    assert backend.log.count("send") == 3
    assert [r[1] for r in recorder.rows] == [0, 1, 2]
    assert all(r[2] == ControlCommand.stop() for r in recorder.rows)  # logs what was really sent


def test_exit_sends_calibrated_neutral_burst(live: Any, default_config: AppConfig) -> None:
    cfg = replace(default_config, safety=replace(default_config.safety, stop_burst_interval_s=0.0))
    transport = MockUdpTransport()

    def factory() -> PhysicalCarBackend:
        cap = FakeVideoCapture(frames=[GOOD], loop=True, read_delay_s=0.005)
        return PhysicalCarBackend(
            cfg,
            udp_client=UdpCommandClient(cfg, transport=transport, sleep_fn=lambda _: None),
            grabber=LatestFrameGrabber("fake", capture_factory=lambda _: cap, connect_timeout_s=2.0),
            command_timeout_s=0.3,
        )

    detector = LaneDetector(cfg.perception, profile_name="white_board_black_dash")
    session = live.LiveSession(factory, detector, PidSpeedController(cfg.control))
    session.open()
    keys = iter([ord(" ")] + [-1] * 10 + [ord("q")])
    try:
        live.run_loop(session, OverlayRenderer(cfg.overlay), show=lambda _: None, read_key=lambda: next(keys))
    finally:
        session.close()
    sent = [p for p, _ in transport.snapshot()]
    assert any(p[10] > 128 for p in sent)
    assert all((p[9], p[10]) == (113, 128) for p in sent[-10:])


def test_dry_run_never_opens_a_socket_transport(live: Any, default_config: AppConfig) -> None:
    backend = live._make_backend(default_config, dry_run=True)
    assert isinstance(backend._udp._transport, live.NullUdpTransport)
    args = live.build_parser().parse_args([])
    assert args.no_pause_on_lost is False and args.max_speed_cap == 35.0
    assert args.profile == "auto"


def _hold_cfg(cfg: AppConfig, hold_s: float = 0.6) -> AppConfig:
    control = replace(
        cfg.control, kp=200.0, lost_hold_s=hold_s, lost_hold_decay=0.8, lost_hold_speed=60.0
    )
    return replace(cfg, control=control)


@pytest.mark.parametrize("pause_on_lost", [True, False])
def test_turn_hold_is_bounded_capped_and_ends_stopped(
    live: Any, default_config: AppConfig, pause_on_lost: bool
) -> None:
    session, _ = _session(live, _hold_cfg(default_config), pause_on_lost=pause_on_lost)
    session.handle_key(ord(" "))
    turn = make_white_board_frame(center_offset_px=70)
    _feed(session, turn, 0, 8)
    lost = _feed(session, BLANK, 8, 60)
    assert any(c.wheel > 70.0 and c.speed == 35.0 for c in lost[7:15])  # held, below the speed cap
    first_stop = next(i for i, c in enumerate(lost) if c == ControlCommand.stop())
    # 6 coasting frames + 0.6 s hold, then the car stays stopped (frames are 0.04 s apart).
    assert 6 + 13 <= first_stop <= 6 + 18
    assert all(c == ControlCommand.stop() for c in lost[first_stop:])
    assert session.state == (live.LiveState.PAUSED if pause_on_lost else live.LiveState.RUNNING)


@pytest.mark.parametrize("key", ["x", " "])
def test_estop_and_pause_override_the_turn_hold(live: Any, default_config: AppConfig, key: str) -> None:
    session, _ = _session(live, _hold_cfg(default_config))
    session.handle_key(ord(" "))
    _feed(session, make_white_board_frame(center_offset_px=70), 0, 8)
    held = _feed(session, BLANK, 8, 9)
    assert session._controller.holding_turn and held[-1].speed > 0.0
    session.handle_key(ord(key))
    assert all(c == ControlCommand.stop() for c in _feed(session, BLANK, 17, 6))
