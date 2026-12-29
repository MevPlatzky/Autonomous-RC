"""Offline safety tests for scripts/run_live.py (no camera, no UDP, no window)."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest

from autonomous_rc.backends.physical import PhysicalCarBackend
from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control import PidSpeedController
from autonomous_rc.core.types import ControlCommand, FramePacket
from autonomous_rc.hardware.protocol import UdpCommandClient
from autonomous_rc.hardware.rtsp_reader import LatestFrameGrabber
from autonomous_rc.mapping import BackgroundMapper, MapLog, TrackMapper, live_mapper, with_map_mode
from autonomous_rc.perception import LaneDetector, OverlayRenderer
from autonomous_rc.perception.types import TrackingStatus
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
        self.stall_cause: str | None = None
        self.armed = True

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
    session, made = _session(live, default_config, mapper=TrackMapper(default_config, synchronous=True))
    map_log = MapLog()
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
        session,
        renderer,
        recorder=recorder,
        show=lambda _: backend.log.append("show"),
        read_key=lambda: next(keys),
        map_log=map_log,
    )
    assert map_log.report is not None and map_log.report["assist_allowed"] is False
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


def _stall(backend: FakeBackend, cause: str | None) -> None:
    backend.stall_cause, backend.armed = cause, cause is None


@pytest.mark.parametrize("cause", ["video", "link"])
def test_stall_waits_and_driving_resumes_without_a_key(live: Any, default_config: AppConfig, cause: str) -> None:
    session, made = _session(live, default_config)
    session.handle_key(ord(" "))
    _feed(session, GOOD, 0, 5)
    _stall(made[0], cause)
    assert session.poll_fault() is False
    assert session.state == live.LiveState.WAITING and session.stall_cause == cause
    assert _feed(session, GOOD, 30, 2) == [ControlCommand.stop()] * 2
    _stall(made[0], None)
    assert session.poll_fault() is False and session.state == live.LiveState.RUNNING
    assert _feed(session, GOOD, 32, 1)[0].speed > 0.0


@pytest.mark.parametrize("key", [" ", "x"])
def test_pause_or_estop_while_waiting_cancels_the_resume(live: Any, default_config: AppConfig, key: str) -> None:
    session, made = _session(live, default_config)
    session.handle_key(ord(" "))
    _stall(made[0], "video")
    session.poll_fault()
    session.handle_key(ord(key))
    _stall(made[0], None)
    session.poll_fault()
    assert _feed(session, GOOD, 0, 5) == [ControlCommand.stop()] * 5
    assert session.state == (live.LiveState.PAUSED if key == " " else live.LiveState.ESTOP)
    assert made[0].estops == (1 if key == "x" else 0)


def test_stall_never_starts_a_paused_car_and_a_long_one_is_a_fault(live: Any, default_config: AppConfig) -> None:
    session, made = _session(live, default_config)
    _stall(made[0], "video")
    session.poll_fault()
    session.handle_key(ord(" "))  # no picture: START is refused instead of being remembered
    _stall(made[0], None)
    session.poll_fault()
    assert session.state == live.LiveState.PAUSED

    session.handle_key(ord(" "))
    _stall(made[0], "video")
    session.poll_fault()
    made[0].is_faulted, made[0].fault_reason = True, "video frame timeout"
    made[0].stall_cause = None
    assert session.poll_fault() is True
    _feed(session, GOOD, 0, 3)
    assert session.state == live.LiveState.FAULT


def test_first_command_after_a_stall_has_no_kick_and_the_lost_timer_starts_again(
    live: Any, default_config: AppConfig
) -> None:
    session, made = _session(live, default_config)
    controller = session._controller
    straight = session._detector.detect(FramePacket(0.0, 0, GOOD))
    turn = replace(straight, lateral_error=0.4)  # scripted, so only the controller is tested
    session.handle_key(ord(" "))
    session._detector.detect = lambda packet: straight
    _feed(session, GOOD, 0, 5)
    session._detector.detect = lambda packet: replace(straight, status=TrackingStatus.LOST)
    _feed(session, GOOD, 5, 10)
    assert session._lost_since is not None and session.state == live.LiveState.RUNNING  # LOST when the video stops

    session._detector.detect = lambda packet: turn
    for old_pictures in (0, 1):
        _stall(made[0], "video")
        session.poll_fault()
        session._detector.detect = lambda packet: replace(straight, lateral_error=-0.5)
        _feed(session, GOOD, 59, old_pictures)  # shown while waiting; must not count as the previous error
        session._detector.detect = lambda packet: turn
        _feed(session, GOOD, 60, 1)
        _stall(made[0], None)
        (command,) = _feed(session, GOOD, 61, 1)
        assert session.state == live.LiveState.RUNNING and session._lost_since is None
        assert controller.last_debug.d_term == 0.0 and controller.last_debug.dt <= default_config.control.dt_max_s
        assert command.wheel > 50.0 and command.speed > 0.0


def test_timing_of_every_stage_is_reported(live: Any, default_config: AppConfig) -> None:
    session, _ = _session(live, default_config)
    session.process(FramePacket(0.0, 0, GOOD, grab_ms=30.0, convert_ms=5.0, queue_ms=1.0))
    assert list(session.timing) == ["grab_ms", "convert_ms", "queue_ms", "perceive_ms", "control_ms", "send_ms"]
    assert session.timing["grab_ms"] == 30.0 and session.timing["perceive_ms"] > session.timing["send_ms"] >= 0.0


def test_track_map_follows_the_drive_and_cannot_stop_it(live: Any, default_config: AppConfig) -> None:
    session, _ = _session(live, default_config)
    assert session.track_map is None and session.map_report is None  # mapping is off unless a mapper is given
    mapper = TrackMapper(default_config, synchronous=True)
    session, _ = _session(live, default_config, mapper=mapper)
    _feed(session, GOOD, 0, 5)
    assert mapper.pose.tolist() == [0.0, 0.0, 0.0]  # paused: nothing is driven, nothing is learned
    session.handle_key(ord(" "))
    _feed(session, GOOD, 5, 25)
    assert mapper.pose[0] > 0.01
    assert session.track_map["state"] == "LEARNING"
    assert session.map_report["assist_blocked_by"] == ["no loop closure"]
    session.handle_key(ord(" "))
    session.handle_key(ord(" "))  # START again: the car may stand somewhere else now
    assert mapper.pose.tolist() == [0.0, 0.0, 0.0]

    def broken(*_args: Any) -> None:
        raise RuntimeError("bad map")

    mapper.update = broken  # type: ignore[method-assign]
    speeds = [c.speed for c in _feed(session, GOOD, 30, 5)]
    assert all(s > 0.0 for s in speeds)
    assert session.state == live.LiveState.RUNNING and session.track_map is None


def test_speed_cap_cuts_straights_and_leaves_turn_throttle_alone(live: Any, repo_root: Path) -> None:
    """45 / 73 / 100 % of config.live_v4.yaml are bytes 155 / 165 / 175; a turn needs only 29 %."""
    cfg = load_config(repo_root / "configs/config.live_v4.yaml")
    client = UdpCommandClient(cfg, transport=MockUdpTransport())

    class FixedController(PidSpeedController):
        wanted = ControlCommand(wheel=50.0, speed=100.0)

        def compute(self, *_args: Any, **_kwargs: Any) -> ControlCommand:
            return self.wanted

    backend, controller = FakeBackend([]), FixedController(cfg.control)
    session = live.LiveSession(lambda: backend, LaneDetector(cfg.perception), controller, speed_cap=100.0)
    session.state = live.LiveState.RUNNING

    def sent(command: ControlCommand, cap: float) -> int:
        controller.wanted, session.speed_cap = command, cap
        session.process(FramePacket(timestamp=0.0, frame_idx=0, image=GOOD))
        return client.map_throttle(backend.commands[-1].speed)

    straight = ControlCommand(wheel=50.0, speed=cfg.control.max_speed)
    turn = ControlCommand(wheel=100.0, speed=cfg.control.min_speed + cfg.control.turn_throttle_boost)
    assert [sent(straight, cap) for cap in (45.0, 73.0, 100.0)] == [155, 165, 175]
    assert [sent(turn, cap) for cap in (45.0, 73.0, 100.0)] == [149, 149, 149]


def test_a_shown_map_runs_in_its_own_process(live: Any, repo_root: Path) -> None:
    """In the control loop it cut the real car from 25 to 18 commands per second."""
    cfg = load_config(repo_root / "configs/config.live_v5.yaml")
    assert live_mapper(cfg) is None
    assert isinstance(live_mapper(with_map_mode(cfg, "assist")), TrackMapper)
    mapper = live_mapper(with_map_mode(cfg, "show"))
    assert isinstance(mapper, BackgroundMapper)
    session, _ = _session(live, cfg, mapper=mapper)
    assert session.track_map is not None and session.map_report["closure_time_s"] is None
    session.handle_key(ord(" "))
    lanes, deadline = 0, time.monotonic() + 30.0
    while time.monotonic() < deadline and mapper.snapshot()["speed"] == 0.0:
        _feed(session, GOOD, lanes, 1)
        lanes += 1
        time.sleep(0.02)
    assert session.track_map["speed"] > 0.0  # the process answers
    assert set(session.track_map) == set(TrackMapper(cfg).snapshot())  # complete before any road is known
    session.set_mapper(None)
    assert session.track_map is None
    mapper._process.join(10.0)
    assert mapper._process.exitcode == 0


def test_a_slow_map_process_skips_pictures_instead_of_waiting(repo_root: Path) -> None:
    cfg = with_map_mode(load_config(repo_root / "configs/config.live_v5.yaml"), "show")
    mapper = BackgroundMapper(cfg)
    try:
        lane = LaneDetector(cfg.perception).detect(FramePacket(timestamp=0.0, frame_idx=0, image=GOOD))
        for _ in range(20):  # the process is still starting
            mapper.update(lane, 0.0, (640, 360), GOOD)
            mapper.note_sent(ControlCommand(50.0, 50.0))
        assert mapper.skipped >= 10
    finally:
        mapper.close()


def test_the_program_ends_even_if_the_map_process_never_took_the_pictures(repo_root: Path, tmp_path: Path) -> None:
    script = tmp_path / "ends.py"
    script.write_text(
        """
import sys
import numpy as np
from autonomous_rc.config import load_config
from autonomous_rc.mapping import BackgroundMapper, with_map_mode

if __name__ == "__main__":
    mapper = BackgroundMapper(with_map_mode(load_config(sys.argv[1]), "show"))
    mapper._starter.join()
    for _ in range(6):
        mapper._inbox.put(("frame", np.zeros((360, 640, 3), np.uint8), None))
    mapper.close()
""",
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, str(script), str(repo_root / "configs/config.live_v5.yaml")],
        env={**os.environ, "PYTHONPATH": str(repo_root / "src")}, timeout=60, check=False,
    )
    assert done.returncode == 0


@pytest.mark.parametrize(("mode", "expected"), [("show", ["send", "map"]), ("assist", ["map", "send"])])
def test_a_map_that_is_only_shown_never_delays_the_command(
    live: Any, default_config: AppConfig, mode: str, expected: list[str]
) -> None:
    cfg = with_map_mode(default_config, mode)
    mapper = TrackMapper(cfg, synchronous=True)
    session, _ = _session(live, cfg, mapper=mapper)
    session.handle_key(ord(" "))
    order: list[str] = []
    update, send = mapper.update, session.backend.send_command
    mapper.update = lambda *a: (order.append("map"), update(*a))[1]  # type: ignore[method-assign]
    session.backend.send_command = lambda c: (order.append("send"), send(c))[1]
    _feed(session, np.full((360, 640, 3), 255, np.uint8), 0, 1)
    assert order == expected
