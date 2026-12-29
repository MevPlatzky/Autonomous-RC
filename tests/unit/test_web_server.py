"""HTTP, gallery and safety tests for the web cockpit (no car, no window, loopback only)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import csv
from dataclasses import replace
import http.client
import json
from pathlib import Path
import shutil
import socket
import struct
import struct
import threading
import time
from typing import Any

import cv2
import numpy as np
import pytest

from autonomous_rc.backends.physical import PhysicalCarBackend
from autonomous_rc.config import AppConfig
from autonomous_rc.hardware.protocol import UdpCommandClient
from autonomous_rc.hardware.rtsp_reader import LatestFrameGrabber
from autonomous_rc.perception.types import SurfaceInfo
from autonomous_rc.recording.race_recorder import CSV_HEADER
from autonomous_rc.web import gallery as web_gallery, publisher as web_publisher, session as web_session, sync as web_sync
from autonomous_rc.web.server import WebServer, host_allowed
from autonomous_rc.web.session import SessionManager, default_config_path, load_run_live
from conftest import FakeVideoCapture, MockUdpTransport, make_synthetic_mp4, make_white_board_frame

CLIENT = "browser-one"
NEUTRAL = (113, 128)


class Api:
    """Minimal HTTP client; each call uses its own connection."""

    def __init__(self, server: WebServer) -> None:
        self.server = server
        self.port = server.server_port

    def raw(
        self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None
    ) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, body, headers or {})
            res = conn.getresponse()
            return res.status, res.read()
        finally:
            conn.close()

    def get(self, path: str) -> tuple[int, Any]:
        status, data = self.raw("GET", path)
        return status, json.loads(data)

    def post(self, path: str, body: Any = None, client: str = CLIENT, **headers: str) -> tuple[int, Any]:
        base = {"Content-Type": "application/json", "X-RC-Client": client}
        status, data = self.raw("POST", path, json.dumps(body or {}).encode(), {**base, **headers})
        return status, json.loads(data)

    def action(self, name: str, client: str = CLIENT) -> tuple[int, Any]:
        body: dict[str, Any] = {"action": name}
        if name == "start":
            body["epoch"] = self.state().get("epoch")
        return self.post("/api/action", body, client)

    def state(self) -> Any:
        return self.get("/api/state")[1]

    def wait(self, predicate: Callable[[Any], bool], timeout: float = 10.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.state()
            if predicate(state):
                return state
            time.sleep(0.02)
        raise AssertionError(f"condition not reached; last state: {self.state()}")


@pytest.fixture
def serve(tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Api]]:
    monkeypatch.chdir(repo_root)
    started: list[tuple[WebServer, SessionManager]] = []

    def start(**kwargs: Any) -> Api:
        kwargs.setdefault("runs_dir", tmp_path / "runs")
        manager = SessionManager(repo_root / "configs/config.tuned.yaml", **kwargs)
        server = WebServer(("127.0.0.1", 0), manager, assets_dir=tmp_path / "assets")
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        started.append((server, manager))
        return Api(server)

    yield start
    for server, manager in started:
        manager.shutdown()
        server.shutdown()
        server.server_close()


class FakeCar:
    """Real PhysicalCarBackend and packet encoding, over a fake camera and an in-memory socket."""

    def __init__(self) -> None:
        self.transport = MockUdpTransport()
        self.capture = FakeVideoCapture(frames=[make_white_board_frame()], loop=True, read_delay_s=0.03)

    def __call__(self, cfg: AppConfig) -> PhysicalCarBackend:
        cfg = replace(cfg, safety=replace(cfg.safety, stop_burst_interval_s=0.0))
        return PhysicalCarBackend(
            cfg,
            udp_client=UdpCommandClient(cfg, transport=self.transport),
            grabber=LatestFrameGrabber("fake", capture_factory=lambda _: self.capture, connect_timeout_s=2.0),
            command_timeout_s=0.3,
        )

    def packets(self) -> list[tuple[int, int]]:
        return [(p[9], p[10]) for p, _ in self.transport.snapshot()]

    def moving(self) -> bool:
        return any(throttle > 128 for _, throttle in self.packets())


REAL = {"mode": "real", "speed_cap": 50, "record": False}


def _open_real(serve: Callable[..., Api]) -> tuple[Api, FakeCar]:
    car = FakeCar()
    api = serve(real_backend_factory=car)
    assert api.post("/api/session", REAL)[0] == 201
    api.wait(lambda s: s["phase"] == "open" and s["fps"] > 0)
    return api, car


class Heart:
    """Sends heartbeats in the background, like an open browser tab."""

    def __init__(self, api: Api, client: str = CLIENT) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(api, client), daemon=True)

    def _run(self, api: Api, client: str) -> None:
        while not self._stop.wait(0.2):
            api.post("/api/heartbeat", client=client)

    def __enter__(self) -> Heart:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


# --------------------------------------------------------------------- real car (faked hardware)
def test_real_car_starts_paused_and_moves_only_after_start(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    time.sleep(0.4)
    api.get("/api/info")
    assert api.state()["state"] == "PAUSED"
    assert car.packets() and set(car.packets()) == {NEUTRAL}
    assert api.action("start")[0] == 200
    with Heart(api):
        state = api.wait(lambda s: s["speed"] > 0)
        assert state["state"] == "RUNNING" and state["speed"] <= 50.0
        assert state["race"]["progress"] is None  # no ground truth on the real car
        assert car.moving()
        assert api.action("lap")[0] == 200
        assert api.state()["race"]["laps"] == 1
        assert api.action("pause")[0] == 200
    car.transport.clear()
    time.sleep(0.3)
    assert set(car.packets()) == {NEUTRAL}


def test_estop_works_from_any_state_and_needs_rearm_then_start(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    with Heart(api):
        api.action("start")
        api.wait(lambda s: s["speed"] > 0)
        assert api.post("/api/estop", client="another-phone")[0] == 200  # anyone may stop
        assert api.state()["status"] == "estop"
        car.transport.clear()
        api.wait(lambda s: s["state"] == "ESTOP")
        status, body = api.action("start")
        # Refused before / while / after the loop confirms the stop (the epoch we quote may already be old).
        assert status == 409 and body["error"] in ("estop", "stale_start", "rearm_first")
        api.wait(lambda s: s["reason"] == "estop")
        time.sleep(0.3)
        assert set(car.packets()) == {NEUTRAL}
        assert api.action("rearm")[0] == 200
        time.sleep(0.2)
        assert api.state()["state"] == "PAUSED" and not car.moving()
        assert api.post("/api/estop")[0] == 200  # also while paused
        api.wait(lambda s: s["state"] == "ESTOP")


def test_estop_does_not_wait_for_a_stuck_control_loop(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    session = api.server.manager.current
    assert session is not None
    release = threading.Event()
    with Heart(api):
        api.action("start")
        api.wait(lambda s: s["speed"] > 0)
        session._live.process = lambda packet: release.wait(5.0)  # the loop hangs inside one frame
        time.sleep(0.1)
        car.transport.clear()
        t0 = time.monotonic()
        assert api.post("/api/estop")[0] == 200
        assert time.monotonic() - t0 < 0.5
        assert car.packets()[-10:] == [NEUTRAL] * 10
        assert api.state()["status"] == "estop"
        release.set()


def test_dead_man_pauses_the_real_car_and_reconnect_does_not_resume(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    api.action("start")
    api.wait(lambda s: s["speed"] > 0)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.0:  # heartbeats of a mere spectator do not count
        assert api.post("/api/heartbeat", client="spectator")[1]["owner"] is False
        time.sleep(0.1)
    state = api.wait(lambda s: s["state"] == "PAUSED", timeout=3.0)
    assert state["reason"] == "deadman"
    car.transport.clear()
    with Heart(api):  # the browser is back
        time.sleep(0.5)
        assert api.state()["state"] == "PAUSED" and not car.moving()


def test_control_loop_crash_stops_the_car(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    session = api.server.manager.current
    assert session is not None
    api.action("start")
    api.wait(lambda s: s["speed"] > 0)

    def boom(packet: Any) -> None:
        raise RuntimeError("detector bug")

    session._live.process = boom
    state = api.wait(lambda s: s["phase"] == "error")
    assert "detector bug" in state["error"]
    assert car.packets()[-10:] == [NEUTRAL] * 10
    car.transport.clear()  # the link stays open, so neutral is repeated and ESTOP still sends
    time.sleep(0.2)
    assert car.packets() and set(car.packets()) == {NEUTRAL}
    assert api.post("/api/estop") == (200, {"ok": True})
    assert api.post("/api/session", REAL)[0] == 201  # a retry replaces the crashed session


def test_single_send_error_keeps_the_race_running_and_is_counted(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    deliver, failed = car.transport.send, threading.Event()

    def flaky(payload: bytes, address: tuple[str, int]) -> None:
        if not failed.is_set():
            failed.set()
            raise OSError("one bad packet")
        deliver(payload, address)

    with Heart(api):
        api.action("start")
        api.wait(lambda s: s["speed"] > 0)
        car.transport.send = flaky  # type: ignore[method-assign]
        state = api.wait(lambda s: s["adv"]["send_failures"] == [0, 1])
        assert state["state"] == "RUNNING"


def test_config_is_chosen_per_session_from_a_fixed_list(serve: Callable[..., Api]) -> None:
    api = serve(real_backend_factory=FakeCar())
    info = api.get("/api/info")[1]
    assert info["config"] == "config.tuned.yaml"
    assert [(c["name"], c["experimental"]) for c in info["configs"]] == [
        ("config.tuned.yaml", False),  # what this server was started with
        ("config.live_v8.yaml", True), ("config.live_v7.yaml", True), ("config.live_v6.yaml", False), ("config.live_v5.yaml", True), ("config.live_v3.yaml", False),
    ]
    assert info["throttle"]["config.live_v6.yaml"]["max_byte"] == 175
    assert [n for n, t in info["throttle"].items() if t["own_limit"]] == ["config.live_v8.yaml"]  # starts at 100 %
    for bad in ("../config.live_v3.yaml", "C:/x.yaml", "config.live_v1.yaml", 7, ["config.live_v3.yaml"]):
        assert api.post("/api/session", {**REAL, "config": bad}) == (400, {"ok": False, "error": "bad_config"})
    assert api.post("/api/session", {**REAL, "config": "config.live_v3.yaml"})[0] == 201
    assert api.state()["adv"]["config"] == "config.live_v3.yaml"
    assert api.post("/api/session", {**REAL, "config": "config.tuned.yaml"})[0] == 409  # never under a live session


def test_the_map_is_shown_by_default_and_can_be_switched_off_while_driving(serve: Callable[..., Api]) -> None:
    api = serve(real_backend_factory=FakeCar())
    for bad in ("on", 1, ["show"], {}):
        assert api.post("/api/session", {**REAL, "map": bad}) == (400, {"ok": False, "error": "bad_map"})
    assert api.post("/api/session", REAL)[0] == 201
    api.wait(lambda s: s["phase"] == "open" and s["adv"]["map"])
    with Heart(api):
        api.action("start")
        api.wait(lambda s: s["race"]["elapsed"] > 0.2)
        live = api.server.manager.current._live
        assert live._mapper.steers is False
        for action, shown in (("map_off", False), ("map_on", True), ("map_on", True)):
            assert api.action(action)[0] == 200
            state = api.state()
            assert (state["adv"]["map"], state["state"]) == (shown, "RUNNING")
        assert live._mapper.steers is False
        assert api.post("/api/action", {"action": "map_off"}, "someone-else-123")[1]["error"] == "not_owner"


def test_real_laps_come_from_the_camera_and_the_button_is_only_a_backup(serve: Callable[..., Api]) -> None:
    api = serve(real_backend_factory=FakeCar())
    api.post("/api/session", REAL)
    api.wait(lambda s: s["phase"] == "open" and s["fps"] > 0)
    session = api.server.manager.current
    race, live = session._race, session._live
    race.active, race.elapsed = True, 30.0

    class Map:
        track_map: dict[str, Any] = {"passes": [12.0]}  # seen at 12 s on the picture clock

    session._take_camera_laps(Map, now=13.0)
    assert (race.laps, race.lap_times, session._lap_source()) == (1, [29.0], "camera")
    session._take_camera_laps(Map, now=13.1)  # the same list again
    assert race.laps == 1
    live.state = type(live.state)("RUNNING")
    request = web_session._Request("lap", CLIENT)
    race.elapsed = 31.0
    session._apply(live, request)  # pressed for the lap the camera has just counted
    assert race.laps == 1
    race.elapsed = 41.0
    session._apply(live, request)  # the camera missed one
    assert (race.laps, race.lap_times[-1], session._lap_source()) == (2, 12.0, "camera+manual")
    Map.track_map = {"passes": [12.0, 23.5]}
    session._take_camera_laps(Map, now=24.0)  # ... or was only slower than the finger
    assert race.laps == 2


def test_a_session_can_open_without_the_map(serve: Callable[..., Api]) -> None:
    api = serve(real_backend_factory=FakeCar())
    assert api.post("/api/session", {**REAL, "map": "off"})[0] == 201
    api.wait(lambda s: s["phase"] == "open")
    assert api.state()["adv"]["map"] is False
    assert api.action("map_on")[0] == 200
    assert api.state()["adv"]["map"] is True


def _net_down(payload: bytes, address: tuple[str, int]) -> None:
    raise OSError(10051, "network unreachable")


class Stall:
    """Freezes the fake camera, or makes every send fail."""

    def __init__(self, car: FakeCar, cause: str) -> None:
        self._car, self._cause, self._end = car, cause, threading.Event()
        self._read, self._send = car.capture.read, car.transport.send

    def start(self) -> None:
        if self._cause == "link":
            self._car.transport.send = _net_down  # type: ignore[method-assign]
        else:
            self._car.capture.read = lambda: (self._end.wait(10.0), self._read())[1]  # type: ignore[method-assign]

    def stop(self) -> None:
        self._end.set()
        self._car.capture.read = self._read  # type: ignore[method-assign]
        self._car.transport.send = self._send  # type: ignore[method-assign]


@pytest.mark.parametrize("cause", ["video", "link"])
def test_one_second_stall_is_survived_and_logged(serve: Callable[..., Api], tmp_path: Path, cause: str) -> None:
    car = FakeCar()
    api = serve(real_backend_factory=car)
    api.post("/api/session", {**REAL, "record": True})
    api.wait(lambda s: s["phase"] == "open" and s["fps"] > 0)
    stall = Stall(car, cause)
    with Heart(api):
        api.action("start")
        api.wait(lambda s: s["race"]["elapsed"] > 0.3)
        stall.start()
        state = api.wait(lambda s: s["state"] == "WAITING", timeout=1.0)
        assert state["status"] == "waiting" and state["speed"] == 0 and state["recording"]
        elapsed = state["race"]["elapsed"]
        time.sleep(0.75)
        assert api.state()["state"] == "WAITING"
        stall.stop()
        state = api.wait(lambda s: s["state"] == "RUNNING" and s["speed"] > 0, timeout=2.0)
        assert state["race"]["elapsed"] - elapsed < 0.6  # the wait itself is not race time
        assert set(state["adv"]["timing"]) == set(web_publisher.TIMING_KEYS)
        assert state["adv"]["timing"]["grab_ms"] > 0 and state["adv"]["timing"]["convert_ms"] is None
        api.wait(lambda s: s["race"]["elapsed"] > elapsed + 0.3)
        api.action("pause")
    _, meta, _, rows = _recorded_run(api, tmp_path / "runs")
    assert [e["reason"] for e in meta["stop_events"]] == ["paused_by_user"]
    (event,) = meta["stalls"]
    assert event["cause"] == cause and 0.6 < event["duration"] < 1.6 and event["t"] > 0.2
    states = [r["state"] for r in rows]
    assert "WAITING" in states and "RUNNING" in states[states.index("WAITING"):]


@pytest.mark.parametrize("stopper", ["pause", "estop", "deadman"])
def test_a_stop_during_a_stall_cancels_the_resume(serve: Callable[..., Api], stopper: str) -> None:
    api, car = _open_real(serve)
    stall = Stall(car, "video")
    api.action("start")
    api.wait(lambda s: s["speed"] > 0)
    if stopper == "deadman":
        time.sleep(1.3)  # the browser is gone: 2 s without a heartbeat end inside the stall
    stall.start()
    api.wait(lambda s: s["state"] == "WAITING", timeout=1.0)
    if stopper == "pause":
        assert api.action("pause", client="another-phone")[0] == 200
    elif stopper == "estop":
        assert api.post("/api/estop")[0] == 200
    expected = "ESTOP" if stopper == "estop" else "PAUSED"
    api.wait(lambda s: s["state"] == expected, timeout=2.0)
    car.transport.clear()
    stall.stop()
    with Heart(api):
        time.sleep(0.6)
        assert api.state()["state"] == expected and set(car.packets()) == {NEUTRAL}


def test_start_that_meets_a_beginning_stall_is_refused_cleanly(
    serve: Callable[..., Api], monkeypatch: pytest.MonkeyPatch
) -> None:
    api, car = _open_real(serve)
    live = api.server.manager.current._live
    # The video stops between the check of the session and the one of the state machine.
    monkeypatch.setattr(live, "handle_key", lambda key: True)
    assert api.action("start") == (409, {"ok": False, "error": "no_video"})
    state = api.state()
    assert state["state"] == "PAUSED" and state["reason"] == "ready" and not car.moving()


def test_send_error_becomes_a_fault_and_estop_reports_what_was_sent(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    deliver = car.transport.send
    with Heart(api):
        api.action("start")
        api.wait(lambda s: s["speed"] > 0)
        car.transport.send = _net_down  # type: ignore[method-assign]
        state = api.wait(lambda s: s["state"] == "FAULT")
        assert state["phase"] == "open" and state["link_ok"] is False and state["speed"] == 0
        assert api.post("/api/estop") == (503, {"ok": False, "error": "stop_not_sent"})
        car.transport.clear()
        car.transport.send = deliver  # type: ignore[method-assign]
        api.wait(lambda s: s["link_ok"])
        time.sleep(0.2)
        assert len(car.packets()) >= 2 and set(car.packets()) == {NEUTRAL}
        assert api.post("/api/estop") == (200, {"ok": True})


@pytest.mark.parametrize("stopper", ["pause", "estop"])
def test_start_that_arrives_after_a_stop_is_refused(serve: Callable[..., Api], stopper: str) -> None:
    api, car = _open_real(serve)
    seen = api.state()["epoch"]  # START is pressed now, but the packet is delayed...
    if stopper == "pause":
        assert api.action("pause")[0] == 200  # ...and overtaken by the stop
    else:
        api.post("/api/estop")
        api.wait(lambda s: s["reason"] == "estop")
        assert api.action("rearm")[0] == 200
    for body in ({"action": "start", "epoch": seen}, {"action": "start"}):
        assert api.post("/api/action", body) == (409, {"ok": False, "error": "stale_start"})
    time.sleep(0.2)
    assert api.state()["state"] == "PAUSED" and not car.moving()
    assert api.action("start")[0] == 200


def test_no_session_or_start_once_shutdown_began(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    manager = api.server.manager
    session = manager.current
    assert session is not None
    draining, release = threading.Event(), threading.Event()
    session.publisher.join = lambda timeout: (draining.set(), release.wait(5.0))  # type: ignore[assignment,func-returns-value]
    stopper = threading.Thread(target=manager.shutdown)
    stopper.start()
    assert draining.wait(5.0)
    assert api.post("/api/session", REAL) == (503, {"ok": False, "error": "shutting_down"})
    assert api.action("start")[0] == 409
    with pytest.raises(web_session.SessionError):
        session.submit("start", CLIENT, epoch=session.snapshot()["epoch"])
    release.set()
    stopper.join()
    assert car.packets()[-1] == NEUTRAL and not car.moving()


def test_slow_reconnect_is_shown_as_reconnecting(
    serve: Callable[..., Api], monkeypatch: pytest.MonkeyPatch
) -> None:
    cars: list[FakeCar] = []
    gate = threading.Event()

    def factory(cfg: AppConfig) -> PhysicalCarBackend:
        cars.append(FakeCar())
        if len(cars) > 1:
            gate.wait(5.0)
        return cars[-1](cfg)

    api = serve(real_backend_factory=factory)
    api.post("/api/session", REAL)
    api.wait(lambda s: s["phase"] == "open" and s["fps"] > 0)
    cars[0].capture.release()  # the video ends
    api.wait(lambda s: s["state"] == "FAULT")
    session = api.server.manager.current
    assert session is not None
    session.submit("rearm", CLIENT, timeout=0.2)  # no exception although it is not done yet
    state = api.state()
    assert state["reconnecting"] and state["status"] == "connecting"
    gate.set()
    state = api.wait(lambda s: s["state"] == "PAUSED")
    assert not state["reconnecting"] and not cars[1].moving()


def test_viewers_that_leave_during_a_fault_free_their_slots(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    car.capture.release()
    api.wait(lambda s: s["state"] == "FAULT")
    free = api.server.stream_slots._value
    for _ in range(4):
        with socket.create_connection(("127.0.0.1", api.port)) as viewer:
            viewer.sendall(b"GET /stream/live HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            assert viewer.recv(300)
    deadline = time.monotonic() + 5.0
    while api.server.stream_slots._value < free and time.monotonic() < deadline:
        time.sleep(0.05)
    assert api.server.stream_slots._value == free


def test_gallery_does_not_decode_while_the_real_car_drives(serve: Callable[..., Api], tmp_path: Path) -> None:
    api, _ = _open_real(serve)
    make_synthetic_mp4(tmp_path / "runs" / "live_20261225_023028" / "original.mp4")
    base = "/api/runs/live_20261225_023028"
    with Heart(api):
        api.action("start")
        api.wait(lambda s: s["state"] == "RUNNING")
        assert api.raw("GET", f"{base}/thumb")[0] == 503
        assert api.raw("GET", f"{base}/play?view=original")[0] == 503
        assert len(api.get("/api/runs")[1]["runs"]) == 1  # the list itself still works
        api.action("pause")
    assert api.raw("GET", f"{base}/thumb")[0] == 200


def test_thumbnails_are_decoded_one_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for i in range(4):
        make_synthetic_mp4(tmp_path / f"live_20261225_02302{i}" / "original.mp4")
    active, peak = 0, 0
    lock = threading.Lock()

    def slow_encode(image: Any, max_width: int = 0) -> bytes:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return b"jpeg"

    monkeypatch.setattr(web_gallery, "encode_jpeg", slow_encode)
    gallery = web_gallery.Gallery(tmp_path)
    threads = [threading.Thread(target=gallery.thumbnail, args=(f"live_20261225_02302{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 1


def test_dry_run_is_visible_in_the_state(serve: Callable[..., Api]) -> None:
    api = serve(real_backend_factory=FakeCar(), dry_run=True)
    assert api.post("/api/session", REAL)[1]["state"]["dry_run"] is True


def test_unreachable_car_is_reported_and_a_simulator_can_follow(serve: Callable[..., Api]) -> None:
    def factory(cfg: AppConfig) -> PhysicalCarBackend:
        car = FakeCar()
        car.capture = FakeVideoCapture(opened=False)
        return car(cfg)

    api = serve(real_backend_factory=factory)
    assert api.post("/api/session", REAL)[0] == 201
    state = api.wait(lambda s: s["phase"] == "unreachable")
    assert state["status"] == "disconnected"
    assert api.action("start") == (409, {"ok": False, "error": "not_connected"})
    assert api.post("/api/estop")[0] == 503  # the link is closed: do not pretend a stop was sent
    assert api.post("/api/session", {**SIM, "record": False})[0] == 201


def test_only_the_controller_may_change_a_moving_car_but_anyone_may_pause(serve: Callable[..., Api]) -> None:
    api, _ = _open_real(serve)
    with Heart(api):
        api.action("start")
        assert api.action("faster", client="spectator")[1]["error"] == "not_owner"
        assert api.action("faster")[1]["state"]["cap"] == 55.0
        assert api.post("/api/session", REAL)[1]["error"] == "session_active"
        assert api.action("pause", client="spectator")[0] == 200


def test_shutdown_and_leaving_send_the_stop_burst(serve: Callable[..., Api]) -> None:
    api, car = _open_real(serve)
    api.action("start")
    api.wait(lambda s: s["speed"] > 0)
    assert api.post("/api/session/close")[0] == 200
    assert car.packets()[-10:] == [NEUTRAL] * 10 and car.transport.closed
    assert api.state()["phase"] == "none"


def test_a_drive_whose_page_vanished_is_closed(serve: Callable[..., Api], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_session, "OWNER_GONE_S", 0.8)
    api, car = _open_real(serve)
    page = http.client.HTTPConnection("127.0.0.1", api.port, timeout=10)
    page.request("GET", f"/api/events?client={CLIENT}")
    events = page.getresponse()
    end = time.monotonic() + 1.6  # no heartbeat, as from a hidden tab, but the page is open
    while time.monotonic() < end:
        events.readline()
    assert api.state()["phase"] == "open"
    events.close()
    page.close()  # the browser crashed: nobody asks for the drive to be closed
    api.wait(lambda s: s["phase"] == "none" and car.transport.closed, timeout=6.0)
    assert car.packets()[-10:] == [NEUTRAL] * 10
    assert api.post("/api/session", REAL)[0] == 201  # and the next drive is free to start


def test_a_spectator_does_not_keep_an_abandoned_drive_open(serve: Callable[..., Api], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_session, "OWNER_GONE_S", 0.8)
    api, _ = _open_real(serve)
    with api.server.manager.page_open("spectator"), Heart(api, "spectator"):
        api.wait(lambda s: s["phase"] == "none", timeout=6.0)


def test_closing_an_old_drive_never_ends_its_successor(serve: Callable[..., Api]) -> None:
    api, _ = _open_real(serve)
    manager = api.server.manager
    old = manager.current
    manager.close()
    old.join(5.0)
    assert api.post("/api/session", REAL)[0] == 201
    manager.close(only=old)
    assert manager.current is not None and manager.current is not old


def test_a_second_copy_of_the_program_is_noticed(serve: Callable[..., Api], repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(repo_root / "scripts"))
    import run_web

    api = serve()
    with pytest.raises(OSError, match="already running"):
        run_web.bind("127.0.0.1", api.port, api.server.manager)
    with socket.create_server(("127.0.0.1", 0)) as other:  # some other program: not ours
        port = other.getsockname()[1]
        other.close()
        assert not run_web.already_running(port)


def test_dry_run_backend_never_opens_a_socket(default_config: AppConfig) -> None:
    run_live = load_run_live()
    backend = run_live._make_backend(default_config, True)
    assert isinstance(backend._udp._transport, run_live.NullUdpTransport)


# --------------------------------------------------------------------- simulator over HTTP
SIM = {"mode": "sim", "track": "white_45x130", "direction": "cw", "speed_cap": 100}


@pytest.fixture
def sim_track(repo_root: Path) -> None:
    if not (repo_root / "tracks" / "long_white.jpeg").is_file():
        pytest.skip("track photos are not available")


def test_simulator_drives_streams_and_records(serve: Callable[..., Api], sim_track: None, tmp_path: Path) -> None:
    api = serve()
    assert api.post("/api/session", SIM)[0] == 201
    api.wait(lambda s: s["phase"] == "open" and s["fps"] > 0)
    assert api.state()["state"] == "PAUSED"

    # A viewer that connects and then never reads must not slow the loop down.
    dead = socket.create_connection(("127.0.0.1", api.port))
    dead.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
    dead.sendall(b"GET /stream/live?view=raw HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    conn = http.client.HTTPConnection("127.0.0.1", api.port, timeout=5)
    conn.request("GET", "/stream/live?view=overlay")
    assert b"\xff\xd8" in conn.getresponse().read(4000)
    drawn = http.client.HTTPConnection("127.0.0.1", api.port, timeout=5)
    drawn.request("GET", "/stream/drive")
    stream = drawn.getresponse()
    for lines_sent in (True, False):  # the map lines come once, then only its state
        text, jpeg = struct.unpack(">II", stream.read(8))
        shown = json.loads(stream.read(text))
        assert stream.read(jpeg)[:2] == b"\xff\xd8"
        assert shown["size"] == [640, 360] and shown["lane"] == "TRACKING" and len(shown["center"]) >= 2
        assert ("left" in shown["map"]) is lines_sent and shown["map"]["state"] == "LEARNING"
    drawn.close()

    assert api.action("start")[0] == 200
    with Heart(api):
        before = api.wait(lambda s: s["speed"] > 0)["race"]["elapsed"]
        t0 = time.monotonic()
        time.sleep(2.0)
        state = api.state()
        assert (state["race"]["elapsed"] - before) / (time.monotonic() - t0) == pytest.approx(1.0, abs=0.2)
        assert state["race"]["progress"] > 0.0 and state["recording"]
        api.action("pause")
    conn.close()
    dead.close()
    session = api.server.manager.current
    assert session is not None
    api.post("/api/session/close")
    session.publisher.join(10.0)
    runs = api.get("/api/runs")[1]["runs"]
    assert len(runs) == 1
    assert (runs[0]["kind"], runs[0]["track"], runs[0]["direction"]) == ("sim", "white_45x130", "cw")
    assert runs[0]["laps"] == 0 and runs[0]["has_telemetry"] and set(runs[0]["views"]) == {"overlay", "original"}


def test_race_stops_after_the_limit_and_start_begins_a_new_one(
    serve: Callable[..., Api], sim_track: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(web_session, "RACE_SECONDS", 0.5)
    api = serve()
    api.post("/api/session", {**SIM, "record": False})
    api.wait(lambda s: s["phase"] == "open" and s["fps"] > 0)
    api.action("start")
    state = api.wait(lambda s: s["race"]["finished"])
    assert state["state"] == "PAUSED" and state["reason"] == "finish"
    api.action("start")
    assert api.state()["race"]["elapsed"] < 0.5


# --------------------------------------------------------------------- request checks
def test_cross_origin_and_header_less_posts_are_refused(serve: Callable[..., Api]) -> None:
    api = serve()
    assert api.post("/api/session", REAL, Origin="http://evil.example")[0] == 403
    assert api.post("/api/estop", Host="evil.example", Origin="http://evil.example")[0] == 403
    assert api.post("/api/heartbeat", **{"Content-Type": "text/plain"})[0] == 403
    assert api.raw("POST", "/api/session", b"{}", {"Content-Type": "application/json"})[0] == 403
    assert api.raw("GET", "/api/action")[0] == 404
    assert api.post("/api/estop", Origin=f"http://127.0.0.1:{api.port}")[1]["error"] == "no_session"
    assert api.state()["phase"] == "none"
    assert host_allowed("192.168.1.7:8000") and host_allowed("[::1]:8000") and not host_allowed("evil.example:8000")


@pytest.mark.parametrize(
    "body",
    [
        {"mode": "tank"},
        {"mode": "sim", "track": "../../etc"},
        {"mode": "sim", "track": "white_45x130", "direction": "up"},
        {"mode": "real", "speed_cap": 400},
        {"mode": "real", "speed_cap": "fast"},
    ],
)
def test_bad_session_options_are_rejected(serve: Callable[..., Api], body: dict[str, Any]) -> None:
    api = serve()
    assert api.post("/api/session", body)[0] == 400
    assert api.raw("POST", "/api/session", b"[1]", {"Content-Type": "application/json", "X-RC-Client": CLIENT})[0] == 400
    assert api.action("start") == (409, {"ok": False, "error": "no_session"})


def test_static_pages_hero_fallback_and_traversal(serve: Callable[..., Api], tmp_path: Path) -> None:
    api = serve()
    status, page = api.raw("GET", "/")
    assert status == 200 and b'dir="rtl"' in page
    for name in ("style.css", "app.js", "sound.js"):
        status, data = api.raw("GET", f"/static/{name}")
        assert status == 200 and b"https://" not in data  # must work without internet
    status, picture = api.raw("GET", "/hero")  # comes with the program, so a fresh clone has it too
    assert status == 200 and picture[:4] == b"RIFF" and picture[8:12] == b"WEBP"
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "hero.jpeg").write_bytes(b"\xff\xd8picture")
    assert api.raw("GET", "/hero") == (200, b"\xff\xd8picture")
    (tmp_path / "assets" / "hero.webp").write_bytes(b"RIFFmoving")  # the animated version is preferred
    assert api.raw("GET", "/hero?v=2") == (200, b"RIFFmoving")
    (tmp_path / "secret.mp4").write_bytes(b"x")
    (tmp_path / "runs").mkdir()
    for path in (
        "/static/../server.py", "/static/%2e%2e/server.py", "/static/..%5cserver.py",
        "/api/runs/../telemetry", "/api/runs/%2e%2e/telemetry", "/api/runs/..%5c..%5creference/telemetry",
        "/api/runs/..%2f..%2freference/play", "/api/runs/C:/thumb",
    ):
        assert api.raw("GET", path)[0] == 404, path


# --------------------------------------------------------------------- gallery
def test_gallery_without_runs_folder_and_with_an_empty_one(serve: Callable[..., Api], tmp_path: Path) -> None:
    api = serve()
    assert api.get("/api/runs") == (200, {"runs": []})
    (tmp_path / "runs").mkdir()
    assert api.get("/api/runs") == (200, {"runs": []})


def test_gallery_lists_plays_and_survives_corrupt_files(serve: Callable[..., Api], tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    good = runs / "live_20261225_023028"
    make_synthetic_mp4(good / "original.mp4", num_frames=10)
    shutil.copy(good / "original.mp4", good / "overlay.mp4")
    rows = "".join(f"{i * 0.04:.6f},{i},{50 - i * 5:.3f},{i:.3f}\n" for i in range(10))
    (good / "telemetry.csv").write_text("time,frame,wheel,speed\n" + rows)
    bad = runs / "sim_pink_70x100_ccw_20261224_101010_1"
    bad.mkdir()
    (bad / "original.mp4").write_bytes(b"not a video")
    (bad / "telemetry.csv").write_bytes(b"time,frame\n\0\xff,,\n1,2\nnan,1,50,0\n")
    make_synthetic_mp4(runs / "smoke_test_20261224_172830" / "sample.mp4")
    (runs / "sim_tracks").mkdir()  # previews folder, not a run
    (runs / "web_check_20261225_040000").mkdir()

    api = serve()
    listed = {r["name"]: r for r in api.get("/api/runs")[1]["runs"]}
    assert set(listed) == {good.name, bad.name, "smoke_test_20261224_172830"}
    live = listed[good.name]
    assert (live["kind"], live["date"], live["duration_s"], live["laps"]) == ("real", "2026-12-25T02:30:28", 0.4, None)
    assert (listed[bad.name]["track"], listed[bad.name]["direction"]) == ("pink_70x100", "ccw")
    assert listed[bad.name]["duration_s"] is None and not listed[bad.name]["has_telemetry"]

    data = api.get(f"/api/runs/{good.name}/telemetry")[1]["telemetry"]
    assert data["steer"][:2] == [0.0, -10.0] and data["speed"][-1] == 9.0
    status, body = api.raw("GET", f"/api/runs/{good.name}/play?view=original&speed=4")
    assert status == 200
    times, offset = [], 0
    while offset < len(body):
        picture, size, t = struct.unpack_from(">BIf", body, offset)
        assert picture == 0 and body[offset + 9 : offset + 11] == b"\xff\xd8"
        times.append(t)
        offset += 9 + size
    assert times[0] == 0.0 and times == sorted(times) and len(times) >= 5
    _, still = api.raw("GET", f"/api/runs/{good.name}/play?view=overlay&t=0.2&still=1")
    assert struct.unpack_from(">BIf", still)[2] == pytest.approx(0.2, abs=0.041)

    assert api.raw("GET", f"/api/runs/{good.name}/thumb")[0] == 200
    assert api.raw("GET", f"/api/runs/{bad.name}/thumb")[0] == 404
    assert api.raw("GET", f"/api/runs/{bad.name}/play?view=original")[0] == 404
    assert api.raw("GET", f"/api/runs/{good.name}/play?t=abc")[0] == 400


def test_default_config_prefers_the_newest_proven_version(tmp_path: Path) -> None:
    assert default_config_path(tmp_path).name == "config.tuned.yaml"
    for name in (
        "config.tuned.yaml", "config.live_v1.yaml", "config.live_v2.yaml", "config.live_v3.yaml", "config.live_v6.yaml",
    ):
        (tmp_path / name).write_text("")
        assert default_config_path(tmp_path).name == name


# --------------------------------------------------------------------- surface, diagnostics, stop reasons
def test_surface_is_detected_by_the_car_and_an_old_profile_choice_is_ignored(serve: Callable[..., Api]) -> None:
    api = serve(real_backend_factory=FakeCar())
    assert api.post("/api/session", {**REAL, "profile": "neon"})[0] == 201
    state = api.wait(lambda s: s["phase"] == "open" and s["adv"]["surface"]["road_is_dark"] is not None)
    surface = state["adv"]["surface"]
    assert surface["auto"] is True and surface["road_is_dark"] is False
    assert len(surface["road_rgb"]) == 3 and min(surface["road_rgb"]) > 150  # the white board
    assert 0.0 <= surface["confidence"] <= 1.0
    assert "profile" not in state and "profile" not in state["adv"]


def test_surface_colour_is_rgb_and_may_be_unknown() -> None:
    known = web_session.surface_dict(SurfaceInfo(True, False, (175, 130, 195), 0.9))
    assert known == {"auto": True, "road_is_dark": False, "road_rgb": [195, 130, 175], "confidence": 0.9}
    unknown = web_session.surface_dict(SurfaceInfo(True, None, None, 0.0))
    assert unknown is not None and unknown["road_rgb"] is None and unknown["road_is_dark"] is None


def _recorded_run(api: Api, runs: Path) -> tuple[Path, dict[str, Any], list[dict[str, str]], list[dict[str, str]]]:
    session = api.server.manager.current
    assert session is not None
    api.post("/api/session/close")
    session.publisher.join(10.0)
    (run,) = [p for p in runs.iterdir() if p.name.startswith("live_")]
    with (run / "telemetry.csv").open(newline="") as a, (run / "diagnostics.csv").open(newline="") as b:
        telemetry, diagnostics = csv.DictReader(a), csv.DictReader(b)
        assert tuple(telemetry.fieldnames or ()) == CSV_HEADER == ("time", "frame", "wheel", "speed")
        assert ",".join(diagnostics.fieldnames or ()) == (
            "frame,wall_time,state,lane,confidence,lateral_error,edge_bias,preview_heading,"
            "detect_ms,frame_age_ms,send_failures_total,fps,"
            "grab_ms,convert_ms,queue_ms,perceive_ms,control_ms,send_ms"
        )
        return run, json.loads((run / "run_meta.json").read_text(encoding="utf-8")), list(telemetry), list(diagnostics)


def test_recording_has_aligned_diagnostics_and_says_why_the_car_stopped(
    serve: Callable[..., Api], tmp_path: Path
) -> None:
    car = FakeCar()
    api = serve(real_backend_factory=car, map_mode="show")
    api.post("/api/session", {**REAL, "record": True})
    api.wait(lambda s: s["phase"] == "open" and s["adv"]["surface"]["road_is_dark"] is not None)
    with Heart(api):
        api.action("start")
        api.wait(lambda s: s["race"]["elapsed"] > 0.4)
        api.action("pause")
        time.sleep(0.3)  # some frames are recorded while paused
        api.action("start")
        api.wait(lambda s: s["speed"] > 0)
        api.post("/api/estop")
        api.wait(lambda s: s["reason"] == "estop")  # confirmed by the control thread
        assert api.action("rearm")[0] == 200
        assert api.action("start")[0] == 200
        api.wait(lambda s: s["speed"] > 0)
        car.transport.send = _net_down  # type: ignore[method-assign]
        api.wait(lambda s: s["state"] == "FAULT")
    session = api.server.manager.current
    assert session is not None
    _, meta, telemetry, rows = _recorded_run(api, tmp_path / "runs")
    assert len(rows) > 5 and [r["frame"] for r in rows] == [r["frame"] for r in telemetry]
    walls = [float(r["wall_time"]) for r in rows]
    assert walls[0] == 0.0 and walls == sorted(walls)
    assert {"RUNNING", "PAUSED"} <= {r["state"] for r in rows} and {r["lane"] for r in rows} <= {"TRACKING", "COASTING", "LOST"}
    assert all(float(r["frame_age_ms"]) >= 0 and float(r["detect_ms"]) > 0 for r in rows)
    assert rows[0]["send_failures_total"] == "0"
    assert all(float(r["grab_ms"]) > 0 and float(r["perceive_ms"]) > float(r["send_ms"]) >= 0 for r in rows)
    assert all(r["convert_ms"] == "" for r in rows)  # the fake camera has no separate conversion
    assert meta["profile"] == "auto" and meta["surface"]["road_is_dark"] is False
    assert meta["mapping"]["mode"] == "show" and meta["mapping"]["assist_blocked_by"] == ["no loop closure"]
    assert meta["record_dropped"] == session.publisher._offered - len(rows)
    events = meta["stop_events"]
    assert [e["state"] for e in events] == ["PAUSED", "ESTOP", "FAULT"]
    assert [e["reason"] for e in events[:2]] == ["paused_by_user", "estop"]
    assert events[2]["reason"].startswith("fault: ") and events[2]["reason"] != "fault: unknown"
    assert 0.0 < events[0]["t"] <= events[1]["t"] <= events[2]["t"] <= float(telemetry[-1]["time"]) + 0.2


@pytest.mark.parametrize("cause", ["deadman", "session_closed", "detector bug"])
def test_other_stop_reasons_are_recorded(serve: Callable[..., Api], tmp_path: Path, cause: str) -> None:
    api = serve(real_backend_factory=FakeCar())
    api.post("/api/session", {**REAL, "record": True})
    api.wait(lambda s: s["phase"] == "open" and s["fps"] > 0)
    api.action("start")
    api.wait(lambda s: s["race"]["elapsed"] > 0.2)
    session = api.server.manager.current
    assert session is not None
    if cause == "deadman":
        api.wait(lambda s: s["state"] == "PAUSED", timeout=5.0)
    elif cause == "detector bug":

        def boom(packet: Any) -> None:
            raise RuntimeError(cause)

        session._live.process = boom
        api.wait(lambda s: s["phase"] == "error")
    meta = _recorded_run(api, tmp_path / "runs")[1]
    assert meta["mapping"]["mode"] == "show"  # the map is drawn by default, without steering
    assert len(meta["stop_events"]) == 1 and cause in meta["stop_events"][0]["reason"]


def test_diagnostics_stay_aligned_when_frames_are_dropped(
    serve: Callable[..., Api], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(web_publisher, "MAX_QUEUED_RECORD_FRAMES", 3)
    api = serve(real_backend_factory=FakeCar())
    api.post("/api/session", {**REAL, "record": True})
    api.wait(lambda s: s["phase"] == "open" and s["fps"] > 0)
    session = api.server.manager.current
    assert session is not None
    session.publisher._cfg = replace(session._cfg, recorder=replace(session._cfg.recorder, queue_size=2))
    render = session.publisher._render

    def slow(frame: Any) -> Any:  # the publisher falls behind, then hands over a burst
        if session.publisher._rec_idx % 4 == 0:
            time.sleep(0.25)
        return render(frame)

    session.publisher._render = slow  # type: ignore[method-assign]
    with Heart(api):
        api.action("start")
        api.wait(lambda s: s["adv"]["record_dropped"] >= 5)
    _, meta, telemetry, rows = _recorded_run(api, tmp_path / "runs")
    assert meta["record_dropped"] == session.publisher._offered - len(rows) >= 5
    assert len(rows) >= 3 and [r["frame"] for r in rows] == [r["frame"] for r in telemetry]


# --------------------------------------------------------------------- overhead films
RUN = "live_20261225_023028"


def _film(path: Path, start_s: float, *, above: bool, fps: float = 25.0, seconds: float = 4.0) -> Path:
    """The car starts at start_s. Above: a shaking picture with one small moving spot; else a view from the car."""
    rng = np.random.default_rng(3)
    ground = cv2.resize(rng.integers(60, 200, (24, 40, 3), dtype=np.uint8), (400, 240), interpolation=cv2.INTER_NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    for i in range(round(seconds * fps)):
        moved = max(0.0, i / fps - start_s)
        dx, dy = (round(4 * np.sin(i / 7)), round(3 * np.sin(i / 5))) if above else (round(60 * moved) % 60, 0)
        image = ground[20 + dy : 200 + dy, 15 + dx : 335 + dx].copy()
        if above:
            x, y = round(60 + 50 * moved) - dx, 90 - dy
            cv2.rectangle(image, (x, y), (x + 20, y + 10), (0, 0, 0), -1)
        out.write(image)
    out.release()
    return path


def _upload(api: Api, body: bytes, run: str = RUN, ext: str = "mp4", **headers: str) -> tuple[int, Any]:
    base = {"Content-Type": "application/octet-stream", "X-RC-Client": CLIENT}
    status, data = api.raw("POST", f"/api/runs/{run}/overhead?ext={ext}", body, {**base, **headers})
    return status, json.loads(data)


def _files(folder: Path) -> set[str]:
    return {p.name for p in folder.iterdir()}


def test_overhead_upload_is_saved_listed_and_plays_beside_the_run(serve: Callable[..., Api], tmp_path: Path) -> None:
    run = tmp_path / "runs" / RUN
    _film(run / "original.mp4", 0.4, above=False)
    shutil.copy(run / "original.mp4", run / "overlay.mp4")
    film = _film(tmp_path / "phone.mp4", 1.6, above=True, seconds=5.0).read_bytes()
    api = serve()
    assert api.raw("GET", f"/api/runs/{RUN}/sync")[0] == 404
    assert _upload(api, film, ext="MP4") == (201, {"ok": True, "file": "overhead.mp4"})
    assert (run / "overhead.mp4").read_bytes() == film
    assert _files(run) == {"original.mp4", "overlay.mp4", "overhead.mp4"}
    assert api.get("/api/runs")[1]["runs"][0]["views"] == ["overlay", "original", "overhead"]
    status, found = api.get(f"/api/runs/{RUN}/sync")
    assert status == 200 and found["estimated"] and found["offset"] == pytest.approx(1.2, abs=0.21)

    _, body = api.raw("GET", f"/api/runs/{RUN}/play?view=overlay&t=1&still=1&overhead=1.2")
    picture, size, t = struct.unpack_from(">BIf", body)
    assert picture == 0 and t == pytest.approx(1.0, abs=0.05)
    assert struct.unpack_from(">BIf", body, 9 + size)[0] == 1
    above = cv2.imdecode(np.frombuffer(body[2 * 9 + size :], np.uint8), cv2.IMREAD_GRAYSCALE)
    column = int(np.argmin(above[60:120].mean(axis=0)))  # the spot left at 1.6 s and is watched at 2.2 s
    assert 60 + 50 * 0.6 - 8 <= column <= 60 + 50 * 0.6 + 28
    assert api.raw("GET", f"/api/runs/{RUN}/play?view=overhead&still=1")[0] == 200
    assert api.raw("GET", f"/api/runs/{RUN}/play?overhead=x")[0] == 400


def test_overhead_upload_never_replaces_a_film(serve: Callable[..., Api], tmp_path: Path) -> None:
    run = tmp_path / "runs" / RUN
    film = make_synthetic_mp4(run / "original.mp4").read_bytes()
    (run / "Overhead.MOV").write_bytes(b"mine")
    api = serve()
    assert _upload(api, film) == (409, {"ok": False, "error": "overhead_exists"})
    assert (run / "Overhead.MOV").read_bytes() == b"mine" and _files(run) == {"original.mp4", "Overhead.MOV"}
    temp, target = run / "temp", run / "overhead.mp4"
    (run / "Overhead.MOV").unlink()
    temp.write_bytes(b"new")
    target.write_bytes(b"old")  # appeared while the upload was running
    with pytest.raises(web_gallery.UploadError):
        web_gallery.Gallery._publish_file(temp, target)
    assert target.read_bytes() == b"old"


def test_bad_overhead_uploads_leave_nothing_behind(
    serve: Callable[..., Api], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "runs" / RUN
    film = make_synthetic_mp4(run / "original.mp4").read_bytes()
    api = serve()
    for ext in ("exe", "", "mp4/../../x", "mp4%00", "../mp4"):
        assert _upload(api, film, ext=ext)[1]["error"] == "bad_extension", ext
    for name in ("..", "%2e%2e", "..%5c..%5creference", "C:", "nothing_here"):
        assert _upload(api, film, run=name)[0] == 404, name
    assert _upload(api, film, Origin="http://evil.example") == (403, {"ok": False, "error": "bad_origin"})
    assert _upload(api, film, Host="evil.example")[0] == 403
    assert _upload(api, film, **{"X-RC-Client": ""})[0] == 403
    assert _upload(api, film, **{"Content-Type": "text/plain"})[0] == 403
    # The reason must also arrive when the film is much bigger than what fits in the network buffers.
    assert _upload(api, bytes(20_000_000), **{"X-RC-Client": ""}) == (403, {"ok": False, "error": "bad_client"})
    assert _upload(api, b"not a video" * 999) == (415, {"ok": False, "error": "unreadable_video"})
    assert _upload(api, b"")[1]["error"] == "empty_file"
    head = f"POST /api/runs/{RUN}/overhead?ext=mp4 HTTP/1.1\r\nHost: 127.0.0.1\r\nX-RC-Client: {CLIENT}\r\n"
    head += "Content-Type: application/octet-stream\r\n"
    for extra, code in (
        ("", b"length_required"), ("Transfer-Encoding: chunked\r\n", b"length_required"),
        ("Content-Length: -5\r\n", b"length_required"), (f"Content-Length: {2**31}\r\n", b"file_too_large"),
        (f"Content-Length: {len(film) + 10}\r\n", b"upload_truncated"),
    ):
        with socket.create_connection(("127.0.0.1", api.port), timeout=10) as conn:
            conn.sendall(f"{head}{extra}\r\n".encode() + (film if code == b"upload_truncated" else b""))
            conn.shutdown(socket.SHUT_WR)
            answer = b""
            while part := conn.recv(4096):
                answer += part
        assert code in answer, extra
    monkeypatch.setattr(web_gallery.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 1000})())
    assert _upload(api, film)[0] == 507
    assert _files(run) == {"original.mp4"} and _files(tmp_path / "runs") == {RUN}


def test_only_one_upload_at_a_time_and_a_lost_phone_frees_the_slot(serve: Callable[..., Api], tmp_path: Path) -> None:
    run = tmp_path / "runs" / RUN
    film = make_synthetic_mp4(run / "original.mp4").read_bytes()
    api = serve()
    conn = socket.create_connection(("127.0.0.1", api.port))
    conn.sendall(
        f"POST /api/runs/{RUN}/overhead?ext=mov HTTP/1.1\r\nHost: 127.0.0.1\r\nX-RC-Client: {CLIENT}\r\n"
        f"Content-Type: application/octet-stream\r\nContent-Length: 999999\r\n\r\n".encode() + film[:500]
    )
    deadline = time.monotonic() + 5.0
    while len(_files(run)) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _upload(api, film) == (409, {"ok": False, "error": "upload_busy"})
    conn.close()
    while len(_files(run)) > 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _files(run) == {"original.mp4"}
    assert _upload(api, film)[0] == 201


def test_overhead_upload_is_refused_and_interrupted_by_a_driving_car(serve: Callable[..., Api], tmp_path: Path) -> None:
    api, _ = _open_real(serve)
    run = tmp_path / "runs" / RUN
    film = make_synthetic_mp4(run / "original.mp4").read_bytes()
    pieces = iter([film[:100], film[100:]])

    def read(size: int) -> bytes:
        piece = next(pieces)
        if piece != film[:100]:
            api.action("start")  # between two pieces of the upload
        return piece

    with Heart(api):
        with pytest.raises(web_gallery.GalleryBusy):
            api.server.gallery.attach_overhead(RUN, "mp4", len(film) + 1, read)
        assert api.state()["state"] == "RUNNING"
        assert _upload(api, film) == (503, {"ok": False, "error": "car_is_driving"})
        assert _files(run) == {"original.mp4"}
        api.action("pause")
    assert _upload(api, film)[0] == 201


def test_a_large_upload_is_cut_off_quickly_when_the_car_starts(serve: Callable[..., Api], tmp_path: Path) -> None:
    api, _ = _open_real(serve)
    run = tmp_path / "runs" / RUN
    make_synthetic_mp4(run / "original.mp4")
    conn = socket.create_connection(("127.0.0.1", api.port), timeout=5.0)
    conn.sendall(
        f"POST /api/runs/{RUN}/overhead?ext=mp4 HTTP/1.1\r\nHost: 127.0.0.1\r\nX-RC-Client: {CLIENT}\r\n"
        f"Content-Type: application/octet-stream\r\nContent-Length: {10**9}\r\n\r\n".encode()
    )
    cut: list[float] = []

    def phone() -> None:
        try:
            while True:
                conn.sendall(b"x" * 100_000)
                time.sleep(0.01)
        except OSError:
            cut.append(time.monotonic())

    sender = threading.Thread(target=phone, daemon=True)
    sender.start()
    with Heart(api):
        assert api.action("start")[0] == 200
        started = time.monotonic()
        sender.join(4.0)
        assert cut and cut[0] - started < 3.0  # the upload must not compete with the car for the Wi-Fi
    conn.close()
    assert _files(run) == {"original.mp4"}


def test_sync_that_ran_out_of_time_is_tried_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / RUN
    _film(run / "original.mp4", 0.4, above=False)
    _film(run / "overhead.mp4", 1.6, above=True)
    gallery = web_gallery.Gallery(tmp_path)
    with monkeypatch.context() as slow:
        slow.setattr(web_sync, "TIME_BUDGET_S", 0.0)
        assert gallery.sync_offset(RUN) == {"offset": 0.0, "estimated": False}
    found = gallery.sync_offset(RUN)
    assert found is not None and found["estimated"] and found["offset"] == pytest.approx(1.2, abs=0.21)


def test_seeking_past_the_end_of_the_film_shows_its_last_picture(tmp_path: Path) -> None:
    run = tmp_path / RUN
    make_synthetic_mp4(run / "original.mp4", num_frames=50)
    make_synthetic_mp4(run / "overhead.mp4", num_frames=10)
    frames = web_gallery.Gallery(tmp_path).play(RUN, "original", 1.5, 1.0, True, 0.0)
    assert frames is not None
    assert [web_gallery.FRAME_HEADER.unpack_from(chunk)[0] for chunk in frames] == [0, 1]


def test_run_with_only_an_overhead_film_or_a_broken_one(serve: Callable[..., Api], tmp_path: Path) -> None:
    alone, broken = tmp_path / "runs" / RUN, tmp_path / "runs" / "live_20261225_030000"
    make_synthetic_mp4(tmp_path / "x.mp4")
    alone.mkdir(parents=True)
    shutil.move(tmp_path / "x.mp4", alone / "overhead.mp4")
    make_synthetic_mp4(broken / "original.mp4")
    (broken / "overhead.webm").write_bytes(b"not a video")
    api = serve()
    assert {r["name"]: r["views"] for r in api.get("/api/runs")[1]["runs"]} == {
        alone.name: ["overhead"], broken.name: ["original", "overhead"],
    }
    assert api.raw("GET", f"/api/runs/{alone.name}/thumb")[0] == 200
    assert api.raw("GET", f"/api/runs/{alone.name}/play?view=overhead&still=1")[0] == 200
    assert api.get(f"/api/runs/{alone.name}/telemetry")[0] == 200
    assert api.raw("GET", f"/api/runs/{alone.name}/sync")[0] == 404
    assert api.get(f"/api/runs/{broken.name}/sync") == (200, {"offset": 0.0, "estimated": False})
    status, body = api.raw("GET", f"/api/runs/{broken.name}/play?view=original&speed=4&overhead=0")
    assert status == 200 and body[9:11] == b"\xff\xd8"


def test_replay_releases_both_decoders_when_the_browser_leaves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / RUN
    make_synthetic_mp4(run / "original.mp4", num_frames=50)
    make_synthetic_mp4(run / "overhead.mp4", num_frames=50)
    opened: list[Any] = []

    def capture(name: str) -> Any:
        opened.append(cv2_capture(name))
        return opened[-1]

    cv2_capture = cv2.VideoCapture
    monkeypatch.setattr(web_gallery.cv2, "VideoCapture", capture)
    frames = web_gallery.Gallery(tmp_path).play(RUN, "original", 0.0, 1.0, False, 0.0)
    assert frames is not None
    next(frames), next(frames)
    frames.close()  # type: ignore[attr-defined]
    assert len(opened) == 2 and not any(c.isOpened() for c in opened)


def test_start_of_motion_ignores_a_still_scene_and_falls_back_to_telemetry(tmp_path: Path) -> None:
    still = _film(tmp_path / "still.mp4", 99.0, above=True)
    assert web_sync.overhead_start(still) is None
    frozen = _film(tmp_path / "frozen.mp4", 99.0, above=False)
    times = [i / 25 for i in range(100)]
    assert web_sync.onboard_start(frozen, times, [0.0] * 50 + [40.0] * 50) == pytest.approx(2.0)
    assert web_sync.onboard_start(frozen, times, [0.0] * 100) is None
