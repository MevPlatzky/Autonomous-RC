"""HTTP, gallery and safety tests for the web cockpit (no car, no window, loopback only)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
import http.client
import json
from pathlib import Path
import shutil
import socket
import struct
import threading
import time
from typing import Any

import pytest

from autonomous_rc.backends.physical import PhysicalCarBackend
from autonomous_rc.config import AppConfig
from autonomous_rc.hardware.protocol import UdpCommandClient
from autonomous_rc.hardware.rtsp_reader import LatestFrameGrabber
from autonomous_rc.web import gallery as web_gallery, session as web_session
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
        manager = SessionManager(repo_root / "config.tuned.yaml", **kwargs)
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


REAL = {"mode": "real", "profile": "white_board_black_dash", "speed_cap": 50, "record": False}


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
        assert status == 409 and body["error"] in ("estop", "rearm_first")  # before / after the loop confirms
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
    assert {c["name"]: c["experimental"] for c in info["configs"]} == {
        "config.night.yaml": False, "config.night_fast.yaml": True, "config.tuned.yaml": False,
    }
    for bad in ("../config.night.yaml", "C:/x.yaml", "config.yaml", 7, ["config.night.yaml"]):
        assert api.post("/api/session", {**REAL, "config": bad}) == (400, {"ok": False, "error": "bad_config"})
    assert api.post("/api/session", {**REAL, "config": "config.night.yaml"})[0] == 201
    assert api.state()["adv"]["config"] == "config.night.yaml"
    assert api.post("/api/session", {**REAL, "config": "config.tuned.yaml"})[0] == 409  # never under a live session


def _net_down(payload: bytes, address: tuple[str, int]) -> None:
    raise OSError(10051, "network unreachable")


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


def test_dry_run_backend_never_opens_a_socket(default_config: AppConfig) -> None:
    run_live = load_run_live()
    backend = run_live._make_backend(default_config, True)
    assert isinstance(backend._udp._transport, run_live.NullUdpTransport)


# --------------------------------------------------------------------- simulator over HTTP
SIM = {"mode": "sim", "track": "white_45x130", "direction": "cw", "speed_cap": 100}


@pytest.fixture
def sim_track(repo_root: Path) -> None:
    if not (repo_root / "reference" / "images" / "8.jpeg").is_file():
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
        {"mode": "real", "profile": "neon"},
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
    assert api.raw("GET", "/hero")[0] == 404  # the page then shows its gradient
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "hero.jpeg").write_bytes(b"\xff\xd8picture")
    assert api.raw("GET", "/hero") == (200, b"\xff\xd8picture")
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
        size, t = struct.unpack_from(">If", body, offset)
        assert body[offset + 8 : offset + 10] == b"\xff\xd8"
        times.append(t)
        offset += 8 + size
    assert times[0] == 0.0 and times == sorted(times) and len(times) >= 5
    _, still = api.raw("GET", f"/api/runs/{good.name}/play?view=overlay&t=0.2&still=1")
    assert struct.unpack_from(">If", still)[1] == pytest.approx(0.2, abs=0.041)

    assert api.raw("GET", f"/api/runs/{good.name}/thumb")[0] == 200
    assert api.raw("GET", f"/api/runs/{bad.name}/thumb")[0] == 404
    assert api.raw("GET", f"/api/runs/{bad.name}/play?view=original")[0] == 404
    assert api.raw("GET", f"/api/runs/{good.name}/play?t=abc")[0] == 400


def test_default_config_prefers_night_then_tuned(tmp_path: Path) -> None:
    assert default_config_path(tmp_path).name == "config.tuned.yaml"
    (tmp_path / "config.night.yaml").write_text("")
    assert default_config_path(tmp_path).name == "config.night.yaml"
