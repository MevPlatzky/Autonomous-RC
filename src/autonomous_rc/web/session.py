"""One driving session: a control thread around scripts/run_live.py's LiveSession state machine.

Threads
-------
control thread : read -> detect -> PID -> send_command -> publish. The only owner of LiveSession.
HTTP threads   : submit() small requests, beat() heartbeats, estop(). estop() is never queued: it
                 stops the backend directly and the control thread only mirrors the state afterwards.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import importlib.util
import logging
from pathlib import Path
import sys
import threading
import time
from types import ModuleType
from typing import Any

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.core.types import ControlCommand, FramePacket
from autonomous_rc.mapping import MAP_MODES, MapLog, live_mapper, with_map_shown
from autonomous_rc.perception.lane_detector import AUTO_PROFILE, LaneDetector
from autonomous_rc.perception.types import LaneEstimate, SurfaceInfo, TrackingStatus
from autonomous_rc.simulation import build_track, list_available_tracks
from autonomous_rc.web.publisher import TIMING_KEYS, Diagnostics, ViewFrame, ViewPublisher
from autonomous_rc.web.sim_live import SimulatorLiveBackend

LOG = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs"
RACE_SECONDS = 60.0
REAL_DEADMAN_S = 2.0
SIM_DEADMAN_S = 10.0  # no safety role: only stops a forgotten simulation from burning CPU
OWNER_GONE_S = 20.0  # no sign of the driving page for this long: it was closed or lost, so the drive ends
RECORD_TAIL_S = 1.5  # keep filming briefly after a stop, to see why the lane was lost
MAX_STOP_EVENTS = 50
MIN_LAP_S = 4.0  # the LAP button and the camera may both report one lap; no car here is that fast
ACTIVE = ("RUNNING", "WAITING")  # WAITING: a stalled drive that goes on by itself, so the car may move any moment
# Offered in the UI, newest first. True marks a config that has not been proven on the real car: never the
# default. Replaced versions stay on disk for looking at old runs, but offering them only invites mistakes.
CONFIG_CHOICES = {
    "config.live_v8.yaml": True,  # one setting for every board: v7 that slows down by itself in hairpins
    "config.live_v7.yaml": True,  # v6 with faster turns and straights, and a detector that keeps up with them
    "config.live_v6.yaml": False,  # calmer steering, looks farther ahead, faster everywhere
    "config.live_v5.yaml": True,  # v3 with later turn-in
    "config.live_v3.yaml": False,
}
DEFAULT_CONFIGS = (  # the first that exists
    "config.live_v6.yaml",
    "config.live_v3.yaml",
    "config.live_v2.yaml",
    "config.live_v1.yaml",
    "config.tuned.yaml",
)
ACTIONS = ("start", "pause", "rearm", "faster", "slower", "lap", "new_race", "map_on", "map_off")
_KEY = {"rearm": ord("e"), "faster": ord("+"), "slower": ord("-")}


class SessionError(Exception):
    """Request refused. The code is translated to Hebrew by the UI."""

    def __init__(self, code: str, status: int = 409) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


def load_run_live() -> ModuleType:
    """Import scripts/run_live.py so the browser and the CLI share one set of safety rules."""
    name = "autonomous_rc_run_live"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "run_live.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def default_config_path(root: Path = CONFIG_DIR) -> Path:
    """The first file of DEFAULT_CONFIGS that exists."""
    return next((root / n for n in DEFAULT_CONFIGS if (root / n).is_file()), root / DEFAULT_CONFIGS[-1])


def surface_dict(surface: SurfaceInfo | None) -> dict[str, Any] | None:
    """What the detector believes it drives on, for the browser and run_meta.json."""
    if surface is None:
        return None
    b, g, r = surface.road_bgr or (0, 0, 0)
    return {
        "auto": surface.auto,
        "road_is_dark": surface.road_is_dark,
        "road_rgb": [int(r), int(g), int(b)] if surface.road_bgr is not None else None,
        "confidence": round(float(surface.confidence), 2),
    }


@dataclass(frozen=True)
class SessionOptions:
    """What the user chose before a drive."""

    mode: str  # "sim" | "real"
    track: str = ""
    direction: str = "cw"
    speed_cap: float = 35.0
    auto_stop: bool = True
    record: bool = True
    pause_on_lost: bool = True


@dataclass
class _Request:
    action: str
    client: str
    epoch: int | None = None
    done: threading.Event = field(default_factory=threading.Event)
    taken: bool = False  # the control thread began applying it (guarded by DriveSession._lock)
    error: str | None = None


@dataclass
class _Race:
    active: bool = False
    finished: bool = False
    elapsed: float = 0.0
    lap_started: float = 0.0
    laps: int = 0
    lap_times: list[float] = field(default_factory=list)
    lap_sources: set[str] = field(default_factory=set)
    last_source: str = ""
    passes_seen: int = 0  # laps already taken from the track map
    progress: float = 0.0
    off_track: int = 0
    shortcuts: int = 0
    recorded_s: float = 0.0
    tail_s: float = 0.0
    stop_events: list[dict[str, Any]] = field(default_factory=list)  # why the car stopped, for run_meta.json
    # Short video / link stalls. duration: seconds in WAITING (the silence began about stall_hold_s earlier).
    stalls: list[dict[str, Any]] = field(default_factory=list)
    map_log: MapLog = field(default_factory=MapLog)


class DriveSession:
    """Runs LiveSession in its own thread and exposes thread-safe requests and snapshots."""

    def __init__(
        self,
        options: SessionOptions,
        cfg: AppConfig,
        build_live: Callable[[], Any],
        *,
        owner: str,
        runs_dir: Path,
        config_name: str = "",
        deadman_s: float | None = None,
        dry_run: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.options = options
        self.owner = owner
        self._cfg = cfg
        self._build_live = build_live
        self._config_name = config_name
        self._dry_run = dry_run
        self._deadman_s = deadman_s if deadman_s is not None else (
            REAL_DEADMAN_S if options.mode == "real" else SIM_DEADMAN_S
        )
        self._clock = clock
        self._lock = threading.Lock()  # guards _requests and _epoch
        self._requests: deque[_Request] = deque()
        # Bumped by every stop. START must quote the current value, so a START that was delayed on
        # the network and arrives after a PAUSE can never move the car.
        self._epoch = 0
        self._was_active = False
        self._stall: tuple[float, float, str] | None = None  # the open one: clock, recording time, cause
        self._reconnecting = False
        self._stop = threading.Event()
        self._estop = threading.Event()
        self._beat = clock()
        self._live: Any = None
        self._phase = "connecting"
        self._error: str | None = None
        self._reason = "ready"
        self._race = _Race()
        self._fps = 0.0
        self._last_step = float("-inf")
        self._detect_ms = 0.0
        self._age_ms: float | None = None  # picture age when its command had been sent
        self._lane: LaneEstimate | None = None
        self._command = ControlCommand.stop()
        self._seq = 0
        self.publisher = ViewPublisher(cfg, runs_dir)
        self._snapshot = self._build_snapshot()
        self._thread = threading.Thread(target=self._run, name="drive-control", daemon=True)

    # ------------------------------------------------------------------ any thread
    def start_thread(self) -> None:
        self._thread.start()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def last_beat(self) -> float:
        return self._beat

    def snapshot(self) -> dict[str, Any]:
        snap = self._snapshot
        if self._estop.is_set() and snap["phase"] == "open":  # show it before the control thread confirms
            snap = {**snap, "status": "estop", "state": "ESTOP", "speed": 0.0}
        return snap

    def beat(self, client: str) -> bool:
        """Heartbeat. Only the controlling browser keeps the car alive."""
        if client != self.owner:
            return False
        self._beat = self._clock()
        return True

    def estop(self) -> bool:
        """Stop now, from any thread and any state, without waiting for the control loop.

        Returns whether the stop packets left this computer (UDP cannot confirm that they arrived).
        """
        self._estop.set()
        with self._lock:
            self._epoch += 1
            pending = list(self._requests)
            self._requests.clear()
        for req in pending:
            req.error = "estop"
            req.done.set()
        live = self._live
        if live is None:
            return False
        backend = live.backend
        try:
            backend.emergency_stop()
        except Exception:
            LOG.exception("emergency stop failed")
            return False
        return bool(getattr(backend, "link_ok", True))

    def submit(self, action: str, client: str, timeout: float = 2.0, *, epoch: int | None = None) -> None:
        if action not in ACTIONS:
            raise SessionError("bad_action", 400)
        snap = self.snapshot()
        if snap["phase"] != "open":
            raise SessionError("not_connected")
        # Anyone may stop the car; only the controlling browser may do more while it is moving.
        if action != "pause" and snap["state"] in ACTIVE and client != self.owner:
            raise SessionError("not_owner")
        req = _Request(action, client, epoch)
        with self._lock:
            if self._stop.is_set():
                raise SessionError("not_connected")
            if self._estop.is_set():
                raise SessionError("estop")
            if action == "pause":
                self._epoch += 1  # before queueing: it already outdates any START still on its way
            elif action == "start" and epoch != self._epoch:
                raise SessionError("stale_start")
            self._requests.append(req)
        if not req.done.wait(timeout):
            with self._lock:
                if not req.taken:
                    req.error = "expired"  # the control thread skips it, so a late START can never fire
            if req.taken and action == "rearm":
                return  # still reconnecting: the snapshot says so, and later how it ended
            raise SessionError("busy", 503)
        if req.error is not None:
            raise SessionError(req.error)

    def close(self, wait_s: float = 1.5) -> None:
        self._stop.set()
        self._thread.join(wait_s)

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)

    # ------------------------------------------------------------------ control thread
    def _run(self) -> None:
        if sys.platform == "win32":  # HIGHEST for this thread (-2 = itself): go before recording and streaming
            ctypes.windll.kernel32.SetThreadPriority(ctypes.c_void_p(-2), 2)
        live: Any = None
        final = "closed"
        try:
            live = self._build_live()
            self._live = live
            if not self._stop.is_set():
                live.open()
                self._phase = "open"
                self._loop(live)
        except Exception as exc:
            if isinstance(exc, ConnectionError) and self._phase == "connecting":
                final, self._error = "unreachable", str(exc)
            else:
                LOG.exception("control loop failed")
                final, self._error = "error", f"{type(exc).__name__}: {exc}"
                self._hold_stopped(live)
        finally:
            if live is not None:
                try:
                    live.close()  # stop burst before anything else
                except Exception:
                    LOG.exception("closing the backend failed")
            self._phase = final
            self._command = ControlCommand.stop()
            self._refresh()  # notes the stop before the recording ends
            self._finish_recording()
            self.publisher.close()
            self._refresh()

    def _hold_stopped(self, live: Any) -> None:
        """After a crash keep the link open: the backend repeats neutral and ESTOP still works."""
        self._phase = "error"
        self._command = ControlCommand.stop()
        self._refresh()
        if live is None:
            return
        live.backend.emergency_stop()
        while not self._stop.wait(0.2):
            self._refresh()

    def _loop(self, live: Any) -> None:
        last_backend, last_idx, last_ts = live.backend, -1, None
        while not self._stop.is_set():
            self._serve_requests(live)
            self._mirror_estop(live)
            if live.backend is not last_backend:  # reconnected: frame numbering restarted
                last_backend, last_idx, last_ts = live.backend, -1, None

            if live.state.value in ACTIVE and self._clock() - self._beat > self._deadman_s:
                live.handle_key(ord(" "))
                self._reason = "deadman"

            if live.poll_fault():
                self._reason = "fault"
                self._command = ControlCommand.stop()
                self._refresh()
                time.sleep(0.02)
                continue
            packet = live.backend.wait_for_new_frame(last_idx, timeout_s=0.02)
            self._mirror_estop(live)
            if packet is None:
                self._refresh()
                continue
            last_idx = packet.frame_idx
            running = live.state.value == "RUNNING"  # the race clock stands still while WAITING
            active = live.state.value in ACTIVE

            t0 = time.perf_counter()
            lane, command = live.process(packet)  # detect -> PID -> send_command
            self._detect_ms = (time.perf_counter() - t0) * 1000.0
            self._age_ms = live.backend.frame_age_ms()

            dt = 0.0 if last_ts is None else max(0.0, min(0.5, packet.timestamp - last_ts))
            last_ts = packet.timestamp
            self._measure_fps()
            self._lane, self._command = lane, command
            if running and live.state.value == "PAUSED":
                self._reason = "lost"
            elif self._reason == "lost" and lane.status == TrackingStatus.TRACKING:
                self._reason = "lost_found"
            self._advance_race(live, running, dt, packet.timestamp)
            self._publish(live, packet, lane, command, active, dt)
            self._refresh()

    def _measure_fps(self) -> None:
        """Wall-clock loop rate (simulated timestamps would always look perfect)."""
        now = self._clock()
        gap, self._last_step = now - self._last_step, now
        if 0.0 < gap < 1.0:
            self._fps = 1.0 / gap if self._fps == 0.0 else 1.0 / (0.95 / self._fps + 0.05 * gap)

    def _mirror_estop(self, live: Any) -> None:
        if not self._estop.is_set():
            return
        if live.state.value != "FAULT":
            if getattr(live.backend, "is_estopped", False):
                live.state = type(live.state)("ESTOP")
            else:
                live.handle_key(ord("x"))
            self._reason = "estop"
        self._command = ControlCommand.stop()
        self._refresh()
        self._estop.clear()  # only now: until the snapshot says ESTOP, this flag is what tells the browsers

    def _serve_requests(self, live: Any) -> None:
        while True:
            with self._lock:
                if not self._requests:
                    return
                req = self._requests.popleft()
                req.taken = req.error is None
            if req.taken:
                try:
                    req.error = self._apply(live, req)
                except Exception as exc:
                    req.error = "failed"
                    LOG.exception("request %s failed: %s", req.action, exc)
                    raise
                finally:
                    self._refresh()
                    req.done.set()

    def _apply(self, live: Any, req: _Request) -> str | None:
        state = live.state.value
        if req.action == "start":
            if state in ACTIVE:
                return None
            if state != "PAUSED":
                return "rearm_first"
            if getattr(live.backend, "stall_cause", None):
                return "no_video"
            with self._lock:
                if req.epoch != self._epoch:
                    return "stale_start"
            if self._race.finished:
                self._reset_race(live)
            self.owner = req.client
            self._beat = self._clock()
            live.handle_key(ord(" "))
            if live.state.value != "RUNNING":  # the video stopped just now
                return "no_video"
            self._reason = "running"
            self._race.passes_seen = 0
            if self.options.mode == "real" and live.track_map is not None:
                self._race.lap_started = self._race.elapsed  # the camera counts from the place of this START
            if not self._race.active:
                self._race.active = True
                self._start_recording(live)
        elif req.action == "pause":
            if state in ACTIVE:
                live.handle_key(ord(" "))
                self._reason = "ready"
        elif req.action == "rearm":
            if state not in ("ESTOP", "FAULT"):
                return None
            self._reconnecting = state == "FAULT"
            self._refresh()
            try:
                live.handle_key(_KEY["rearm"])
            finally:
                self._reconnecting = False
            if live.state.value != "PAUSED":
                return "rearm_failed"
            self._reason = "ready"
            if state == "FAULT" and self.options.mode == "sim":
                self._reset_race(live, restart=False)  # a new backend is already on the start line
        elif req.action == "new_race":
            if state != "PAUSED":
                return "stop_first"
            self._reset_race(live)
            self._reason = "ready"
        elif req.action == "lap":
            if self.options.mode != "real" or state != "RUNNING":
                return "lap_unavailable"
            race = self._race
            if race.last_source != "camera" or race.elapsed - race.lap_started >= MIN_LAP_S:
                self._complete_lap("manual", race.elapsed)
        elif req.action == "map_off":
            live.set_mapper(None)
        elif req.action == "map_on":
            if live.track_map is None:
                live.set_mapper(live_mapper(with_map_shown(self._cfg)))
        else:
            live.handle_key(_KEY[req.action])
        return None

    # --- race clock, laps, recording (display only: nothing here feeds the pipeline)
    def _reset_race(self, live: Any, *, restart: bool = True) -> None:
        self._finish_recording()
        self._race = _Race()
        if restart and hasattr(live.backend, "restart"):
            live.backend.restart()

    def _complete_lap(self, source: str, at: float) -> None:
        race = self._race
        race.laps += 1
        race.lap_sources.add(source)
        race.last_source = source
        race.lap_times.append(round(at - race.lap_started, 2))
        race.lap_started = at

    def _take_camera_laps(self, live: Any, now: float) -> None:
        """Real car: laps come from the pictures, a moment after they ended. `now` is on the picture clock."""
        race = self._race
        passes = (live.track_map or {}).get("passes", ())
        for when in passes[race.passes_seen :]:
            at = race.elapsed - (now - when)
            if at - race.lap_started >= MIN_LAP_S:
                self._complete_lap("camera", at)
        race.passes_seen = len(passes)

    def _lap_source(self) -> str:
        if self.options.mode == "sim":
            return "simulator"
        return "+".join(sorted(self._race.lap_sources)) or "camera"

    def _advance_race(self, live: Any, running: bool, dt: float, now: float) -> None:
        race = self._race
        if not running:
            return
        race.elapsed += dt
        truth_fn = getattr(live.backend, "ground_truth", None)
        if truth_fn is not None:
            truth = truth_fn()
            while race.laps < truth.laps:
                self._complete_lap("simulator", race.elapsed)
            race.progress = max(0.0, truth.progress_laps - truth.laps)
            race.off_track, race.shortcuts = truth.off_track_count, truth.shortcut_events
        else:
            self._take_camera_laps(live, now)
        if self.options.auto_stop and race.elapsed >= RACE_SECONDS and live.state.value == "RUNNING":
            live.handle_key(ord(" "))
            race.finished = True
            self._reason = "finish"

    def _run_name(self) -> str:
        o = self.options
        return f"sim_{o.track}_{o.direction}" if o.mode == "sim" else "live"

    def _start_recording(self, live: Any) -> None:
        if self.options.record:
            self.publisher.begin_recording(self._run_name(), live.backend.get_metadata())

    def _publish(
        self, live: Any, packet: FramePacket, lane: LaneEstimate, command: ControlCommand, active: bool, dt: float
    ) -> None:
        race = self._race
        record_time = None
        if race.active and self.options.record:
            race.tail_s = 0.0 if active else race.tail_s + dt
            if race.tail_s <= RECORD_TAIL_S:
                record_time = race.recorded_s
                race.recorded_s += max(dt, 1e-3)
            elif race.finished:
                self._finish_recording()
        diag = None
        if record_time is not None:
            race.map_log.note(live.map_report, record_time)
            backend = live.backend
            diag = Diagnostics(
                wall_time=self._last_step,
                state=live.state.value,
                detect_ms=self._detect_ms,
                frame_age_ms=self._age_ms,
                send_failures_total=getattr(backend, "send_failures_total", None),
                timing=live.timing,
            )
        self.publisher.publish(ViewFrame(packet, lane, command, self._fps, record_time, diag, live.track_map))

    def _finish_recording(self) -> None:
        race = self._race
        if not race.active:
            return
        race.active = False
        o = self.options
        self.publisher.end_recording(
            {
                "mode": o.mode,
                "track": o.track if o.mode == "sim" else None,
                "direction": o.direction,
                "profile": AUTO_PROFILE,
                "surface": self._surface(),
                "config": self._config_name,
                "drive_seconds": round(race.elapsed, 2),
                "laps": race.laps if o.mode == "sim" or race.laps else None,
                "lap_source": self._lap_source(),
                "lap_times": race.lap_times,
                "off_track": race.off_track if o.mode == "sim" else None,
                "shortcuts": race.shortcuts if o.mode == "sim" else None,
                "stop_events": race.stop_events,
                "stalls": race.stalls,
                "mapping": race.map_log.report,
            }
        )

    def _note_stop(self) -> None:
        """Remember when and why the drive ended. t is on the clock of telemetry.csv."""
        live, race = self._live, self._race
        state = live.state.value if self._phase == "open" else self._phase.upper()
        if self._phase == "error":
            reason = self._error or "error"
        elif self._phase != "open":
            reason = "session_closed"
        elif state == "FAULT":
            reason = f"fault: {getattr(live.backend, 'fault_reason', None) or 'unknown'}"
        else:
            reason = "paused_by_user" if self._reason == "ready" else self._reason
        if len(race.stop_events) < MAX_STOP_EVENTS:
            race.stop_events.append({"t": round(race.recorded_s, 2), "state": state, "reason": reason})

    def _note_stall(self, waiting: bool) -> None:
        """Log each stall for run_meta.json when it ends."""
        if waiting and self._stall is None:
            self._stall = (self._clock(), self._race.recorded_s, self._live.stall_cause)
            self._command = ControlCommand.stop()  # what the car gets now, although no new picture says so
        elif not waiting and self._stall is not None:
            (started, t, cause), self._stall = self._stall, None
            if len(self._race.stalls) < MAX_STOP_EVENTS:
                duration = round(self._clock() - started, 2)
                self._race.stalls.append({"t": round(t, 2), "duration": duration, "cause": cause})

    # --- snapshot
    def _status(self, state: str) -> str:
        if self._reconnecting:
            return "connecting"
        if self._phase != "open":
            return {"connecting": "connecting"}.get(self._phase, "disconnected")
        if state == "ESTOP":
            return "estop"
        if state == "FAULT":
            return "disconnected"
        if state == "WAITING" or getattr(getattr(self._live, "backend", None), "stall_cause", None):
            return "waiting"
        if state == "PAUSED":
            return "lost" if self._reason == "lost" else "ready"
        if getattr(getattr(self._live, "_controller", None), "holding_turn", False) is True:
            return "holding"
        if self._lane is not None and self._lane.status == TrackingStatus.LOST:
            return "lost"
        return "tracking"

    def _refresh(self) -> None:
        state = self._live.state.value if self._live is not None and self._phase == "open" else ""
        self._note_stall(state == "WAITING")
        active = state in ACTIVE
        if self._was_active and not active:
            with self._lock:
                self._epoch += 1
            self._note_stop()
        self._was_active = active
        self._snapshot = self._build_snapshot()

    def _surface(self) -> dict[str, Any] | None:
        return surface_dict(getattr(getattr(self._live, "_detector", None), "surface", None))

    def _timing(self) -> dict[str, float | None]:
        timing = getattr(self._live, "timing", {})
        return {k: round(timing[k], 2) if timing.get(k) is not None else None for k in TIMING_KEYS}

    def _build_snapshot(self) -> dict[str, Any]:
        self._seq += 1
        live, race, o, lane, cmd = self._live, self._race, self.options, self._lane, self._command
        state = live.state.value if live is not None else "PAUSED"
        backend = live.backend if live is not None else None
        adv: dict[str, Any] = {
            "config": self._config_name,
            "map": getattr(live, "track_map", None) is not None,
            "surface": self._surface(),
            "detect_ms": round(self._detect_ms, 1),
            "timing": self._timing(),
            "kp": self._cfg.control.kp,
            "ki": self._cfg.control.ki,
            "kd": self._cfg.control.kd,
            "message": getattr(live, "message", ""),
            "record_dropped": self.publisher.dropped,
            "record_error": self.publisher.recording_error,
        }
        if hasattr(backend, "send_failures_total"):
            adv["send_failures"] = [backend.send_failures, backend.send_failures_total]
        if backend is not None and self._phase == "open":
            age = backend.frame_age_ms()
            adv["frame_age_ms"] = round(min(age, 99999.0), 0)
            raw = getattr(backend, "last_raw_command", None)
            if raw is not None:
                adv["bytes"] = [raw.steering, raw.throttle]
            if hasattr(backend, "get_battery_status"):
                adv["battery"] = backend.get_battery_status().value
        if lane is not None:
            adv.update(
                lane=lane.status.value,
                lateral_error=round(lane.lateral_error, 3),
                curvature=round(lane.curvature, 3),
                confidence=round(lane.confidence, 2),
                preview_turn=round(lane.preview_turn, 2),
                edge_bias=round(lane.edge_bias, 3),
            )
        sim = o.mode == "sim"
        return {
            "seq": self._seq,
            "phase": self._phase,
            "state": state,
            "status": self._status(state),
            "reason": self._reason,
            "epoch": self._epoch,
            "reconnecting": self._reconnecting,
            "dry_run": self._dry_run,
            "link_ok": bool(getattr(backend, "link_ok", True)),
            "error": self._error if self._phase != "open" else getattr(backend, "fault_reason", None),
            "mode": o.mode,
            "track": o.track,
            "direction": o.direction,
            "owner": self.owner,
            "wheel": round(cmd.wheel, 1),
            "steer": round((cmd.wheel - 50.0) * 2.0, 1),
            "speed": round(cmd.speed, 1),
            "cap": live.speed_cap if live is not None else o.speed_cap,
            "fps": round(self._fps, 1),
            "recording": self.publisher.recording,
            "race": {
                "elapsed": round(race.elapsed, 2),
                "limit": RACE_SECONDS,
                "auto_stop": o.auto_stop,
                "finished": race.finished,
                "laps": race.laps,
                "lap_times": list(race.lap_times),
                "lap_elapsed": round(race.elapsed - race.lap_started, 2),
                "lap_source": self._lap_source(),
                "progress": round(race.progress, 3) if sim else None,
                "off_track": race.off_track if sim else None,
                "shortcuts": race.shortcuts if sim else None,
            },
            "adv": adv,
        }


class SessionManager:
    """At most one session at a time, built from validated browser options."""

    def __init__(
        self,
        config_path: Path | None = None,
        *,
        runs_dir: Path | None = None,
        dry_run: bool = False,
        map_mode: str | None = None,
        real_backend_factory: Callable[[AppConfig], Any] | None = None,
    ) -> None:
        self._config_path = config_path
        self.map_mode = map_mode  # --map; a browser may ask for another mode
        self.dry_run = dry_run
        self.runs_dir = runs_dir if runs_dir is not None else REPO_ROOT / "runs"
        self._real_backend_factory = real_backend_factory
        self._lock = threading.Lock()
        self._current: DriveSession | None = None
        self._closing: list[DriveSession] = []
        self._shut_down = False
        self._pages: Counter[str] = Counter()  # open event streams per browser

    @property
    def config_path(self) -> Path:
        return self._config_path or default_config_path()

    def configs(self) -> list[dict[str, Any]]:
        """Configs a browser may choose from: the default one, then the known files that exist."""
        default = self.config_path.name
        names = [n for n in CONFIG_CHOICES if n == default or (CONFIG_DIR / n).is_file()]
        if default not in names:  # started with --config some_other.yaml
            names.insert(0, default)
        return [{"name": n, "experimental": CONFIG_CHOICES.get(n, False)} for n in names]

    def throttle_ranges(self) -> dict[str, dict[str, Any]]:
        """Per config: which throttle bytes 0..100 % means, and the percent a turn at full lock needs."""
        ranges: dict[str, dict[str, Any]] = {}
        for choice in self.configs():
            try:
                cfg = load_config(self._resolve_config(choice["name"]))
            except (OSError, ValueError):
                continue  # opening a session with it reports the real error
            ranges[choice["name"]] = {
                "min_byte": cfg.throttle.min_effective_byte,
                "max_byte": cfg.throttle.max_effective_byte,
                "turn_pct": round(min(100.0, cfg.control.min_speed + cfg.control.turn_throttle_boost), 1),
                "own_limit": cfg.control.long_turn_s > 0.0,  # sets its own speed: the slider starts at 100 %
            }
        return ranges

    def _resolve_config(self, name: Any) -> Path:
        """Map a browser-supplied name to a file. Only listed names are accepted, never a path."""
        if name is None or name == self.config_path.name:
            return self.config_path
        if name not in [c["name"] for c in self.configs()]:
            raise SessionError("bad_config", 400)
        return CONFIG_DIR / str(name)

    @property
    def current(self) -> DriveSession | None:
        return self._current

    def real_car_running(self) -> bool:
        session = self._current
        if session is None or session.options.mode != "real":
            return False
        return bool(session.snapshot()["state"] in ACTIVE)

    def tracks(self) -> list[dict[str, Any]]:
        manifest = REPO_ROOT / "sim_tracks.yaml"
        return [
            {
                "name": e.name,
                "width_cm": e.width_cm,
                "height_cm": e.height_cm,
                "color": "pink" if "pink" in e.profile else "white",
                "available": bool(e.image_path) and (REPO_ROOT / str(e.image_path)).is_file(),
            }
            for e in list_available_tracks(manifest)
            if e.primary and not e.synthetic
        ]

    def create(self, body: dict[str, Any], client: str) -> DriveSession:
        options = self._parse(body)
        config_path = self._resolve_config(body.get("config"))
        map_mode = body.get("map", self.map_mode)
        if map_mode is not None and map_mode not in MAP_MODES:
            raise SessionError("bad_map", 400)
        try:
            cfg = with_map_shown(load_config(config_path), map_mode)
        except (OSError, ValueError) as exc:
            raise SessionError(f"config: {exc}", 500) from exc
        with self._lock:
            if self._shut_down:
                raise SessionError("shutting_down", 503)
            if self._current is not None and self._current.alive:
                if self._current.snapshot()["phase"] != "error":
                    raise SessionError("session_active")
                self._current.close()  # crashed: it only kept the car stopped until now
            self._closing = [s for s in self._closing if s.alive]
            if self._closing:  # e.g. a camera connection attempt that has not returned yet
                raise SessionError("still_closing")
            session = DriveSession(
                options,
                cfg,
                lambda: self._build_live(options, cfg),
                owner=client,
                runs_dir=self.runs_dir,
                config_name=config_path.name,
                dry_run=self.dry_run and options.mode == "real",
            )
            self._current = session
            session.start_thread()
            threading.Thread(target=self._end_when_abandoned, args=(session,), name="drive-owner", daemon=True).start()
            return session

    @contextmanager
    def page_open(self, client: str) -> Iterator[None]:
        """Held while a browser listens to the events, which it does as long as its drive page is open."""
        with self._lock:
            self._pages[client] += 1
        try:
            yield
        finally:
            with self._lock:
                self._pages[client] -= 1
                if not self._pages[client]:
                    del self._pages[client]

    def _end_when_abandoned(self, session: DriveSession) -> None:
        """Close the session when its page disappeared without saying so (crash, dead phone, lost Wi-Fi).

        An open event stream counts, not only heartbeats: browsers slow down the timers of a hidden tab.
        """
        seen = time.monotonic()
        while self._current is session and session.alive:
            time.sleep(0.25)
            now = time.monotonic()
            with self._lock:
                here = self._pages[session.owner] > 0
            seen = now if here else max(seen, session.last_beat)
            if now - seen > OWNER_GONE_S:
                LOG.warning("the page of this drive is gone, closing the drive")
                self.close(only=session)
                return

    def close(self, wait_s: float = 1.5, *, only: DriveSession | None = None) -> None:
        """End the current session. With `only`, do nothing if another one has replaced it."""
        with self._lock:
            if only is not None and self._current is not only:
                return
            session, self._current = self._current, None
            if session is not None:
                self._closing.append(session)
        if session is not None:
            session.close(wait_s)

    def shutdown(self) -> None:
        """Refuse new sessions, send the stop burst, then let the recorder finish its files."""
        with self._lock:
            self._shut_down = True
        self.close(wait_s=4.0)
        for session in self._closing:
            session.join(2.0)
            session.publisher.close()
            session.publisher.join(10.0)

    def _parse(self, body: dict[str, Any]) -> SessionOptions:
        mode = body.get("mode")
        if mode not in ("sim", "real"):
            raise SessionError("bad_mode", 400)
        direction = body.get("direction", "cw")
        if direction not in ("cw", "ccw"):
            raise SessionError("bad_direction", 400)
        cap = body.get("speed_cap", 35.0)
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not 0.0 <= cap <= 100.0:
            raise SessionError("bad_speed_cap", 400)
        track = ""
        if mode == "sim":
            known = {t["name"]: t for t in self.tracks()}
            track = body.get("track", "")
            if not isinstance(track, str) or track not in known:
                raise SessionError("bad_track", 400)
            if not known[track]["available"]:
                raise SessionError("track_missing", 400)
        return SessionOptions(
            mode=mode,
            track=track,
            direction=direction,
            speed_cap=float(cap),
            auto_stop=body.get("auto_stop", True) is not False,
            record=body.get("record", True) is not False,
            pause_on_lost=body.get("pause_on_lost", True) is not False,
        )

    def _build_live(self, options: SessionOptions, cfg: AppConfig) -> Any:
        run_live = load_run_live()
        if options.mode == "sim":
            world = build_track(
                options.track,
                direction=options.direction,
                manifest_path=REPO_ROOT / "sim_tracks.yaml",
                save_previews=False,
            )

            def factory() -> Any:
                return SimulatorLiveBackend(cfg, world)
        elif self._real_backend_factory is not None:
            custom = self._real_backend_factory

            def factory() -> Any:
                return custom(cfg)
        else:

            def factory() -> Any:
                return run_live._make_backend(cfg, self.dry_run)

        return run_live.LiveSession(
            factory,
            LaneDetector(cfg.perception, profile_name=AUTO_PROFILE),
            PidSpeedController(cfg.control),
            speed_cap=options.speed_cap,
            pause_on_lost=options.pause_on_lost and options.mode == "real",
            mapper=live_mapper(cfg),
        )
