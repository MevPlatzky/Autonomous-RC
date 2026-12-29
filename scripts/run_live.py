"""Safe live autonomous runner for the physical FPV RC car (starts PAUSED, overlay always live)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import replace
from enum import Enum
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

# Allow running directly as `python scripts/run_live.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from autonomous_rc.backends.physical import PhysicalCarBackend
from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.core.types import ControlCommand, FramePacket
from autonomous_rc.hardware.protocol import UdpCommandClient
from autonomous_rc.mapping import MAP_MODES, BackgroundMapper, MapHint, MapLog, TrackMapper, live_mapper, with_map_shown
from autonomous_rc.perception.lane_detector import AUTO_PROFILE, LaneDetector
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus
from autonomous_rc.recording.race_recorder import RaceRecorder

LOG = logging.getLogger(__name__)

WINDOW = "RC Live - CLICK HERE"
CAP_STEP = 5.0
DEFAULT_CAP = 35.0
LOST_TIMEOUT_S = 0.5
RATE_MEASURE_S = 2.5  # the grabber needs 2 s of pictures to measure the camera's real frame rate


class LiveState(str, Enum):
    """States of a drive. Only RUNNING moves the car."""

    PAUSED = "PAUSED"
    RUNNING = "RUNNING"
    WAITING = "WAITING"  # was RUNNING, but video or link stalled: neutral until both are back, then RUNNING
    ESTOP = "ESTOP"
    FAULT = "FAULT"


class NullUdpTransport:
    """--dry-run transport: packets are dropped, nothing reaches the car."""

    def send(self, payload: bytes, address: tuple[str, int]) -> None:
        return None

    def close(self) -> None:
        return None


class LiveSession:
    """Keyboard-driven state machine around detect -> PID -> send_command.

    Holds no window or recorder, so every safety rule can be tested without hardware.
    """

    def __init__(
        self,
        backend_factory: Callable[[], PhysicalCarBackend],
        detector: LaneDetector,
        controller: PidSpeedController,
        *,
        speed_cap: float = DEFAULT_CAP,
        pause_on_lost: bool = True,
        lost_timeout_s: float = LOST_TIMEOUT_S,
        mapper: TrackMapper | BackgroundMapper | None = None,
    ) -> None:
        self._mapper = mapper
        self._backend_factory = backend_factory
        self.backend = backend_factory()
        self._detector = detector
        self._controller = controller
        self.speed_cap = max(0.0, min(100.0, speed_cap))
        self._pause_on_lost = pause_on_lost
        self._lost_timeout_s = lost_timeout_s
        self._lost_since: float | None = None
        self.stall_cause = ""  # "video" / "link": why the session is, or last was, WAITING
        self._first_after_stall = False
        self.timing: dict[str, float | None] = {}  # stages of the newest frame, ms
        self.state = LiveState.PAUSED
        self.message = "SPACE to start"

    def open(self) -> None:
        self.backend.open()

    def close(self) -> None:
        """Stop burst (steering trim / throttle neutral) and release everything."""
        self.backend.close()
        self.set_mapper(None)

    def poll_fault(self) -> bool:
        """Mirror the backend watchdog into the session state: a fault, or a stall that may still heal."""
        if self.backend.is_faulted and self.state != LiveState.FAULT:
            self.state = LiveState.FAULT
            self.message = f"{self.backend.fault_reason or 'video fault'} - E to reconnect"
        self._mirror_stall()
        return self.state == LiveState.FAULT

    def _mirror_stall(self) -> None:
        """RUNNING <-> WAITING. Any other state is left alone, so a pause or ESTOP cancels the resume."""
        cause = getattr(self.backend, "stall_cause", None)
        if self.state == LiveState.RUNNING and cause:
            self.state = LiveState.WAITING
            self.stall_cause = cause
            self.message = f"{cause} stalled - resumes by itself"
            self._controller.reset()  # its turn memory and lost timer describe a drive that has ended
        elif self.state == LiveState.WAITING and not cause and self.backend.armed:
            self.state = LiveState.RUNNING
            self.message = ""
            self._lost_since = None
            self._controller.reset()  # the wheel is at neutral, and it may have seen old pictures while waiting
            self._first_after_stall = True

    def process(self, packet: FramePacket) -> tuple[LaneEstimate, ControlCommand]:
        """Detect, compute and dispatch. Must be called once per NEW frame, before any drawing."""
        t0 = time.perf_counter()
        lane = self._detector.detect(packet)
        t1 = time.perf_counter()
        self._mirror_stall()
        if self._first_after_stall:  # no derivative kick from the unknown error before the gap
            self._first_after_stall = False
            self._controller.state.prev_error = max(-1.0, min(1.0, lane.lateral_error))
        steers = self._mapper is not None and self._mapper.steers
        hint = self._map_hint(lane, packet) if steers else None
        command = self._controller.compute(lane, packet.timestamp, hint)
        command = replace(command, speed=min(command.speed, self.speed_cap))

        if lane.status == TrackingStatus.LOST:
            if self._lost_since is None:
                self._lost_since = packet.timestamp
            # The controller may bridge a loss inside a turn for up to lost_hold_s (<= 1 s, time-based);
            # as soon as that window closes the timeout stops the car.
            timed_out = packet.timestamp - self._lost_since > self._lost_timeout_s
            if timed_out and not self._controller.holding_turn:
                command = ControlCommand.stop()
                if self.state == LiveState.RUNNING:
                    self.message = "lane lost - waiting for line"
                    if self._pause_on_lost:
                        self._pause("lane lost - SPACE to resume")
        else:
            if self._lost_since is not None and self.state == LiveState.RUNNING:
                self.message = ""
            self._lost_since = None

        if self.state != LiveState.RUNNING:
            command = ControlCommand.stop()
        t2 = time.perf_counter()
        self.backend.send_command(command)
        t3 = time.perf_counter()
        self._controller.note_sent(command)  # the cap or a pause may have changed the computed command
        if not steers:  # a map that is only shown must not delay the command
            self._map_hint(lane, packet)
        if self._mapper is not None:
            self._mapper.note_sent(command)
        self.timing = {
            "grab_ms": packet.grab_ms,
            "convert_ms": packet.convert_ms,
            "queue_ms": packet.queue_ms,
            "perceive_ms": (t1 - t0) * 1000.0,
            "control_ms": (t2 - t1) * 1000.0,
            "send_ms": (t3 - t2) * 1000.0,
        }
        return lane, command

    def _map_hint(self, lane: LaneEstimate, packet: FramePacket) -> MapHint | None:
        """Advance the track map. A failure in it only switches the map off; the camera drives on."""
        if self._mapper is None or self.state != LiveState.RUNNING:
            return None
        h, w = packet.image.shape[:2]
        try:
            return self._mapper.update(lane, packet.timestamp, (w, h), packet.image)
        except Exception:
            LOG.exception("track map switched off")
            self._mapper = None
            return None

    def set_mapper(self, mapper: TrackMapper | BackgroundMapper | None) -> None:
        """Switch the track map on (it learns from here) or off. Call from the control thread."""
        if isinstance(self._mapper, BackgroundMapper):
            self._mapper.close()
        self._mapper = mapper

    @property
    def track_map(self) -> dict[str, Any] | None:
        """Snapshot for the mini-map, or None when mapping is off."""
        return self._mapper.snapshot() if self._mapper is not None else None

    @property
    def map_report(self) -> dict[str, Any] | None:
        """TrackMapper.report() for run_meta.json, or None when mapping is off."""
        return self._mapper.report() if self._mapper is not None else None

    def handle_key(self, key: int) -> bool:
        """Apply one key press. Returns False when the session should quit."""
        if key in (27, ord("q"), ord("Q")):
            return False
        if key in (ord("x"), ord("X")):
            if self.state != LiveState.FAULT:
                self.state = LiveState.ESTOP
                self.message = "E to re-arm"
            self.backend.emergency_stop()
        elif key == ord(" "):
            if self.state in (LiveState.RUNNING, LiveState.WAITING):
                self._pause("SPACE to start")
            elif self.state == LiveState.PAUSED and getattr(self.backend, "stall_cause", None):
                self.message = "no fresh video or link - try again"
            elif self.state == LiveState.PAUSED:
                self._controller.reset()
                if self._mapper is not None:  # the car may have been moved: learn the track again
                    self._mapper.reset()
                self._lost_since = None
                self.state = LiveState.RUNNING
                self.message = ""
        elif key in (ord("e"), ord("E")):
            self._rearm()
        elif key in (ord("+"), ord("=")):
            self.speed_cap = min(100.0, self.speed_cap + CAP_STEP)
        elif key in (ord("-"), ord("_")):
            self.speed_cap = max(0.0, self.speed_cap - CAP_STEP)
        return True

    def _pause(self, message: str) -> None:
        self.state = LiveState.PAUSED
        self.message = message
        self._controller.reset()
        self.backend.send_command(ControlCommand.stop())

    def _rearm(self) -> None:
        if self.state == LiveState.ESTOP:
            if self.backend.clear_emergency_stop():
                self._pause("re-armed - SPACE to start")
            else:
                self.message = "cannot re-arm: no fresh video"
        elif self.state == LiveState.FAULT:
            # A faulted backend is terminal by design, so reconnect with a fresh one.
            self.backend.close()
            backend = self._backend_factory()
            self.backend = backend
            try:
                backend.open()
            except ConnectionError as exc:
                backend.close()
                self.message = f"reconnect failed: {exc} - E to retry"
                return
            self._detector.reset()
            self._pause("reconnected - SPACE to start")


_STATE_COLORS = {
    LiveState.PAUSED: (0, 200, 255),
    LiveState.RUNNING: (60, 210, 60),
    LiveState.WAITING: (0, 140, 255),
    LiveState.ESTOP: (50, 50, 235),
    LiveState.FAULT: (50, 50, 235),
}


def draw_live_status(
    view: np.ndarray, session: LiveSession, *, frame_to_cmd_ms: float, age_ms: float, dry_run: bool
) -> None:
    """Draw the live state strip at the bottom of an overlay frame (in place)."""
    h, w = view.shape[:2]
    cv2.rectangle(view, (0, h - 52), (w, h), (20, 20, 20), -1)
    tag = " [DRY-RUN]" if dry_run else ""
    head = f"{session.state.value}{tag}  CAP {session.speed_cap:.0f}%  {session.message}"
    info = f"frame->cmd {frame_to_cmd_ms:.1f} ms | frame age {age_ms:.0f} ms | SPACE X E +/- Q"
    cv2.putText(view, head, (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _STATE_COLORS[session.state], 2, cv2.LINE_AA)
    cv2.putText(view, info, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)


def run_loop(
    session: LiveSession,
    renderer: OverlayRenderer,
    *,
    recorder: RaceRecorder | None = None,
    show: Callable[[np.ndarray], None],
    read_key: Callable[[], int],
    dry_run: bool = False,
    map_log: MapLog | None = None,
) -> None:
    """Main loop: new frame -> detect -> PID -> send_command, and only then draw and record."""
    last_idx = -1
    last_backend = session.backend
    last_ts: float | None = None
    t0: float | None = None
    record_idx = 0
    fps = 0.0
    view: np.ndarray | None = None
    frame_to_cmd_ms = 0.0

    while True:
        if session.backend is not last_backend:  # reconnected: frame numbering restarted
            last_backend, last_idx, last_ts = session.backend, -1, None

        faulted = session.poll_fault()
        packet = None if faulted else session.backend.wait_for_new_frame(last_idx, timeout_s=0.02)
        if packet is not None:
            last_idx = packet.frame_idx
            lane, command = session.process(packet)
            frame_to_cmd_ms = session.backend.frame_age_ms()

            if last_ts is not None and packet.timestamp > last_ts:
                inst = 1.0 / (packet.timestamp - last_ts)
                fps = inst if fps == 0.0 else 0.1 * inst + 0.9 * fps
            last_ts = packet.timestamp
            view = renderer.render(packet.image, lane, command, fps=fps, profile_name=lane.profile_name, track_map=session.track_map)
            if recorder is not None:
                if t0 is None:
                    t0 = packet.timestamp
                stamped = replace(packet, timestamp=packet.timestamp - t0, frame_idx=record_idx)
                recorder.record(stamped, view, command)
                if map_log is not None:
                    map_log.note(session.map_report, stamped.timestamp)
                record_idx += 1

        if view is not None:
            shown = view.copy()
            draw_live_status(
                shown,
                session,
                frame_to_cmd_ms=frame_to_cmd_ms,
                age_ms=min(session.backend.frame_age_ms(), 99999.0),
                dry_run=dry_run,
            )
            show(shown)
        key = read_key()
        if key != -1 and not session.handle_key(key):
            return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Drive the physical RC car autonomously. Starts PAUSED; press SPACE to move."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/config.tuned.yaml"), help="Config YAML path.")
    parser.add_argument(
        "--profile",
        default=AUTO_PROFILE,
        help="Debug only: force a track profile (default: detect the surface automatically).",
    )
    parser.add_argument(
        "--max-speed-cap", type=float, default=DEFAULT_CAP, help="Initial speed cap in percent (+/- adjusts live)."
    )
    parser.add_argument(
        "--map", choices=MAP_MODES, default=None, help="Track map: off, show (default: learn and draw only), assist."
    )
    parser.add_argument("--record", action="store_true", help="Save original.mp4, overlay.mp4, telemetry.csv.")
    parser.add_argument("--dry-run", action="store_true", help="Real camera, but no UDP packet is ever sent.")
    parser.add_argument(
        "--no-pause-on-lost",
        action="store_true",
        help="Competition mode: after losing the lane, stop and resume automatically once it is visible again.",
    )
    return parser


def _make_backend(cfg: AppConfig, dry_run: bool) -> PhysicalCarBackend:
    client = UdpCommandClient(cfg, transport=NullUdpTransport()) if dry_run else None
    # A frozen control loop is as blind as frozen video, so both have the same limit.
    return PhysicalCarBackend(cfg, udp_client=client, command_timeout_s=cfg.safety.stall_hold_s)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0.0 <= args.max_speed_cap <= 100.0:
        print("ERROR: --max-speed-cap must be in 0..100", file=sys.stderr)
        return 1
    try:
        cfg = with_map_shown(load_config(args.config), args.map)
        detector = LaneDetector(cfg.perception, profile_name=args.profile)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    session = LiveSession(
        lambda: _make_backend(cfg, args.dry_run),
        detector,
        PidSpeedController(cfg.control),
        speed_cap=args.max_speed_cap,
        pause_on_lost=not args.no_pause_on_lost,
        mapper=live_mapper(cfg),
    )
    recorder: RaceRecorder | None = None
    map_log = MapLog()
    try:
        session.open()
        if args.record:
            time.sleep(RATE_MEASURE_S)  # the car is still paused; a recording needs the real frame rate
            meta = session.backend.get_metadata()
            recorder = RaceRecorder(
                # Never let disk I/O block the control loop.
                replace(cfg.recorder, mode="live_drop_oldest"),
                width=meta.width,
                height=meta.height,
                fps=meta.fps,
                run_name="live",
            )
            print(f"Recording to {recorder.start()}")
        print("SPACE start/pause | X ESTOP | E re-arm | +/- speed cap | Q/ESC quit")

        def _show(image: np.ndarray) -> None:
            cv2.imshow(WINDOW, image)

        def _read_key() -> int:
            key = cv2.waitKey(1)
            return -1 if key == -1 else key & 0xFF

        run_loop(
            session,
            OverlayRenderer(cfg.overlay),
            recorder=recorder,
            show=_show,
            read_key=_read_key,
            dry_run=args.dry_run,
            map_log=map_log,
        )
    except ConnectionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted - stopping.")
    finally:
        session.close()  # stop burst first, before any slow file work
        if recorder is not None and recorder.run_dir is not None:
            bundle = recorder.close()
            print(f"[recorded] {bundle.run_dir} ({bundle.frames_written} frames, {bundle.dropped_frames} dropped)")
            if map_log.report is not None:
                meta_json = {"mode": "real", "config": args.config.name, "mapping": map_log.report}
                (bundle.run_dir / "run_meta.json").write_text(json.dumps(meta_json, indent=1), encoding="utf-8")
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
