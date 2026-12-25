"""Real-time paced adapter: lets the live state machine drive SimulatorBackend like the real car."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import time

from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import BatteryLevel, ControlCommand, FramePacket, VideoMetadata
from autonomous_rc.simulation import SimulatorBackend
from autonomous_rc.simulation.tracks import TrackWorld

# Physics keeps stepping this long after the last motion command, then the world is frozen.
REST_AFTER_S = 1.0
MAX_LAG_S = 0.25


@dataclass(frozen=True)
class GroundTruth:
    """Simulator-only facts. For display; never handed to the detector or the controller."""

    laps: int
    progress_laps: float
    off_track_count: int
    off_track_seconds: float
    shortcut_events: int


class SimulatorLiveBackend:
    """Implements the part of PhysicalCarBackend that LiveSession uses.

    emergency_stop() may be called from any thread; every other method belongs to the control thread.
    """

    def __init__(
        self,
        cfg: AppConfig,
        world: TrackWorld,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # The race clock lives in DriveSession, so the simulator itself must not end the run.
        sim_cfg = replace(cfg.simulation, duration_s=86400.0, target_laps=0, stop_on_offtrack=False)
        self._sim = SimulatorBackend(
            cfg, track_name=world.name, direction=world.direction, sim_cfg=sim_cfg, track=world
        )
        self._clock = clock
        self._sleep = sleep
        self._dt = 1.0 / sim_cfg.fps
        self._rest_ticks = max(1, round(REST_AFTER_S * sim_cfg.fps))
        self._estopped = False
        self._fault: str | None = None
        self._frame_idx = 0
        self._time_s = 0.0
        self._next_tick = 0.0
        self._idle = 0
        self._last: FramePacket | None = None
        self._frame_clock = float("-inf")

    @property
    def is_faulted(self) -> bool:
        return self._fault is not None

    @property
    def fault_reason(self) -> str | None:
        return self._fault

    @property
    def is_estopped(self) -> bool:
        return self._estopped

    def open(self) -> None:
        self._sim.open()
        self._estopped = False
        self._next_tick = self._clock()

    def restart(self) -> None:
        """Put the car back on the start line. Frame numbering and time stay monotonic."""
        self._sim.open()
        self._last = None
        self._idle = 0

    def close(self) -> None:
        self._sim.close()

    def wait_for_new_frame(self, last_frame_idx: int, timeout_s: float = 0.02) -> FramePacket | None:
        remaining = self._next_tick - self._clock()
        if remaining > 0.0:
            self._sleep(min(remaining, timeout_s))
            if remaining > timeout_s:
                return None
        now = self._clock()
        self._next_tick += self._dt
        if now - self._next_tick > MAX_LAG_S:
            self._next_tick = now + self._dt  # do not fast-forward after a stall

        if self._estopped:
            self._sim.emergency_stop()
        if self._last is not None and self._idle > self._rest_ticks:
            image = self._last.image
        else:
            raw = self._sim.read_frame()
            if raw is None:
                self._fault = "left_world"
                return None
            image = raw.image
        self._time_s += self._dt
        self._frame_idx += 1
        self._frame_clock = now
        self._last = FramePacket(timestamp=self._time_s, frame_idx=self._frame_idx, image=image)
        return self._last

    def send_command(self, command: ControlCommand) -> None:
        if self._estopped:
            command = ControlCommand.stop()
        self._idle = 0 if command.speed > 0.0 else self._idle + 1
        self._sim.send_command(command)

    def emergency_stop(self) -> None:
        self._estopped = True

    def clear_emergency_stop(self) -> bool:
        self._estopped = False
        return True

    def frame_age_ms(self) -> float:
        return max(0.0, (self._clock() - self._frame_clock) * 1000.0)

    def get_metadata(self) -> VideoMetadata:
        return self._sim.get_metadata()

    def get_battery_status(self) -> BatteryLevel:
        return self._sim.get_battery_status()

    def ground_truth(self) -> GroundTruth:
        r = self._sim.build_report()
        return GroundTruth(
            r.laps_completed, r.progress_laps, r.off_track_count, r.off_track_seconds, r.shortcut_events
        )
