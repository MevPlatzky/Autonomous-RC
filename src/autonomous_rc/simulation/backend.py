"""SimulatorBackend implementing CarBackend with strict blindfold and 60s competition metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from autonomous_rc.config import AppConfig, SimulationConfig
from autonomous_rc.core.interfaces import CarBackend
from autonomous_rc.core.types import BatteryLevel, ControlCommand, FramePacket, VideoMetadata
from autonomous_rc.simulation.physics import BicycleCarPhysics
from autonomous_rc.simulation.renderer import LightingProfile, PerspectiveCameraRenderer, Sprite
from autonomous_rc.simulation.tracks import TrackWorld, build_track

if TYPE_CHECKING:
    from autonomous_rc.pipeline import PipelineRunSummary


# Physical motion is ~0.015 m per tick, so a larger projected jump means the car cut across lanes.
SHORTCUT_JUMP_M = 0.10


@dataclass(frozen=True)
class FailureLocation:
    """Pose and track arc-length where the first failure/off-track occurred."""

    reason: str
    time_s: float
    s_m: float
    x_m: float
    y_m: float
    cte_m: float


@dataclass(frozen=True)
class EpisodeReport:
    """JSON-serializable benchmark report for one simulated autonomous run."""

    track: str
    direction: str
    profile_name: str
    score: float
    duration_s: float
    sim_time_s: float
    frames: int
    laps_completed: int
    lap_times_s: list[float]
    first_lap_time_s: float | None
    passed_60s_target: bool
    progress_laps: float
    distance_m: float
    mean_cte_m: float
    max_cte_m: float
    off_track_count: int
    off_track_seconds: float
    off_track_events: int
    off_track_frames: int
    steering_zigzag: float
    dropped_frames_simulated: int
    failure_reason: str | None
    failure_location: FailureLocation | None
    tracking_pct: float | None = None
    coasting_pct: float | None = None
    lost_pct: float | None = None
    detection_rate_pct: float | None = None
    avg_speed_mps: float = 0.0
    wall_time_s: float = 0.0
    wall_fps: float = 0.0
    realtime_factor: float = 0.0
    shortcut_events: int = 0
    # off_track_* asks whether the middle of the car left the lane; these ask whether a wheel did.
    wheel_over_line_events: int = 0
    wheel_over_line_seconds: float = 0.0
    min_wheel_clearance_m: float = 0.0  # smallest distance from a wheel to a line, < 0: over it

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_episode_score(
    *,
    progress_laps: float,
    laps_completed: int,
    first_lap_time_s: float | None,
    mean_cte_m: float,
    off_track_events: int,
    off_track_frames: int,
    steering_zigzag: float,
    lane_half_width_m: float,
    off_track_seconds: float = 0.0,
    failure_reason: str | None = None,
    lost_pct: float = 0.0,
) -> float:
    """Competition reward: maximize 60s laps/progress while heavily penalizing off-track exits."""
    score = 220.0 * progress_laps + 40.0 * laps_completed
    if off_track_events == 0 and failure_reason is None and progress_laps >= 0.4:
        score += 150.0
    cte_norm = mean_cte_m / max(lane_half_width_m, 1e-3)
    score -= 80.0 * off_track_events
    score -= 25.0 * off_track_seconds
    if failure_reason == "left_world":
        score -= 200.0
    score -= 30.0 * cte_norm
    score -= 0.5 * steering_zigzag
    score -= 0.6 * lost_pct
    return float(score)


class SimulatorBackend(CarBackend):
    """Closed-loop 3D perspective FPV simulator conforming strictly to CarBackend.

    Strict Blindfold contract: read_frame() returns ONLY a pure FramePacket(timestamp,
    frame_idx, image). All track geometry, lap counting, CTE, off-track events, and minimap
    state live exclusively inside SimulatorBackend and are never exposed to AutonomousPipeline.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        track_name: str | None = None,
        direction: str | None = None,
        sim_cfg: SimulationConfig | None = None,
        seed: int = 0,
        randomize: bool = False,
        manifest_path: str | Path | None = None,
        track_image_path: str | Path | None = None,
        save_previews: bool = False,
        track: TrackWorld | None = None,
    ) -> None:
        self._app_cfg = config
        self._sim = sim_cfg if sim_cfg is not None else config.simulation
        self._track_name = track_name or self._sim.default_track
        self._direction = (direction or self._sim.default_direction).lower()
        self._manifest_path = Path(manifest_path) if manifest_path is not None else Path(self._sim.tracks_manifest)
        self._seed = int(seed)
        self._randomize = bool(randomize)
        self._rng = np.random.default_rng(self._seed)

        self._track = (
            track
            if track is not None
            else build_track(
                self._track_name,
                direction=self._direction,
                seed=self._seed,
                manifest_path=self._manifest_path,
                track_image_path=track_image_path,
                save_previews=save_previews,
            )
        )
        self._renderer = PerspectiveCameraRenderer(
            self._track,
            width=self._sim.width,
            height=self._sim.height,
            camera_height_m=self._sim.camera_height_m,
            camera_pitch_deg=self._sim.camera_pitch_deg,
            camera_hfov_deg=self._sim.camera_hfov_deg,
            barrel_k1=self._sim.barrel_k1,
        )
        self._physics = BicycleCarPhysics(self._sim, config.steering, config.throttle)
        self._dt = 1.0 / self._sim.fps

        self._opened = False
        self._frame_idx = 0
        self._sim_time_s = 0.0
        self._active_drive_s = 0.0
        self._distance_m = 0.0
        self._prev_xy: tuple[float, float] = (0.0, 0.0)
        self._last_command = ControlCommand.stop()
        self._prev_wheel: float | None = None
        self._wheel_deltas: list[float] = []
        self._dropped_simulated = 0

        self._lighting: LightingProfile | None = None
        self._hint_idx: int | None = None
        self._prev_s_m = 0.0
        self._total_progress_m = 0.0
        self._shortcut_events = 0
        self._laps_completed = 0
        self._lap_times_s: list[float] = []
        self._last_lap_time_s = 0.0
        self._cte_samples: list[float] = []
        self._max_cte_m = 0.0
        self._in_off_track = False
        self._off_track_events = 0
        self._off_track_frames = 0
        self._off_track_seconds = 0.0
        self._failure_reason: str | None = None
        self._failure_location: FailureLocation | None = None
        self._trajectory: list[tuple[float, float]] = []
        self._last_proj_off_track = False
        self._wheel_over = False
        self._wheel_over_events = 0
        self._wheel_over_seconds = 0.0
        self._min_clearance_m = math.inf

    @property
    def track(self) -> TrackWorld:
        return self._track

    @property
    def sim_config(self) -> SimulationConfig:
        return self._sim

    @property
    def sim_time_s(self) -> float:
        return self._sim_time_s

    @property
    def frame_count(self) -> int:
        return self._frame_idx

    @property
    def last_command(self) -> ControlCommand:
        return self._last_command

    def open(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        x0, y0, yaw0 = self._track.start_pose()

        if self._randomize:
            lat_off = float(
                self._rng.uniform(-self._sim.start_lateral_jitter_m, self._sim.start_lateral_jitter_m)
            )
            yaw_off = math.radians(
                float(
                    self._rng.uniform(-self._sim.start_yaw_jitter_deg, self._sim.start_yaw_jitter_deg)
                )
            )
            nx, ny = float(self._track.left_normals_xy[0, 0]), float(self._track.left_normals_xy[0, 1])
            x0 += lat_off * nx
            y0 += lat_off * ny
            yaw0 += yaw_off
            self._lighting = LightingProfile.sample(
                self._rng,
                brightness_jitter=self._sim.brightness_jitter,
                contrast_jitter=self._sim.contrast_jitter,
                shadow_strength=self._sim.shadow_strength,
                noise_std=self._sim.noise_std,
            )
        else:
            self._lighting = None

        self._physics.reset(x0, y0, yaw0)
        proj = self._track.project_pose(x0, y0, yaw0)
        self._hint_idx = proj.nearest_idx
        self._prev_s_m = proj.s_m
        self._prev_xy = (x0, y0)
        self._distance_m = 0.0
        self._total_progress_m = 0.0
        self._shortcut_events = 0
        self._laps_completed = 0
        self._lap_times_s = []
        self._last_lap_time_s = 0.0
        self._cte_samples = []
        self._max_cte_m = 0.0
        self._in_off_track = False
        self._off_track_events = 0
        self._off_track_frames = 0
        self._off_track_seconds = 0.0
        self._failure_reason = None
        self._failure_location = None
        self._trajectory = [(x0, y0)]
        self._last_proj_off_track = self._track.is_off_track(x0, y0, proj)
        self._wheel_over = False
        self._wheel_over_events = 0
        self._wheel_over_seconds = 0.0
        self._min_clearance_m = math.inf

        self._frame_idx = 0
        self._sim_time_s = 0.0
        self._active_drive_s = 0.0
        self._last_command = ControlCommand.stop()
        self._prev_wheel = None
        self._wheel_deltas = []
        self._dropped_simulated = 0
        self._opened = True

    def get_metadata(self) -> VideoMetadata:
        max_frames = int(round(self._sim.duration_s * self._sim.fps))
        return VideoMetadata(
            width=self._sim.width,
            height=self._sim.height,
            fps=self._sim.fps,
            frame_count=max_frames,
        )

    def send_command(self, command: ControlCommand) -> None:
        safe = command.clamped()
        if self._prev_wheel is not None:
            self._wheel_deltas.append(abs(safe.wheel - self._prev_wheel))
        self._prev_wheel = safe.wheel
        self._last_command = safe

    def emergency_stop(self) -> None:
        self._last_command = ControlCommand.stop()
        self._physics.clear_to_stop()

    def get_battery_status(self) -> BatteryLevel:
        active_min = self._active_drive_s / 60.0
        bat = self._app_cfg.battery
        if active_min < bat.full_until_minutes:
            return BatteryLevel.FULL
        if active_min < bat.medium_until_minutes:
            return BatteryLevel.MEDIUM
        return BatteryLevel.EMPTY

    def _ahead(self, forward_m: float) -> tuple[float, float]:
        """World position of a point this far in front of the rear axle."""
        st = self._physics.state
        return st.x_m + forward_m * math.cos(st.yaw_rad), st.y_m + forward_m * math.sin(st.yaw_rad)

    def _sprites(self) -> Sequence[Sprite]:
        """Things standing on or beside the road; the plain race track has none."""
        return ()

    def _record_metrics(self) -> bool:
        """Update evaluation-only track metrics. Return True if run must terminate."""
        st = self._physics.state
        x_m, y_m = self._ahead(0.5 * self._sim.camera_forward_m)  # middle of the body
        self._distance_m += math.hypot(x_m - self._prev_xy[0], y_m - self._prev_xy[1])
        self._prev_xy = (x_m, y_m)

        proj = self._track.project_pose(x_m, y_m, st.yaw_rad, hint_idx=self._hint_idx)
        self._hint_idx = proj.nearest_idx

        ds = proj.s_m - self._prev_s_m
        half_len = 0.5 * self._track.length_m
        if ds < -half_len:
            ds += self._track.length_m
        elif ds > half_len:
            ds -= self._track.length_m
        self._prev_s_m = proj.s_m
        if abs(ds) > SHORTCUT_JUMP_M:
            # Jumped to another part of the loop: count it, but never credit it as lap progress.
            self._shortcut_events += 1
        else:
            self._total_progress_m += ds

        completed_now = int(self._total_progress_m // self._track.length_m)
        while self._laps_completed < completed_now:
            self._laps_completed += 1
            self._lap_times_s.append(self._sim_time_s - self._last_lap_time_s)
            self._last_lap_time_s = self._sim_time_s

        self._cte_samples.append(proj.abs_cte_m)
        if proj.abs_cte_m > self._max_cte_m:
            self._max_cte_m = proj.abs_cte_m
        self._trajectory.append((x_m, y_m))

        clearance = float(self._track.local_half_width_m[proj.nearest_idx]) - proj.abs_cte_m
        clearance -= 0.5 * self._sim.body_width_m
        self._min_clearance_m = min(self._min_clearance_m, clearance)
        if clearance < 0.0:
            self._wheel_over_seconds += self._dt
            self._wheel_over_events += 0 if self._wheel_over else 1
        self._wheel_over = clearance < 0.0

        off_track = self._track.is_off_track(x_m, y_m, proj)
        self._last_proj_off_track = off_track
        if off_track:
            self._off_track_frames += 1
            self._off_track_seconds += self._dt
            if not self._in_off_track:
                self._in_off_track = True
                self._off_track_events += 1
                if self._failure_location is None:
                    self._failure_location = FailureLocation(
                        reason="off_track",
                        time_s=self._sim_time_s,
                        s_m=proj.s_m,
                        x_m=x_m,
                        y_m=y_m,
                        cte_m=proj.signed_cte_m,
                    )
        else:
            self._in_off_track = False

        if self._sim.stop_on_offtrack and self._off_track_events > 0:
            self._failure_reason = "off_track"
            return True

        # Only terminate early for extreme off-board drift (> 0.45 m past poster edge).
        if self._track.board_edge_distance_m(x_m, y_m) > 0.45:
            self._failure_reason = "left_world"
            if self._failure_location is None:
                self._failure_location = FailureLocation(
                    reason="left_world",
                    time_s=self._sim_time_s,
                    s_m=proj.s_m,
                    x_m=x_m,
                    y_m=y_m,
                    cte_m=proj.signed_cte_m,
                )
            return True

        if self._sim.target_laps > 0 and self._laps_completed >= self._sim.target_laps:
            return True

        if self._sim_time_s >= self._sim.duration_s:
            return True

        return False

    def read_frame(self) -> FramePacket | None:
        if not self._opened:
            raise RuntimeError("SimulatorBackend must be opened before calling read_frame()")

        if self._frame_idx > 0:
            ticks = 1
            if self._sim.frame_drop_prob > 0.0:
                while ticks < 4 and float(self._rng.random()) < self._sim.frame_drop_prob:
                    ticks += 1
                    self._dropped_simulated += 1

            for _ in range(ticks):
                self._physics.step(self._last_command, self._dt)
                self._sim_time_s += self._dt
                if self._last_command.speed > 0.0:
                    self._active_drive_s += self._dt
                if self._record_metrics():
                    return None
        else:
            st = self._physics.state
            proj = self._track.project_pose(st.x_m, st.y_m, st.yaw_rad, hint_idx=self._hint_idx)
            self._cte_samples.append(proj.abs_cte_m)
            self._max_cte_m = max(self._max_cte_m, proj.abs_cte_m)

        st = self._physics.state
        image = self._renderer.render(
            *self._ahead(self._sim.camera_forward_m),
            st.yaw_rad,
            lighting=self._lighting,
            rng=self._rng,
            sprites=self._sprites(),
        )
        # Strict blindfold: emit ONLY pure FramePacket(timestamp, frame_idx, image).
        packet = FramePacket(timestamp=self._sim_time_s, frame_idx=self._frame_idx, image=image)
        self._frame_idx += 1
        return packet

    def render_minimap(self, width: int = 300, height: int = 280) -> np.ndarray:
        """Render aspect-preserving top-down minimap with driven trail and car heading."""
        canvas = self._track.render_minimap_base(width=width, height=height)
        if len(self._trajectory) >= 2:
            pts = np.array(
                [self._track.world_to_minimap(x, y, width, height) for x, y in self._trajectory],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], False, (0, 210, 255), 2, cv2.LINE_AA)

        st = self._physics.state
        cx, cy = self._track.world_to_minimap(st.x_m, st.y_m, width, height)
        hx = st.x_m + 0.055 * math.cos(st.yaw_rad)
        hy = st.y_m + 0.055 * math.sin(st.yaw_rad)
        ax, ay = self._track.world_to_minimap(hx, hy, width, height)
        color = (40, 40, 240) if self._last_proj_off_track else (40, 215, 50)
        cv2.circle(canvas, (cx, cy), 5, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.arrowedLine(canvas, (cx, cy), (ax, ay), (255, 120, 0), 2, tipLength=0.45)

        cv2.putText(
            canvas,
            f"L:{self._laps_completed}  Off:{self._off_track_events}  t:{self._sim_time_s:4.1f}s",
            (6, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def build_report(
        self,
        pipeline_summary: PipelineRunSummary | None = None,
        wall_time_s: float = 0.0,
    ) -> EpisodeReport:
        progress_laps = max(0.0, self._total_progress_m / max(self._track.length_m, 1e-6))
        first_lap = self._lap_times_s[0] if self._lap_times_s else None
        passed = bool(first_lap is not None and first_lap < 60.0 and self._off_track_events == 0)
        mean_cte = sum(self._cte_samples) / len(self._cte_samples) if self._cte_samples else 0.0
        zigzag = sum(self._wheel_deltas) / len(self._wheel_deltas) if self._wheel_deltas else 0.0
        t_pct = c_pct = l_pct = None
        if pipeline_summary is not None and pipeline_summary.total_frames > 0:
            tot = float(pipeline_summary.total_frames)
            t_pct = round(pipeline_summary.tracked_frames / tot * 100.0, 1)
            c_pct = round(pipeline_summary.coasting_frames / tot * 100.0, 1)
            l_pct = round(pipeline_summary.lost_frames / tot * 100.0, 1)
        score = compute_episode_score(
            progress_laps=progress_laps,
            laps_completed=self._laps_completed,
            first_lap_time_s=first_lap,
            mean_cte_m=mean_cte,
            off_track_events=self._off_track_events,
            off_track_frames=self._off_track_frames,
            steering_zigzag=zigzag,
            lane_half_width_m=self._track.lane_half_width_m,
            off_track_seconds=self._off_track_seconds,
            failure_reason=self._failure_reason,
            lost_pct=l_pct or 0.0,
        )
        avg_speed_mps = self._distance_m / max(self._sim_time_s, 1e-6) if self._sim_time_s > 0.0 else 0.0
        wt = max(wall_time_s, 1e-6) if wall_time_s > 0.0 else 0.0
        wall_fps = (self._frame_idx / wt) if wt > 0.0 else 0.0
        rt_factor = (self._sim_time_s / wt) if wt > 0.0 else 0.0
        profile = (
            pipeline_summary.profile_name
            if pipeline_summary is not None
            else self._track.default_profile
        )
        det_pct = pipeline_summary.detection_rate_pct if pipeline_summary is not None else None

        return EpisodeReport(
            track=self._track.name,
            direction=self._track.direction,
            profile_name=profile,
            score=round(score, 3),
            duration_s=round(self._sim.duration_s, 3),
            sim_time_s=round(self._sim_time_s, 3),
            frames=self._frame_idx,
            laps_completed=self._laps_completed,
            lap_times_s=[round(t, 3) for t in self._lap_times_s],
            first_lap_time_s=round(first_lap, 3) if first_lap is not None else None,
            passed_60s_target=passed,
            progress_laps=round(progress_laps, 3),
            distance_m=round(self._distance_m, 3),
            mean_cte_m=round(mean_cte, 4),
            max_cte_m=round(self._max_cte_m, 4),
            off_track_count=self._off_track_events,
            off_track_seconds=round(self._off_track_seconds, 2),
            off_track_events=self._off_track_events,
            off_track_frames=self._off_track_frames,
            steering_zigzag=round(zigzag, 3),
            dropped_frames_simulated=self._dropped_simulated,
            failure_reason=self._failure_reason,
            failure_location=self._failure_location,
            tracking_pct=t_pct,
            coasting_pct=c_pct,
            lost_pct=l_pct,
            detection_rate_pct=round(det_pct, 2) if det_pct is not None else None,
            avg_speed_mps=round(avg_speed_mps, 3),
            wall_time_s=round(wall_time_s, 3),
            wall_fps=round(wall_fps, 1),
            realtime_factor=round(rt_factor, 2),
            shortcut_events=self._shortcut_events,
            wheel_over_line_events=self._wheel_over_events,
            wheel_over_line_seconds=round(self._wheel_over_seconds, 2),
            min_wheel_clearance_m=round(self._min_clearance_m, 4) if math.isfinite(self._min_clearance_m) else 0.0,
        )

    def close(self) -> None:
        self.emergency_stop()
        self._opened = False
