"""Backend-agnostic autonomous perception, control, overlay, and recording pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from autonomous_rc.behavior import CityDriver, ObjectSensor
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.core.interfaces import CarBackend
from autonomous_rc.core.types import ControlCommand, FramePacket
from autonomous_rc.mapping import TrackMapper
from autonomous_rc.perception.lane_detector import LaneDetector
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.perception.types import LaneEstimate, TrackingStatus
from autonomous_rc.recording.race_recorder import RaceRecorder, RaceRecordingBundle


@dataclass(frozen=True)
class StepResult:
    """Output of a single perception + control + overlay step."""

    lane: LaneEstimate
    command: ControlCommand
    overlay_image: np.ndarray
    processing_ms: float


@dataclass(frozen=True)
class PipelineRunSummary:
    """Aggregate metrics produced after running AutonomousPipeline over a backend."""

    source_path: str
    profile_name: str
    total_frames: int
    tracked_frames: int
    coasting_frames: int
    lost_frames: int
    detection_rate_pct: float
    avg_fps: float
    avg_latency_ms: float
    max_latency_ms: float
    wheel_min: float
    wheel_max: float
    speed_min: float
    speed_max: float
    bundle: RaceRecordingBundle | None


class AutonomousPipeline:
    """Runs LaneDetector -> PidSpeedController -> OverlayRenderer over any CarBackend."""

    def __init__(
        self,
        detector: LaneDetector,
        controller: PidSpeedController,
        renderer: OverlayRenderer,
        mapper: TrackMapper | None = None,
        city: CityDriver | None = None,
        sensor: ObjectSensor | None = None,
    ) -> None:
        if (city is None) != (sensor is None):
            raise ValueError("The city driver needs an object sensor, and the sensor a driver")
        self._city = city
        self._sensor = sensor
        self._mapper = mapper
        self._detector = detector
        self._controller = controller
        self._renderer = renderer

    @property
    def detector(self) -> LaneDetector:
        return self._detector

    @property
    def controller(self) -> PidSpeedController:
        return self._controller

    @property
    def renderer(self) -> OverlayRenderer:
        return self._renderer

    def step(self, packet: FramePacket, fps: float = 0.0) -> StepResult:
        """Execute one full perception + PID + overlay pass without mutating packet.image."""
        t0 = time.perf_counter()
        lane, command = self._decide(packet)
        overlay = self._renderer.render(
            packet.image,
            lane,
            command,
            fps=fps,
            profile_name=lane.profile_name,
            track_map=self._track_map(),
            note=self._note(),
        )
        processing_ms = (time.perf_counter() - t0) * 1000.0
        return StepResult(
            lane=lane,
            command=command,
            overlay_image=overlay,
            processing_ms=processing_ms,
        )

    def _decide(self, packet: FramePacket) -> tuple[LaneEstimate, ControlCommand]:
        lane = self._detector.detect(packet)
        hint = None
        if self._mapper is not None:
            h, w = packet.image.shape[:2]
            hint = self._mapper.update(lane, packet.timestamp, (w, h), packet.image)
        if self._city is None or self._sensor is None:
            command = self._controller.compute(lane, packet.timestamp, hint)
        else:
            self._city.observe(self._sensor.look(packet, lane), packet.timestamp)
            lane = self._city.shift_lane(lane, (packet.image.shape[1], packet.image.shape[0]))
            command = self._city.limit(self._controller.compute(lane, packet.timestamp, hint))
            self._controller.note_sent(command)
            self._city.note_sent(command, packet.timestamp)
        if self._mapper is not None:
            self._mapper.note_sent(command)
        return lane, command

    def _note(self) -> str | None:
        return self._city.decision.reason if self._city is not None else None

    def _track_map(self) -> dict[str, Any] | None:
        return self._mapper.snapshot() if self._mapper is not None else None

    def run(
        self,
        backend: CarBackend,
        recorder: RaceRecorder | None = None,
        on_step: Callable[[FramePacket, StepResult], bool] | None = None,
        source_path: str = "",
    ) -> PipelineRunSummary:
        """Drive the pipeline over backend frames until EOF, stop callback, or error."""
        self._detector.reset()
        self._controller.reset()
        if self._mapper is not None:
            self._mapper.reset()
        if self._city is not None:
            self._city.reset()

        total = 0
        tracked = 0
        coasting = 0
        lost = 0
        latencies: list[float] = []
        wheel_min = 100.0
        wheel_max = 0.0
        speed_min = 100.0
        speed_max = 0.0
        ema_fps = 0.0
        bundle: RaceRecordingBundle | None = None

        if recorder is not None:
            recorder.start()

        loop_start = time.perf_counter()
        loop_end: float | None = None
        try:
            while True:
                packet = backend.read_frame()
                if packet is None:
                    break

                t0 = time.perf_counter()
                lane, command = self._decide(packet)
                # Actuate FIRST: in live driving, overlay rendering runs strictly after/decoupled from control.
                backend.send_command(command)
                overlay = self._renderer.render(
                    packet.image,
                    lane,
                    command,
                    fps=ema_fps,
                    profile_name=lane.profile_name,
                    track_map=self._track_map(),
                    note=self._note(),
                )
                processing_ms = (time.perf_counter() - t0) * 1000.0
                result = StepResult(
                    lane=lane,
                    command=command,
                    overlay_image=overlay,
                    processing_ms=processing_ms,
                )

                inst_fps = 1000.0 / max(result.processing_ms, 0.001)
                ema_fps = inst_fps if total == 0 else (0.2 * inst_fps + 0.8 * ema_fps)

                if recorder is not None:
                    # Both images are unaliased per loop iteration (fresh read + fresh overlay copy)
                    recorder.record(packet, result.overlay_image, result.command, copy_images=False)

                total += 1
                if result.lane.status == TrackingStatus.TRACKING:
                    tracked += 1
                elif result.lane.status == TrackingStatus.COASTING:
                    coasting += 1
                else:
                    lost += 1

                latencies.append(result.processing_ms)
                wheel_min = min(wheel_min, result.command.wheel)
                wheel_max = max(wheel_max, result.command.wheel)
                speed_min = min(speed_min, result.command.speed)
                speed_max = max(speed_max, result.command.speed)

                if on_step is not None and not on_step(packet, result):
                    break
            loop_end = time.perf_counter()
        finally:
            if loop_end is None:
                loop_end = time.perf_counter()
            backend.emergency_stop()
            if recorder is not None:
                bundle = recorder.close()

        loop_elapsed = max(loop_end - loop_start, 1e-6)
        avg_fps = total / loop_elapsed if total > 0 else 0.0
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
        max_lat = max(latencies) if latencies else 0.0
        det_pct = ((tracked + coasting) / total * 100.0) if total > 0 else 0.0
        if total == 0:
            wheel_min = wheel_max = 50.0
            speed_min = speed_max = 0.0

        return PipelineRunSummary(
            source_path=source_path,
            profile_name=self._detector.profile_name,
            total_frames=total,
            tracked_frames=tracked,
            coasting_frames=coasting,
            lost_frames=lost,
            detection_rate_pct=det_pct,
            avg_fps=avg_fps,
            avg_latency_ms=avg_lat,
            max_latency_ms=max_lat,
            wheel_min=wheel_min,
            wheel_max=wheel_max,
            speed_min=speed_min,
            speed_max=speed_max,
            bundle=bundle,
        )
