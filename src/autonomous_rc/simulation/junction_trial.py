"""Simulated drives through the junctions of the city: around one block instead of around the whole ring."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from autonomous_rc.behavior.city_driver import CityDriver
from autonomous_rc.behavior.junction import JunctionTurn
from autonomous_rc.behavior.pose_keeper import RoadPose
from autonomous_rc.config import AppConfig
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.perception.lane_detector import LaneDetector
from autonomous_rc.simulation.backend import SimulatorBackend
from autonomous_rc.simulation.city import JUNCTIONS, build_city_track

_SEEN_M = 0.30  # the junction is announced this far ahead, by a sign or by the learned map


@dataclass(frozen=True)
class JunctionResult:
    turns: int
    laps: float
    exits: int
    max_side_cm: float  # from the middle line of the chosen way


def run_junctions(config: AppConfig, route: str, direction: str, *, seed: int = 0, seconds: float = 25.0) -> JunctionResult:
    """`route` left or right; ccw makes every turn a left turn, cw a right turn."""
    track = build_city_track(route, direction=direction)
    rng = np.random.default_rng(seed)
    config = replace(config, mapping=replace(config.mapping, visual_forward_scale=1.0 + (0.03 * float(rng.normal()) if seed else 0.0)))  # see parking_trial
    backend = SimulatorBackend(config, track=track, sim_cfg=replace(config.simulation, duration_s=seconds), seed=seed, randomize=seed > 0)
    detector, controller, city = LaneDetector(config.perception), PidSpeedController(config.control), CityDriver(config)
    to_right = direction == "cw"
    turn: JunctionTurn | None = None
    turns, last = 0, -1
    with backend:
        while (packet := backend.read_frame()) is not None:
            now, st = packet.timestamp, backend._physics.state
            if turn is None:
                for k, junction in enumerate(JUNCTIONS):
                    dx, dy = junction[0] - st.x_m, junction[1] - st.y_m
                    road = round(st.yaw_rad / (0.5 * math.pi)) * 0.5 * math.pi  # streets are parallel to the edges of the board
                    ahead, left = dx * math.cos(road) + dy * math.sin(road), -dx * math.sin(road) + dy * math.cos(road)
                    if k == last or not 0.20 < ahead < _SEEN_M or abs(left) > 0.09:
                        continue
                    error = rng.normal(0.0, 1.0, 3) * (0.01, 0.005, 0.02) if seed else np.zeros(3)
                    turned = math.remainder(st.yaw_rad - road, 2.0 * math.pi)
                    sign = 1.0 if to_right else -1.0
                    turn = JunctionTurn(config, RoadPose(-ahead + error[0], sign * left + error[1], -sign * turned + error[2]), to_right=to_right)
                    last = k
            command = turn.step(packet.image, now) if turn is not None else None
            lane = detector.detect(packet)
            city.observe((), now)
            if command is None:
                lane = city.shift_lane(lane, (packet.image.shape[1], packet.image.shape[0]))
                command = city.limit(controller.compute(lane, now))
                command = replace(command, speed=min(command.speed, 32.0)) if turn is not None else command
                controller.note_sent(command)
            if turn is not None:
                turn.note_sent(command, now)
                if turn.done:
                    turn, turns = None, turns + 1
                    detector.reset()
                    controller.reset()
            city.note_sent(command, now)
            backend.send_command(command)
    report = backend.build_report()
    return JunctionResult(turns, report.progress_laps, report.off_track_events, round(100.0 * report.max_cte_m, 1))
