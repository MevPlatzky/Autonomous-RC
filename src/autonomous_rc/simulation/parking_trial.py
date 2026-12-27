"""One simulated parking: drive up to the bay, park backwards, measure where the car ended."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from autonomous_rc.behavior.city_driver import CityDriver
from autonomous_rc.behavior.parking import ParkingState, ReverseParking
from autonomous_rc.behavior.pose_keeper import RoadPose
from autonomous_rc.config import AppConfig
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.perception.lane_detector import LaneDetector
from autonomous_rc.simulation.backend import SimulatorBackend
from autonomous_rc.simulation.city import HALF_ROAD_M, PARKING_BAY, build_city_track

_CORNERS = np.array([[0.055, 0.02], [0.055, -0.02], [-0.018, 0.02], [-0.018, -0.02]])  # of the body, from the rear axle


@dataclass(frozen=True)
class ParkingResult:
    parked: bool  # the whole car is between the lines
    state: str
    seconds: float
    side_cm: float  # middle of the car to the middle line of the bay
    angle_deg: float
    over_line_cm: float  # how far a corner crossed a line of the bay on the way in; 0: never
    sticking_out_cm: float  # part of the car still on the road


def run_parking(config: AppConfig, direction: str, *, seed: int = 0, color: str = "white") -> ParkingResult:
    """`direction` cw has the bay on the right, ccw on the left. The seed sets light and errors of the first estimate."""
    bay = PARKING_BAY
    track = build_city_track("ring", direction=direction, color=color)
    rng = np.random.default_rng(seed)
    # The config's factor belongs to the real lens. The simulated one needs 1; seeds add a calibration error of 3 %.
    scale = 1.0 + (0.03 * float(rng.normal()) if seed else 0.0)
    config = replace(config, mapping=replace(config.mapping, visual_forward_scale=scale))
    backend = SimulatorBackend(config, track=track, sim_cfg=replace(config.simulation, duration_s=30.0), seed=seed, randomize=seed > 0)
    detector, controller, city = LaneDetector(config.perception, profile_name=track.default_profile), PidSpeedController(config.control), CityDriver(config)
    into = np.array([math.cos(bay.into_rad), math.sin(bay.into_rad)])
    on_right = direction == "cw"
    road = bay.into_rad + (0.5 * math.pi if on_right else -0.5 * math.pi)  # direction of driving at the bay
    ahead = np.array([math.cos(road), math.sin(road)])
    mouth = np.array([bay.x_m, bay.y_m])
    parking: ReverseParking | None = None
    started, over, end = 0.0, 0.0, 0
    with backend:
        while (packet := backend.read_frame()) is not None:
            st = backend._physics.state
            place = np.array([st.x_m, st.y_m]) - mouth
            along, side = float(place @ ahead), float(place @ into) + HALF_ROAD_M
            now = packet.timestamp
            if parking is None and -0.20 < along < -0.10 and abs(side) < 0.10:
                # The bay was seen from here; a detector is a little wrong about where it is.
                turned = (st.yaw_rad - road + math.pi) % (2.0 * math.pi) - math.pi
                error = rng.normal(0.0, 1.0, 3) * (0.007, 0.004, 0.02) if seed else np.zeros(3)
                guess = RoadPose(along + error[0], side + error[1], (-turned if on_right else turned) + error[2])
                parking, started = ReverseParking(config, guess, bay_on_right=on_right, bay_depth_m=bay.depth_m), now
            command: ControlCommand | None = parking.step(packet.image, now) if parking is not None else None
            if command is None:
                lane = detector.detect(packet)
                city.observe((), now)
                lane = city.shift_lane(lane, (packet.image.shape[1], packet.image.shape[0]))
                command = city.limit(controller.compute(lane, now))
                command = replace(command, speed=min(command.speed, 30.0)) if parking is not None else command
                controller.note_sent(command)
                city.note_sent(command, now)
            if parking is not None:
                parking.note_sent(command, now)
                body = _corners(st.x_m, st.y_m, st.yaw_rad) - mouth
                inside = body @ into > 0.0
                if inside.any():
                    over = max(over, float((np.abs(body @ ahead)[inside]).max()) - 0.5 * bay.width_m, float((body @ into).max()) - bay.depth_m)
                if parking.state in (ParkingState.DONE, ParkingState.FAILED):
                    end += 1
            backend.send_command(command)
            if end > 25:
                break
        st = backend._physics.state
        seconds = backend.sim_time_s - started - 1.0
    body = _corners(st.x_m, st.y_m, st.yaw_rad) - mouth
    out = max(0.0, -float((body @ into).min()))
    side_m = float(np.mean(body @ ahead))
    angle = (st.yaw_rad - (bay.into_rad + math.pi) + math.pi) % (2.0 * math.pi) - math.pi
    within = out == 0.0 and np.abs(body @ ahead).max() < 0.5 * bay.width_m and (body @ into).max() < bay.depth_m
    return ParkingResult(bool(within) and parking is not None and parking.state is ParkingState.DONE, parking.state.value if parking else "bay not reached",
                         round(seconds, 1), round(100 * side_m, 1), round(math.degrees(angle), 1), round(100 * max(0.0, over), 1), round(100 * out, 1))


def _corners(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x, y]) + _CORNERS @ np.array([[c, s], [-s, c]])
