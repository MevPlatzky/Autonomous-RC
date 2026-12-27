"""Racing line and speed profile inside the usable corridor of a closed road map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autonomous_rc.config import MappingConfig
from autonomous_rc.control.car_model import CarModel, CarParams
from autonomous_rc.mapping.geometry import curvature, smooth, tangents
from autonomous_rc.mapping.road_map import RoadMap

_STEP_BINS = 2  # the line is optimized on every second road bin
_ROUNDS = 6  # re-weighting rounds that press the sharpest bends down to what the car can steer
_STEER_RESERVE = 0.9  # share of the full steering lock the plan may use
_ADMM_STEPS = 120
_MIN_SPEED_MPS = 0.07


@dataclass(frozen=True)
class RacingPlan:
    """Closed racing line; index i of every array is the same place."""

    xy: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray  # 1/m, > 0 left
    speed: np.ndarray  # m/s
    throttle: np.ndarray  # percent that produces this speed
    offset: np.ndarray  # metres left of the lane centre
    s: np.ndarray
    length: float

    def nearest(self, xy: np.ndarray) -> int:
        return int(np.argmin(np.sum((self.xy - xy) ** 2, axis=1)))


def plan_line(road: RoadMap, car: CarParams, cfg: MappingConfig) -> RacingPlan:
    """Minimum-curvature line (wide entry, apex, wide exit) with its speed profile."""
    left, right = road.usable(0.5 * cfg.car_width_m + cfg.safety_margin_m)
    index = np.arange(0, len(road.s) - (len(road.s) % _STEP_BINS), _STEP_BINS)
    center, normal = road.center[index], road.normal[index]
    offset = _minimum_curvature(center, normal, -right[index], left[index], car)
    n = len(road.s)
    # Back to one value per road bin.
    full = np.interp(np.arange(n), index, offset, period=n)
    full = np.clip(smooth(full, 1, closed=True), -right, left)
    xy = road.center + full[:, None] * road.normal
    kappa = smooth(curvature(smooth(xy, 1, closed=True)), 2, closed=True)
    step = np.hypot(*(np.roll(xy, -1, axis=0) - xy).T)
    t = tangents(xy, closed=True)
    speed, throttle = _speed_profile(kappa, step, car, cfg)
    return RacingPlan(
        xy=xy,
        heading=np.arctan2(t[:, 1], t[:, 0]),
        curvature=kappa,
        speed=speed,
        throttle=throttle,
        offset=full,
        s=np.concatenate([[0.0], np.cumsum(step[:-1])]),
        length=float(step.sum()),
    )


def _minimum_curvature(
    center: np.ndarray, normal: np.ndarray, low: np.ndarray, high: np.ndarray, car: CarParams
) -> np.ndarray:
    """Offsets d within [low, high] that minimize the weighted squared bending of center + d * normal."""
    n = len(center)
    eye = np.eye(n)
    second = np.roll(eye, 1, axis=1) - 2.0 * eye + np.roll(eye, -1, axis=1)
    first = np.roll(eye, 1, axis=1) - eye
    parts = [second * normal[:, k] for k in (0, 1)]
    rest = [second @ center[:, k] for k in (0, 1)]
    weight = np.ones(n)
    offset = np.zeros(n)
    dual = np.zeros(n)
    for _ in range(_ROUNDS):
        hessian = 1e-3 * first.T @ first
        gradient = np.zeros(n)
        for a, b in zip(parts, rest):
            hessian += a.T @ (weight[:, None] * a)
            gradient += a.T @ (weight * b)
        # ADMM: alternate between the unconstrained optimum and the box [low, high].
        rho = 0.02 * float(np.mean(np.diag(hessian)))
        inverse = np.linalg.inv(hessian + rho * eye)
        dual[:] = 0.0
        for _ in range(_ADMM_STEPS):
            free = inverse @ (rho * (offset - dual) - gradient)
            offset = np.clip(free + dual, low, high)
            dual += free - offset
        kappa = curvature(center + offset[:, None] * normal)
        limit = _STEER_RESERVE * np.where(kappa > 0.0, car.curvature_left, car.curvature_right)
        weight = np.clip(weight * np.clip(np.abs(kappa) / limit, 0.7, 2.0) ** 2, 1.0, 100.0)
        weight = smooth(weight, 1, closed=True)
    return offset


def _speed_profile(
    kappa: np.ndarray, step: np.ndarray, car: CarParams, cfg: MappingConfig
) -> tuple[np.ndarray, np.ndarray]:
    lock = np.minimum(np.abs(kappa) / np.where(kappa > 0.0, car.curvature_left, car.curvature_right), 1.0)
    model = CarModel(car)
    reachable = np.array([model.steady_speed(cfg.max_throttle, float(x)) for x in lock])
    speed = np.minimum(np.sqrt(cfg.lateral_accel_mps2 / np.maximum(np.abs(kappa), 1e-3)), cfg.max_speed_mps)
    speed = np.maximum(np.minimum(speed, reachable), _MIN_SPEED_MPS)
    n = len(speed)
    # Two rounds because the end of the loop constrains its beginning.
    for i in range(2 * n - 1, -1, -1):
        ahead = speed[(i + 1) % n]
        speed[i % n] = min(speed[i % n], np.sqrt(ahead**2 + 2.0 * cfg.brake_mps2 * step[i % n]))
    for i in range(2 * n):
        before = speed[(i - 1) % n]
        speed[i % n] = min(speed[i % n], np.sqrt(before**2 + 2.0 * cfg.accel_mps2 * step[(i - 1) % n]))
    # Inverse car model: speed lag, rolling friction, and tyre drag that grows with the steering.
    change = (np.roll(speed, -1) - np.roll(speed, 1)) / (step + np.roll(step, 1)) * speed
    demand = speed + car.speed_tau_s * change + car.static_drag_mps + lock * car.steer_drag_mps
    wanted = np.array([car.throttle_for(float(x)) for x in smooth(demand, 1, closed=True)])
    throttle = np.clip(wanted, 1.0, cfg.max_throttle)
    return speed, throttle
