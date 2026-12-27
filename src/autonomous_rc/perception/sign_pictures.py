"""Training pictures for a sign detector: the user's signs pasted into real pictures of the car's camera."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import cv2
import numpy as np

from autonomous_rc.behavior.sign_set import Sign

_FOCAL = 0.532  # of the picture width, measured on the real car
_HORIZON = 0.51


@dataclass(frozen=True)
class Label:
    sign: int  # index in the sign set
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    distance_m: float


def paste_signs(background: np.ndarray, signs: Sequence[Sign], rng: np.random.Generator, *, count: int, near_m: float = 0.12, far_m: float = 0.9,
                camera_height_m: float = 0.039) -> tuple[np.ndarray, list[Label]]:
    """A copy of the picture with `count` signs at random distances, turned, dimmed and blurred like the camera would show them."""
    out, labels = background.copy(), []
    h, w = out.shape[:2]
    focal = _FOCAL * w
    for distance in sorted(np.exp(rng.uniform(math.log(near_m), math.log(far_m), count)), reverse=True):
        k = int(rng.integers(len(signs)))
        face = signs[k].picture
        width = focal * signs[k].width_m / distance
        height = width * face.shape[0] / face.shape[1]
        above_floor = rng.uniform(0.3, 1.1) * signs[k].width_m  # lower edge of the face
        cx = rng.uniform(0.05, 0.95) * w
        low = _HORIZON * h + focal * (camera_height_m - above_floor) / distance
        turn = rng.uniform(-0.6, 0.6)  # rad, away from facing the camera
        shrink, lean = math.cos(turn), 0.5 * signs[k].width_m * math.sin(turn) / distance
        half = 0.5 * width * shrink
        left, right = 1.0 + lean, 1.0 - lean
        roll = rng.normal(0.0, 0.04)
        quad = np.array([[-half, -height * left], [half, -height * right], [half, height * (right - 1.0)], [-half, height * (left - 1.0)]])
        quad = quad @ np.array([[math.cos(roll), math.sin(roll)], [-math.sin(roll), math.cos(roll)]]) + (cx, low)
        (x1, y1), (x2, y2) = np.floor(quad.min(axis=0)), np.ceil(quad.max(axis=0))
        seen = (max(x1, 0.0), max(y1, 0.0), min(x2, w - 1.0), min(y2, h - 1.0))
        area = max(0.0, seen[2] - seen[0]) * max(0.0, seen[3] - seen[1])
        if area < 0.6 * (x2 - x1) * (y2 - y1) or min(seen[2] - seen[0], seen[3] - seen[1]) < 6:
            continue
        labels = [b for b in labels if not _covers(seen, b.box)]
        pole = max(1, round(0.05 * width))
        floor_row = min(h - 1, round(_HORIZON * h + focal * camera_height_m / distance))
        shade = rng.uniform(0.55, 1.15)
        cv2.line(out, (round(cx), round(low)), (round(cx), floor_row), tuple(int(c * shade) for c in (120, 120, 120)), pole, cv2.LINE_AA)
        picture = face
        while picture.shape[0] > 3.0 * height and min(picture.shape[:2]) > 8:
            picture = cv2.resize(picture, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        ph, pw = picture.shape[:2]
        warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), np.float32(quad - (x1, y1)))
        patch = cv2.warpPerspective(picture, warp, (int(x2 - x1) + 1, int(y2 - y1) + 1)).astype(np.float32)
        tint = shade * rng.uniform(0.9, 1.1, 3)
        blur = rng.uniform(0.0, 1.2) * w / 1280.0
        if blur > 0.3:
            patch = cv2.GaussianBlur(patch, (0, 0), blur)
        ax, ay, bx, by = (int(v) for v in seen)
        part = patch[ay - int(y1): by - int(y1) + 1, ax - int(x1): bx - int(x1) + 1]
        alpha = part[:, :, 3:] / 255.0
        area_out = out[ay:by + 1, ax:bx + 1]
        area_out[:] = np.clip(part[:, :, :3] * tint * alpha + area_out * (1.0 - alpha), 0, 255).astype(np.uint8)
        labels.append(Label(k, seen, float(distance)))
    noise = rng.normal(0.0, rng.uniform(0.0, 5.0), out.shape)
    out = np.clip(out + noise, 0, 255).astype(np.uint8)
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 95))])[1], cv2.IMREAD_COLOR)
    return out, labels


def _covers(front: tuple[float, float, float, float], back: tuple[float, float, float, float]) -> bool:
    w, h = min(front[2], back[2]) - max(front[0], back[0]), min(front[3], back[3]) - max(front[1], back[1])
    return w > 0 and h > 0 and w * h > 0.4 * (back[2] - back[0]) * (back[3] - back[1])


def yolo_line(label: Label, width: int, height: int) -> str:
    x1, y1, x2, y2 = label.box
    return f"{label.sign} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
