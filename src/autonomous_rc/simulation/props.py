"""Pictures of the things that stand in the simulated city, drawn in code (BGRA)."""

from __future__ import annotations

from functools import lru_cache
import math

import cv2
import numpy as np

_RED, _WHITE, _BLACK, _BLUE = (40, 40, 205, 255), (245, 245, 245, 255), (25, 25, 25, 255), (190, 95, 20, 255)
_S = 200  # pixels of a sign face


def _polygon(corners: int, radius: float, turn: float) -> np.ndarray:
    a = np.arange(corners) * 2.0 * math.pi / corners + turn
    return np.round(np.column_stack([_S / 2 + radius * np.cos(a), _S / 2 + radius * np.sin(a)])).astype(np.int32)


def _text(face: np.ndarray, text: str, height: int, color: tuple[int, ...], y: int = _S // 2) -> None:
    font, thick = cv2.FONT_HERSHEY_DUPLEX, max(3, height // 7)
    (_, h), _ = cv2.getTextSize(text, font, 1.0, thick)
    scale = height / h
    (w, h), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(face, text, ((_S - w) // 2, y + h // 2), font, scale, color, thick, cv2.LINE_AA)


@lru_cache(maxsize=None)
def sign_face(name: str, value: int = 0) -> np.ndarray:
    """Face of a sign without its pole: stop, speed_limit, end_limit, warning, parking."""
    face = np.zeros((_S, _S, 4), np.uint8)
    middle, r = (_S // 2, _S // 2), _S // 2 - 3
    if name == "stop":
        cv2.fillPoly(face, [_polygon(8, r, math.pi / 8)], _WHITE, cv2.LINE_AA)
        cv2.fillPoly(face, [_polygon(8, r - 9, math.pi / 8)], _RED, cv2.LINE_AA)
        _text(face, "STOP", 52, _WHITE)
    elif name == "speed_limit":
        cv2.circle(face, middle, r, _RED, -1, cv2.LINE_AA)
        cv2.circle(face, middle, r - 22, _WHITE, -1, cv2.LINE_AA)
        _text(face, str(value), 72, _BLACK)
    elif name == "end_limit":
        cv2.circle(face, middle, r, _BLACK, -1, cv2.LINE_AA)
        cv2.circle(face, middle, r - 6, _WHITE, -1, cv2.LINE_AA)
        for k in (-24, 0, 24):
            cv2.line(face, (45 + k, 155 + k // 2), (155 + k, 45 + k // 2), _BLACK, 7, cv2.LINE_AA)
    elif name == "warning":
        cv2.fillPoly(face, [np.array([[100, 8], [194, 178], [6, 178]])], _RED, cv2.LINE_AA)
        cv2.fillPoly(face, [np.array([[100, 46], [160, 158], [40, 158]])], _WHITE, cv2.LINE_AA)
        _text(face, "!", 66, _BLACK, 118)
    elif name == "parking":
        cv2.rectangle(face, (6, 6), (_S - 7, _S - 7), _BLUE, -1)
        _text(face, "P", 110, _WHITE)
    else:
        raise ValueError(f"No drawing for a sign called '{name}'")
    face.setflags(write=False)
    return face


def on_pole(face: np.ndarray) -> np.ndarray:
    """The face on a pole as long as the face is high."""
    h, w = face.shape[:2]
    out = np.zeros((2 * h, w, 4), np.uint8)
    cv2.rectangle(out, (w // 2 - w // 40, h // 2), (w // 2 + w // 40, 2 * h - 1), (120, 120, 120, 255), -1)
    alpha = face[:, :, 3:].astype(np.float32) / 255.0
    out[:h] = (face * alpha + out[:h] * (1.0 - alpha)).astype(np.uint8)
    out[:h, :, 3] = np.maximum(face[:, :, 3], out[:h, :, 3])
    return out


@lru_cache(maxsize=None)
def person(shirt: tuple[int, int, int] = (60, 60, 200)) -> np.ndarray:
    """A plastic figure, 3 : 7.5."""
    out = np.zeros((300, 120, 4), np.uint8)
    skin, trousers = (150, 190, 235, 255), (130, 80, 40, 255)
    cv2.rectangle(out, (34, 175), (57, 292), trousers, -1)
    cv2.rectangle(out, (63, 175), (86, 292), trousers, -1)
    cv2.rectangle(out, (30, 88), (90, 185), (*shirt, 255), -1)
    for x in (12, 92):
        cv2.rectangle(out, (x, 92), (x + 16, 165), (*shirt, 255), -1)
        cv2.circle(out, (x + 8, 172), 9, skin, -1, cv2.LINE_AA)
    cv2.circle(out, (60, 50), 32, skin, -1, cv2.LINE_AA)
    cv2.ellipse(out, (60, 42), (34, 32), 0, 180, 360, (30, 50, 80, 255), -1, cv2.LINE_AA)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=None)
def box(color: tuple[int, int, int] = (40, 120, 235)) -> np.ndarray:
    """A toy block with two light stripes."""
    out = np.full((100, 100, 4), (*color, 255), np.uint8)
    for y in (22, 62):
        cv2.rectangle(out, (0, y), (99, y + 14), _WHITE, -1)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=None)
def car_back(color: tuple[int, int, int] = (60, 160, 60)) -> np.ndarray:
    """A small car seen from behind."""
    out = np.zeros((90, 130, 4), np.uint8)
    for x in (8, 98):
        cv2.rectangle(out, (x, 55), (x + 24, 89), _BLACK, -1)
    cv2.rectangle(out, (4, 34), (125, 74), (*color, 255), -1)
    cv2.fillPoly(out, [np.array([[26, 4], [104, 4], [116, 36], [14, 36]])], (*color, 255), cv2.LINE_AA)
    cv2.fillPoly(out, [np.array([[33, 10], [97, 10], [105, 32], [25, 32]])], (90, 70, 50, 255), cv2.LINE_AA)
    for x in (8, 104):
        cv2.rectangle(out, (x, 42), (x + 17, 54), _RED, -1)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=None)
def light(green: bool) -> np.ndarray:
    """A traffic light shown full screen on a phone, 1 : 2."""
    out = np.full((280, 140, 4), (18, 18, 18, 255), np.uint8)
    for y, color, on in ((80, (50, 50, 255), not green), (200, (90, 230, 60), green)):
        cv2.circle(out, (70, y), 48, (*(color if on else (50, 50, 50)), 255), -1, cv2.LINE_AA)
    out.setflags(write=False)
    return out
