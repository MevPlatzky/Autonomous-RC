"""The user's own signs: a folder with one picture per sign and a list that says what each one means.

The traffic rules only know meanings (behavior.Meaning), so new signs need no new code:

    my_signs/signs.yaml
        signs:
          - {name: stop_playmobil, meaning: stop, picture: stop.jpg, width_cm: 3.5}
          - {name: slow_20, meaning: speed_limit, value: 20, picture: limit20.png, width_cm: 3.0}
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from autonomous_rc.behavior.types import Meaning

SIGN_MEANINGS = (Meaning.STOP, Meaning.SPEED_LIMIT, Meaning.END_LIMIT, Meaning.WARNING, Meaning.PARKING)
_LARGEST_PX = 400


@dataclass(frozen=True)
class Sign:
    name: str
    meaning: Meaning
    picture: np.ndarray  # BGRA, seen straight from the front
    width_m: float
    value: float | None = None


def load_sign_set(folder: str | Path) -> tuple[Sign, ...]:
    """Read `folder`/signs.yaml and its pictures; every mistake is reported with the name of the sign."""
    folder = Path(folder)
    listing = folder / "signs.yaml"
    if not listing.is_file():
        raise FileNotFoundError(f"No signs.yaml in '{folder}'")
    raw = yaml.safe_load(listing.read_text(encoding="utf-8"))
    entries = raw.get("signs") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"'{listing}' needs a list called 'signs'")
    out: list[Sign] = []
    for entry in entries:
        name = str(entry.get("name", "")).strip() if isinstance(entry, dict) else ""
        if not name or any(s.name == name for s in out):
            raise ValueError(f"'{listing}': every sign needs a name of its own (got '{name}')")
        try:
            meaning = Meaning(entry.get("meaning"))
        except ValueError:
            meaning = None
        if meaning not in SIGN_MEANINGS:
            raise ValueError(f"Sign '{name}': meaning must be one of {', '.join(m.value for m in SIGN_MEANINGS)}")
        value, width = entry.get("value"), entry.get("width_cm", 3.5)
        if meaning is Meaning.SPEED_LIMIT and not (isinstance(value, (int, float)) and value > 0):
            raise ValueError(f"Sign '{name}': a speed_limit needs a value above 0")
        if not isinstance(width, (int, float)) or not 0.5 <= width <= 30.0:
            raise ValueError(f"Sign '{name}': width_cm must be between 0.5 and 30")
        out.append(Sign(name, meaning, _read_picture(folder / str(entry.get("picture")), name), width / 100.0, float(value) if value is not None else None))
    return tuple(out)


def drawn_sign_set() -> tuple[Sign, ...]:
    """The signs of the simulator, for trying everything out without own pictures."""
    from autonomous_rc.simulation.props import sign_face  # only here: the driving code does not need the simulator

    limits = tuple(Sign(f"limit_{v}", Meaning.SPEED_LIMIT, sign_face("speed_limit", v), 0.035, float(v)) for v in (20, 30, 50))
    return limits + tuple(Sign(m.value, m, sign_face(m.value), 0.035) for m in SIGN_MEANINGS if m is not Meaning.SPEED_LIMIT)


def _read_picture(path: Path, name: str) -> np.ndarray:
    # imdecode, because cv2.imread cannot open Windows paths with Hebrew letters.
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED) if path.is_file() else None
    if image is None:
        raise ValueError(f"Sign '{name}': cannot read the picture '{path}'")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = _LARGEST_PX / max(image.shape[:2])
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image if image.shape[2] == 4 else _cut_out(image)


def _cut_out(image: np.ndarray) -> np.ndarray:
    """Make the plain background around the sign transparent, starting from the corners of the picture."""
    h, w = image.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        cv2.floodFill(image.copy(), mask, corner, 0, (12,) * 3, (12,) * 3, cv2.FLOODFILL_MASK_ONLY | 4 | 255 << 8)
    background = mask[1:-1, 1:-1] > 0
    if background.mean() > 0.8:  # it ran into the sign: better a square with some background than nothing
        background[:] = False
    alpha = np.where(background, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(alpha)
    return np.dstack([image, alpha])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
