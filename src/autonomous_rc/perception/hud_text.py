"""Text for the overlay: a smooth font where OpenCV has one (5.x), the old stroke font otherwise."""

from __future__ import annotations

import cv2
import numpy as np

Color = tuple[int, int, int]
INK: Color = (249, 245, 241)  # BGR, the colours of the web cockpit
DIM: Color = (187, 167, 154)
YELLOW: Color = (24, 197, 245)
ORANGE: Color = (47, 122, 255)
GREEN: Color = (127, 209, 70)
RED: Color = (43, 32, 229)
PANEL: Color = (20, 14, 11)

_FACE = cv2.FontFace("sans") if hasattr(cv2, "FontFace") else None
_STROKE = cv2.FONT_HERSHEY_SIMPLEX


def put_text(
    image: np.ndarray, text: str, org: tuple[int, int], size: float, color: Color, *, bold: bool = False
) -> None:
    """Draw `text` with its baseline at `org`; `size` is the font height in pixels."""
    if _FACE is not None:
        cv2.putText(image, text, org, color, _FACE, max(8, round(size)), 700 if bold else 400)
    else:
        cv2.putText(image, text, org, _STROKE, size / 32.0, color, 2 if bold and size > 18 else 1, cv2.LINE_AA)


def text_width(text: str, size: float, *, bold: bool = False) -> int:
    if _FACE is not None:
        box = cv2.getTextSize((4096, 256), text, (0, 0), _FACE, max(8, round(size)), 700 if bold else 400)
        return int(box[0] + box[2])
    return int(cv2.getTextSize(text, _STROKE, size / 32.0, 2 if bold and size > 18 else 1)[0][0])
