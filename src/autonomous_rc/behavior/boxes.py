"""From a box in the picture to a thing on the road: how far away, and how far beside the middle line."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from autonomous_rc.behavior.sign_set import Sign
from autonomous_rc.behavior.types import Meaning, Sighting
from autonomous_rc.core.types import FramePacket
from autonomous_rc.mapping.visual_odometry import Lens
from autonomous_rc.perception.types import LaneEstimate

_LINE_REACH_M = 0.35  # the seen middle line is prolonged straight on at most this far


@dataclass(frozen=True)
class Box:
    name: str  # of a sign in the user's set, or a Meaning such as "person"
    x1: float
    y1: float
    x2: float
    y2: float


class BoxReader:
    """Knows the lens, the height of the camera and the real size of the signs."""

    def __init__(self, lens: Lens, camera_height_m: float, signs: Sequence[Sign] = ()) -> None:
        self._lens, self._height = lens, camera_height_m
        self._signs: Mapping[str, Sign] = {s.name: s for s in signs}

    def read(self, boxes: Sequence[Box], packet: FramePacket, lane: LaneEstimate) -> list[Sighting]:
        size = packet.image.shape[1], packet.image.shape[0]
        out = []
        for box in boxes:
            sign = self._signs.get(box.name)
            meaning = sign.meaning if sign is not None else Meaning(box.name)
            middle = 0.5 * (box.y1 + box.y2)
            points = np.array([[box.x1, middle], [box.x2, middle], [0.5 * (box.x1 + box.x2), box.y2]])
            right, down = self._lens.tangents(points, *size)
            span = max(float(right[1] - right[0]), 1e-4)
            if sign is not None:
                ahead = sign.width_m / span  # on a pole: only the known width tells the distance
            elif down[2] > 0.02:
                ahead = self._height / float(down[2])  # it stands on the floor
            else:
                continue  # its foot is not on the floor in front of the car
            side = 0.5 * float(right[0] + right[1]) * ahead
            out.append(Sighting(meaning, ahead, side - self._line_at(ahead, lane, size), packet.timestamp, span * ahead, sign.value if sign is not None else None))
        return out

    def _line_at(self, ahead: float, lane: LaneEstimate, size: tuple[int, int]) -> float:
        """Where the middle line is at this distance, metres right of the camera."""
        if not lane.valid or len(lane.centerline_points) < 2:
            return 0.0
        right, down = self._lens.tangents(np.array(lane.centerline_points, dtype=float), *size)
        good = down > 0.05
        if np.count_nonzero(good) < 2:
            return 0.0
        z = self._height / down[good]
        x = right[good] * z
        slope, start = np.polyfit(z, x, 1)
        return float(start + slope * min(ahead, float(z.max()) + _LINE_REACH_M))


def yolo_detector(weights: str, reader: BoxReader, *, picture_px: int = 960, confidence: float = 0.4) -> Any:
    """A function for AsyncSensor that runs a YOLO model, on the GPU if there is one."""
    import torch
    from ultralytics import YOLO

    model = YOLO(weights)
    device: int | str = 0 if torch.cuda.is_available() else "cpu"

    def detect(packet: FramePacket, lane: LaneEstimate) -> list[Sighting]:
        result = model.predict(packet.image, imgsz=picture_px, conf=confidence, device=device, half=device == 0, verbose=False)[0]
        boxes = [Box(result.names[int(k)], *map(float, xyxy)) for k, xyxy in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist())]
        return reader.read(boxes, packet, lane)

    return detect
