"""Everything slow (overlay, JPEG, disk), on its own thread behind a drop-oldest queue.

The control loop only calls publish(), which appends a reference and returns.
"""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass, field, replace
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import ControlCommand, FramePacket, VideoMetadata
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.perception.types import LaneEstimate
from autonomous_rc.recording.race_recorder import RaceRecorder

LOG = logging.getLogger(__name__)
VIEWS = ("overlay", "raw")
STREAM_MAX_WIDTH = 854
STREAM_MAX_FPS = 30.0
JPEG_QUALITY = 70
MAX_QUEUED_RECORD_FRAMES = 40
META_FILE = "run_meta.json"
DIAGNOSTICS_FILE = "diagnostics.csv"
# Per frame, ms: wait + decode, colour conversion, wait for the control thread, detector, PID, UDP send.
TIMING_KEYS = ("grab_ms", "convert_ms", "queue_ms", "perceive_ms", "control_ms", "send_ms")
DIAGNOSTICS_HEADER = (
    "frame", "wall_time", "state", "lane", "confidence", "lateral_error", "edge_bias", "preview_heading",
    "detect_ms", "frame_age_ms", "send_failures_total", "fps",
    *TIMING_KEYS,
)


def encode_jpeg(image: np.ndarray, max_width: int = STREAM_MAX_WIDTH, quality: int = JPEG_QUALITY) -> bytes:
    """JPEG bytes of a picture, shrunk to max_width if it is wider."""
    h, w = image.shape[:2]
    if w > max_width:
        image = cv2.resize(image, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


@dataclass(frozen=True)
class Diagnostics:
    """Loop facts of one frame, already known to the control thread."""

    wall_time: float  # any monotonic clock, seconds
    state: str
    detect_ms: float
    frame_age_ms: float | None
    send_failures_total: int | None
    timing: dict[str, float | None] = field(default_factory=dict)  # TIMING_KEYS


@dataclass(frozen=True)
class ViewFrame:
    """One picture with everything the page and the recorder show about it."""

    packet: FramePacket
    lane: LaneEstimate
    command: ControlCommand
    fps: float
    record_time: float | None  # None: show only, do not record
    diag: Diagnostics | None = None
    track_map: dict[str, Any] | None = None  # TrackMapper.snapshot(), for the mini-map


def marks(frame: ViewFrame, known_map: int | None = None) -> dict[str, Any]:
    """Everything the browser draws over the picture, in pixels of the original frame.

    known_map: revision of the map lines the browser already has; they are left out then.
    """
    lane, h, w = frame.lane, *frame.packet.image.shape[:2]

    def line(points: Any) -> list[list[int]]:
        return [[int(x), int(y)] for x, y in points]

    data: dict[str, Any] = {
        "size": [w, h],
        "lane": lane.status.value,
        "left": line(lane.left_border_points),
        "right": line(lane.right_border_points),
        "center": line(lane.centerline_points) if lane.valid else [],
        "look": line([lane.lookahead_point]) if lane.valid and lane.lookahead_point is not None else [],
        "preview": line([lane.preview_point]) if lane.valid and lane.preview_point is not None else [],
    }
    if frame.track_map is not None:
        shown = ("rev", "state", "pose", "closed")
        if frame.track_map["rev"] != known_map:
            shown += ("left", "right", "line")
        data["map"] = {key: frame.track_map[key] for key in shown}
    return data


class ViewPublisher:
    """Latest-frame JPEG hub plus the optional three-artifact recorder."""

    def __init__(self, cfg: AppConfig, runs_dir: Path) -> None:
        self._cfg = cfg
        self._runs_dir = runs_dir
        self._renderer = OverlayRenderer(cfg.overlay)
        self._cond = threading.Condition()
        self._items: deque[tuple[str, Any]] = deque()
        self._queued_frames = 0
        self._latest: ViewFrame | None = None
        self._viewers = dict.fromkeys(VIEWS, 0)
        self._jpeg: dict[str, tuple[int, bytes]] = {}
        self._jpeg_frame: ViewFrame | None = None  # what the pictures in _jpeg show
        self._wake = False
        self._closed = False
        self._last_encode = 0.0
        self._recorder: RaceRecorder | None = None
        self._rec_idx = 0
        self._diag: dict[int, tuple[Any, ...]] = {}  # rows of the current recording by frame index
        self._offered = 0  # control thread: frames handed over since begin_recording()
        self.recording = False
        self.recording_error: str | None = None
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name="web-view-publisher", daemon=True)
        self._thread.start()

    # --- control thread: constant time, never waits on a client or the disk ---
    def publish(self, frame: ViewFrame) -> None:
        with self._cond:
            self._latest = frame
            if frame.record_time is not None:
                self._items.append(("frame", frame))
                self._offered += 1
                self._queued_frames += 1
                if self._queued_frames > MAX_QUEUED_RECORD_FRAMES:
                    for i, (kind, _) in enumerate(self._items):
                        if kind == "frame":
                            del self._items[i]
                            break
                    self._queued_frames -= 1
                    self.dropped += 1
            self._wake = True
            self._cond.notify_all()

    def begin_recording(self, run_name: str, meta: VideoMetadata) -> None:
        self._offered = 0
        self._put("begin", (run_name, meta))

    def end_recording(self, run_meta: dict[str, Any]) -> None:
        self._put("end", {**run_meta, "record_dropped": self._offered})  # minus the written ones, see _end()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)

    def _put(self, kind: str, value: Any) -> None:
        with self._cond:
            self._items.append((kind, value))
            self._wake = True
            self._cond.notify_all()

    # --- viewer threads ---
    def add_viewer(self, view: str) -> None:
        with self._cond:
            self._viewers[view] += 1
            self._wake = True
            self._cond.notify_all()

    def remove_viewer(self, view: str) -> None:
        with self._cond:
            self._viewers[view] -= 1

    def next_jpeg(self, view: str, last_seq: int, timeout: float) -> tuple[int, bytes] | None:
        """Newest JPEG after last_seq (skipping everything in between), or None on timeout/close."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._closed or self._jpeg.get(view, (0, b""))[0] > last_seq, timeout=timeout
            )
            item = self._jpeg.get(view)
            return item if item is not None and item[0] > last_seq else None

    def next_marked(self, last_seq: int, timeout: float) -> tuple[int, bytes, ViewFrame] | None:
        """As next_jpeg("raw"), with the frame it shows, for a browser that draws the marks itself."""
        item = self.next_jpeg("raw", last_seq, timeout)
        with self._cond:
            current = self._jpeg.get("raw")
            if item is None or current is None or self._jpeg_frame is None:
                return None
            return (*current, self._jpeg_frame)

    @property
    def closed(self) -> bool:
        return self._closed

    # --- publisher thread ---
    def _run(self) -> None:
        shown: ViewFrame | None = None
        seq = 0
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._wake or self._closed, timeout=0.5)
                self._wake = False
                items = list(self._items)
                self._items.clear()
                self._queued_frames = 0
                latest = self._latest
                views = [v for v in VIEWS if self._viewers[v] > 0]
                closed = self._closed
            rendered: tuple[ViewFrame, np.ndarray] | None = None
            for kind, value in items:
                try:
                    if kind == "begin":
                        self._begin(*value)
                    elif kind == "end":
                        self._end(value)
                    elif self._recorder is not None:
                        rendered = (value, self._render(value))
                        stamped = replace(value.packet, timestamp=value.record_time, frame_idx=self._rec_idx)
                        self._recorder.record(stamped, rendered[1], value.command, copy_images=False)
                        self._diag[self._rec_idx] = self._diagnostics_row(value)
                        self._rec_idx += 1
                except Exception as exc:  # recording trouble must never reach the control loop
                    LOG.warning("recording failed: %s", exc)
                    self.recording_error = str(exc)
                    self._end({})
            if closed:
                self._end({})
                with self._cond:
                    self._cond.notify_all()
                return
            missing = [v for v in views if v not in self._jpeg]
            due = time.monotonic() - self._last_encode >= 0.9 / STREAM_MAX_FPS
            if latest is None or not views or not (missing or (latest is not shown and due)):
                continue
            try:
                jpegs = {}
                for view in views:
                    if view == "raw":
                        image = latest.packet.image
                    elif rendered is not None and rendered[0] is latest:
                        image = rendered[1]
                    else:
                        image = self._render(latest)
                    jpegs[view] = encode_jpeg(image)
            except Exception as exc:
                LOG.warning("view rendering failed: %s", exc)
                continue
            shown = latest
            self._last_encode = time.monotonic()
            seq += 1
            with self._cond:
                self._jpeg = {v: (seq, data) for v, data in jpegs.items()}
                self._jpeg_frame = shown
                self._cond.notify_all()

    def _render(self, frame: ViewFrame) -> np.ndarray:
        return self._renderer.render(
            frame.packet.image,
            frame.lane,
            frame.command,
            fps=frame.fps,
            profile_name=frame.lane.profile_name,
            track_map=frame.track_map,
        )

    @staticmethod
    def _diagnostics_row(frame: ViewFrame) -> tuple[Any, ...]:
        lane, d = frame.lane, frame.diag
        age = d.frame_age_ms if d is not None else None
        timing = [d.timing.get(key) if d is not None else None for key in TIMING_KEYS]
        return (
            d.wall_time if d is not None else frame.record_time,
            d.state if d is not None else "",
            lane.status.value,
            f"{lane.confidence:.3f}",
            f"{lane.lateral_error:.4f}",
            f"{lane.edge_bias:.4f}",
            f"{lane.preview_heading:.4f}",
            f"{d.detect_ms:.2f}" if d is not None else "",
            f"{age:.1f}" if age is not None and math.isfinite(age) else "",
            d.send_failures_total if d is not None and d.send_failures_total is not None else "",
            f"{frame.fps:.2f}",
            *(f"{ms:.2f}" if ms is not None else "" for ms in timing),
        )

    def _write_diagnostics(self, run_dir: Path) -> None:
        """One row per telemetry.csv row. The recorder may have dropped frames, so its file decides."""
        with (run_dir / "telemetry.csv").open(newline="", encoding="utf-8") as fh:
            frames = [int(row["frame"]) for row in csv.DictReader(fh)]
        start = self._diag[frames[0]][0] if frames else 0.0
        with (run_dir / DIAGNOSTICS_FILE).open("w", newline="", encoding="utf-8") as fh:
            out = csv.writer(fh)
            out.writerow(DIAGNOSTICS_HEADER)
            for frame in frames:
                wall, *rest = self._diag[frame]
                out.writerow((frame, f"{wall - start:.6f}", *rest))

    def _begin(self, run_name: str, meta: VideoMetadata) -> None:
        self._end({})
        self._rec_idx = 0
        self._diag = {}
        self.recording_error = None
        cfg = replace(self._cfg.recorder, mode="live_drop_oldest", output_dir=str(self._runs_dir))
        recorder = RaceRecorder(cfg, width=meta.width, height=meta.height, fps=meta.fps, run_name=run_name)
        recorder.start()
        self._recorder = recorder
        self.recording = True

    def _end(self, run_meta: dict[str, Any]) -> None:
        recorder, self._recorder = self._recorder, None
        self.recording = False
        if recorder is None:
            return
        try:
            bundle = recorder.close()
            self._write_diagnostics(bundle.run_dir)
            if run_meta:
                run_meta["record_dropped"] -= bundle.frames_written
                path = bundle.run_dir / META_FILE
                path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as exc:
            LOG.warning("closing the recording failed: %s", exc)
            self.recording_error = str(exc)
