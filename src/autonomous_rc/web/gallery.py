"""Read-only access to recorded runs: listing, telemetry and server-side decoded playback.

Recordings use the mp4v codec, which browsers cannot play, so frames are decoded with OpenCV.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any

import cv2

from autonomous_rc.web.publisher import META_FILE, encode_jpeg

VIEW_FILES = {"overlay": ("overlay.mp4",), "original": ("original.mp4", "sample.mp4")}
_NAME = re.compile(r"^(?P<label>.+?)_(?P<date>\d{8})_(?P<time>\d{6})(?:_\d+)?$")
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_SIM = re.compile(r"^sim_(?P<track>.+)_(?P<dir>cw|ccw)$")
MAX_CHART_POINTS = 1600
FRAME_HEADER = struct.Struct(">If")  # JPEG length, video time in seconds


class GalleryBusy(Exception):
    """Video decoding is refused while a real car is moving, so the CPU stays with the control loop."""


class Gallery:
    def __init__(self, runs_dir: Path, driving: Callable[[], bool] = lambda: False) -> None:
        self._dir = runs_dir
        self._driving = driving
        self._decode_lock = threading.Lock()  # one thumbnail at a time, however many clients ask
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, float], Any] = {}

    # --- lookup
    def run_dir(self, name: str) -> Path | None:
        """Directory of one run, or None. Only plain direct children of runs/ are reachable."""
        if not _SAFE.match(name) or ".." in name:
            return None
        path = self._dir / name
        try:
            if not path.is_dir() or path.resolve().parent != self._dir.resolve():
                return None
        except OSError:
            return None
        return path if self._views(path) else None

    @staticmethod
    def _views(path: Path) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for view, names in VIEW_FILES.items():
            for name in names:
                file = path / name
                if file.is_file() and file.stat().st_size > 0:
                    found[view] = file
                    break
        return found

    def list_runs(self) -> list[dict[str, Any]]:
        if not self._dir.is_dir():
            return []
        runs = []
        for path in self._dir.iterdir():
            try:
                if self.run_dir(path.name) is not None:
                    runs.append(self.summary(path.name))
            except Exception:  # one damaged folder must not hide the others
                continue
        runs.sort(key=lambda r: r["date"] or "", reverse=True)
        return runs

    def summary(self, name: str) -> dict[str, Any]:
        path = self._dir / name
        views = self._views(path)
        match = _NAME.match(name)
        label, date = name, None
        if match:
            label = match["label"]
            try:
                date = datetime.strptime(match["date"] + match["time"], "%Y%m%d%H%M%S").isoformat()
            except ValueError:
                date = None
        kind, track, direction = "video", label, None
        sim = _SIM.match(label)
        if sim:
            kind, track, direction = "sim", sim["track"], sim["dir"]
        elif label == "live":
            kind, track = "real", None
        elif label.startswith("smoke_test"):
            kind, track = "check", None

        rows = self._telemetry(path)
        meta = self._meta(path)
        try:
            duration = rows[-1][0] - rows[0][0] if len(rows) > 1 else self._video_seconds(next(iter(views.values())))
        except GalleryBusy:
            duration = None
        moving = [r[3] for r in rows if r[3] > 0.0]
        return {
            "name": name,
            "date": date,
            "kind": kind,
            "track": track,
            "direction": direction,
            "duration_s": round(duration, 1) if duration else None,
            "views": list(views),
            "has_telemetry": len(rows) > 1,
            "avg_speed": round(sum(moving) / len(moving), 1) if moving else None,
            "max_speed": round(max(moving), 1) if moving else None,
            "laps": meta.get("laps") if isinstance(meta.get("laps"), int) else None,
            "lap_times": meta.get("lap_times") if isinstance(meta.get("lap_times"), list) else [],
            "lap_source": meta.get("lap_source"),
        }

    def telemetry(self, name: str) -> dict[str, list[float]] | None:
        path = self.run_dir(name)
        if path is None:
            return None
        rows = self._telemetry(path)
        step = max(1, math.ceil(len(rows) / MAX_CHART_POINTS))
        rows = rows[::step]
        return {
            "t": [round(r[0], 2) for r in rows],
            "steer": [round((r[2] - 50.0) * 2.0, 1) for r in rows],
            "speed": [round(r[3], 1) for r in rows],
        }

    # --- video
    def thumbnail(self, name: str) -> bytes | None:
        path = self.run_dir(name)
        if path is None:
            return None
        views = self._views(path)
        file = views.get("overlay") or views["original"]

        def make() -> bytes | None:
            cap = cv2.VideoCapture(str(file))
            try:
                count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                if count > 2:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(count * 0.4))
                ok, image = cap.read()
                return encode_jpeg(image, max_width=480) if ok else None
            finally:
                cap.release()

        return self._decoded(file, "thumb", make)

    def play(self, name: str, view: str, start_s: float, speed: float, still: bool) -> Iterator[bytes] | None:
        """Yield FRAME_HEADER + JPEG chunks paced in real time, or None if there is no such video."""
        path = self.run_dir(name)
        file = self._views(path).get(view) if path is not None else None
        if path is None or file is None:
            return None
        if self._driving():
            raise GalleryBusy
        cap = cv2.VideoCapture(str(file))
        if not cap.isOpened():
            cap.release()
            return None
        # Row i of telemetry.csv belongs to video frame i, so its clock is the true one.
        times = [r[0] for r in self._telemetry(path)]
        return self._frames(cap, self._driving, times, start_s, speed, still)

    @staticmethod
    def _frames(
        cap: Any, driving: Callable[[], bool], times: list[float], start_s: float, speed: float, still: bool
    ) -> Iterator[bytes]:
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if math.isfinite(fps) and fps > 0.0 else 25.0
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if len(times) < 2 or abs(len(times) - count) > max(5, 0.02 * count):
                times = []  # damaged or foreign telemetry: fall back to the nominal frame rate
            t0 = times[0] if times else 0.0

            def time_of(i: int) -> float:
                return times[min(i, len(times) - 1)] - t0 if times else i / fps

            index = 0
            if start_s > 0.0:
                while index < count - 1 and time_of(index) < start_s:
                    index += 1
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            base, wall = time_of(index), time.monotonic()
            while not driving():
                ok, image = cap.read()
                if not ok:
                    return
                t = time_of(index)
                index += 1
                late = (time.monotonic() - wall) - (t - base) / speed
                if late > 0.15 and not still:  # slow client or disk: drop frames, keep real time
                    continue
                if late < 0.0:
                    time.sleep(min(-late, 1.0))
                data = encode_jpeg(image)
                yield FRAME_HEADER.pack(len(data), t) + data
                if still:
                    return
        finally:
            cap.release()

    # --- files
    def _telemetry(self, path: Path) -> list[tuple[float, float, float, float]]:
        file = path / "telemetry.csv"
        if not file.is_file():
            return []

        def parse() -> list[tuple[float, float, float, float]]:
            rows = []
            with file.open(newline="", encoding="utf-8", errors="replace") as fh:
                for raw in csv.reader(line.replace("\0", "") for line in fh):
                    try:
                        t, frame, wheel, speed = (float(v) for v in raw)
                    except ValueError:
                        continue
                    if all(map(math.isfinite, (t, frame, wheel, speed))):
                        rows.append((t, frame, max(0.0, min(100.0, wheel)), max(0.0, min(100.0, speed))))
            return rows

        try:
            return self._cached(file, "csv", parse)
        except (OSError, csv.Error):
            return []

    @staticmethod
    def _meta(path: Path) -> dict[str, Any]:
        try:
            data = json.loads((path / META_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _video_seconds(self, file: Path) -> float | None:
        def probe() -> float | None:
            cap = cv2.VideoCapture(str(file))
            try:
                fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
                return count / fps if fps > 0 and count > 0 else None
            finally:
                cap.release()

        return self._decoded(file, "dur", probe)

    def _decoded(self, file: Path, kind: str, make: Any) -> Any:
        def guarded() -> Any:
            with self._decode_lock:
                if self._driving():
                    raise GalleryBusy
                return make()

        return self._cached(file, kind, guarded)

    def _cached(self, file: Path, kind: str, make: Any) -> Any:
        """Memoize by path and mtime, so a run that is still being written is re-read."""
        key = (f"{kind}:{file}", file.stat().st_mtime)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        value = make()
        with self._lock:
            if len(self._cache) > 400:
                self._cache.clear()
            self._cache[key] = value
        return value
