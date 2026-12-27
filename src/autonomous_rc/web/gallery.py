"""Access to recorded runs: listing, telemetry, server-side decoded playback, attaching overhead films.

Recordings use the mp4v codec, which browsers cannot play, so frames are decoded with OpenCV.
Existing files are never changed; the only thing ever written is a new overhead.<ext>.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import threading
import time
from typing import Any

import cv2

from autonomous_rc.web import sync
from autonomous_rc.web.publisher import META_FILE, encode_jpeg

VIEW_FILES = {"overlay": ("overlay.mp4",), "original": ("original.mp4", "sample.mp4")}
_NAME = re.compile(r"^(?P<label>.+?)_(?P<date>\d{8})_(?P<time>\d{6})(?:_\d+)?$")
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_SIM = re.compile(r"^sim_(?P<track>.+)_(?P<dir>cw|ccw)$")
MAX_CHART_POINTS = 1600
FRAME_HEADER = struct.Struct(">BIf")  # picture (0 = the run, 1 = overhead film), JPEG length, run time in seconds
OVERHEAD_EXTENSIONS = ("mp4", "mov", "m4v", "avi", "mkv", "webm")
MAX_UPLOAD_BYTES = 1024**3
UPLOAD_CHUNK = 256 * 1024
DISK_RESERVE_BYTES = 200 * 1024**2


class GalleryBusy(Exception):
    """Video decoding is refused while a real car is moving, so the CPU stays with the control loop."""


class UploadError(Exception):
    """An overhead film was refused. The code is translated to Hebrew by the UI."""

    def __init__(self, code: str, status: int) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


def overhead_file(path: Path) -> Path | None:
    """The film of this run taken from above: overhead.<ext>, whatever the letter case."""
    for file in sorted(path.iterdir()):
        stem, _, ext = file.name.lower().partition(".")
        if stem == "overhead" and ext in OVERHEAD_EXTENSIONS and file.is_file():
            return file
    return None


class _Follower:
    """Second video of a side-by-side replay. It follows the clock of the first one."""

    def __init__(self, cap: Any, offset: float, start_s: float) -> None:
        self.cap, self._offset, self._pos = cap, offset, -math.inf
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0.0 else 25.0
        self._half_frame = 0.5 / fps
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self._end = (count - 1) / fps if count > 0 else math.inf  # past it the last picture stays
        start = min(start_s + offset, self._end)
        if start > 0.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)

    def at(self, t: float) -> Any:
        """Picture that belongs to run time t, or None if the last one still does."""
        fresh, target = False, min(t + self._offset, self._end)
        while self._pos + self._half_frame < target:  # always at least the first picture
            if not self.cap.grab():
                break
            self._pos = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            fresh = True
        return self.cap.retrieve()[1] if fresh else None


class Gallery:
    """Recorded runs for the browser: list, details and pictures."""

    def __init__(self, runs_dir: Path, driving: Callable[[], bool] = lambda: False) -> None:
        self._dir = runs_dir
        self._driving = driving
        self._decode_lock = threading.Lock()  # one thumbnail at a time, however many clients ask
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, float], Any] = {}
        self._upload_lock = threading.Lock()  # one upload at a time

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
        film = overhead_file(path)
        if film is not None and film.stat().st_size > 0:
            found["overhead"] = film  # last: only the main picture of a run that has nothing else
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
        file = next(iter(views.values()))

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

    def sync_offset(self, name: str) -> dict[str, Any] | None:
        """Seconds to add to the run time to get the time in the overhead film (0 if it cannot be told)."""
        path = self.run_dir(name)
        views = self._views(path) if path is not None else {}
        film = views.pop("overhead", None)
        if path is None or film is None or not views:
            return None
        onboard = views.get("original") or views["overlay"]
        rows = self._telemetry(path)

        def check() -> None:
            if self._driving():
                raise GalleryBusy

        def estimate() -> float | None:
            try:
                above = sync.overhead_start(film, check)
                if above is None:
                    return None
                own = sync.onboard_start(onboard, [r[0] for r in rows], [r[3] for r in rows], check)
                return None if own is None else round(above - own, 2)
            except cv2.error:
                return None

        try:
            offset = self._decoded(film, "sync", estimate)
        except sync.OutOfTime:  # not remembered: a less busy computer may manage next time
            offset = None
        return {"offset": offset or 0.0, "estimated": offset is not None}

    def play(
        self, name: str, view: str, start_s: float, speed: float, still: bool, overhead_offset: float | None = None
    ) -> Iterator[bytes] | None:
        """Yield FRAME_HEADER + JPEG chunks paced in real time, or None if there is no such video.

        With overhead_offset the overhead film comes in the same stream, so both pictures always share
        one clock and stop together.
        """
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
        times = [r[0] for r in self._telemetry(path)] if view != "overhead" else []
        film = self._views(path).get("overhead") if view != "overhead" and overhead_offset is not None else None
        return self._frames(cap, self._driving, times, start_s, speed, still, film, overhead_offset or 0.0)

    @staticmethod
    def _frames(
        cap: Any, driving: Callable[[], bool], times: list[float], start_s: float, speed: float, still: bool,
        film: Path | None = None, offset: float = 0.0,
    ) -> Iterator[bytes]:
        second: _Follower | None = None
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
            if film is not None:
                second = _Follower(cv2.VideoCapture(str(film)), offset, time_of(index))
            base, wall = time_of(index), 0.0
            while not driving():
                ok, image = cap.read()
                if not ok:
                    return
                t = time_of(index)
                index += 1
                wall = wall or time.monotonic()  # opening the files must not count as being late
                late = (time.monotonic() - wall) - (t - base) / speed
                if late > 0.15 and not still:  # slow client or disk: drop frames, keep real time
                    continue
                if late < 0.0:
                    time.sleep(min(-late, 1.0))
                data = encode_jpeg(image)
                yield FRAME_HEADER.pack(0, len(data), t) + data
                above = second.at(t) if second is not None else None
                if above is not None:
                    data = encode_jpeg(above)
                    yield FRAME_HEADER.pack(1, len(data), t) + data
                if still:
                    return
        finally:
            cap.release()
            if second is not None:
                second.cap.release()

    # --- overhead film upload
    def attach_overhead(self, name: str, ext: str, length: int, read: Callable[[int], bytes]) -> str:
        """Save a film as overhead.<ext> in the run folder. It never replaces an existing one."""
        ext = ext.lower()
        if ext not in OVERHEAD_EXTENSIONS:
            raise UploadError("bad_extension", 415)
        if not 0 < length <= MAX_UPLOAD_BYTES:
            raise UploadError("file_too_large" if length > 0 else "empty_file", 413 if length > 0 else 400)
        path = self.run_dir(name)
        if path is None:
            raise UploadError("no_run", 404)
        if overhead_file(path) is not None:
            raise UploadError("overhead_exists", 409)
        if self._driving():
            raise GalleryBusy
        if not self._upload_lock.acquire(blocking=False):
            raise UploadError("upload_busy", 409)
        temp = path / f".overhead_upload.{ext}"
        try:
            if shutil.disk_usage(path).free < length + DISK_RESERVE_BYTES:
                raise UploadError("disk_full", 507)
            left = length
            with temp.open("wb") as out:
                while left > 0:
                    if self._driving():  # START was pressed meanwhile: disk and Wi-Fi belong to the car
                        raise GalleryBusy
                    chunk = read(min(left, UPLOAD_CHUNK))
                    if not chunk:
                        raise UploadError("upload_truncated", 400)
                    out.write(chunk)
                    left -= len(chunk)
            if not self._readable(temp):
                raise UploadError("unreadable_video", 415)
            return self._publish_file(temp, path / f"overhead.{ext}")
        finally:
            try:
                temp.unlink(missing_ok=True)
            except OSError:  # still held by a virus scanner; the next upload to this run overwrites it
                pass
            self._upload_lock.release()

    def _readable(self, file: Path) -> bool:
        with self._decode_lock:
            if self._driving():
                raise GalleryBusy
            cap = cv2.VideoCapture(str(file))
            try:
                return bool(cap.isOpened() and cap.read()[0])
            except cv2.error:
                return False
            finally:
                cap.release()

    @staticmethod
    def _publish_file(temp: Path, target: Path) -> str:
        """Atomic, and fails if the target exists: os.rename does so on Windows, os.link elsewhere."""
        move = os.rename if sys.platform == "win32" else os.link
        for attempt in range(5):
            if overhead_file(target.parent) is not None:
                break
            try:
                move(temp, target)
                return target.name
            except FileExistsError:
                break
            except PermissionError:  # a virus scanner may hold a new file for a moment
                if attempt == 4:
                    raise
                time.sleep(0.3)
        raise UploadError("overhead_exists", 409)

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
