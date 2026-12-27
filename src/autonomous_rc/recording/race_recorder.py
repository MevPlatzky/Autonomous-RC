"""Asynchronous dual-mode three-artifact race recorder."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import queue
import threading
from types import TracebackType
from typing import IO, Self

import cv2
import numpy as np

from autonomous_rc.config import RecorderConfig
from autonomous_rc.core.types import ControlCommand, FramePacket

CSV_HEADER = ("time", "frame", "wheel", "speed")


@dataclass(frozen=True)
class TelemetryRecord:
    """Single row matching the mandatory telemetry.csv schema."""

    time: float
    frame: int
    wheel: float
    speed: float


@dataclass(frozen=True)
class RaceRecordingBundle:
    """Finalized synchronized three-artifact race recording bundle."""

    run_dir: Path
    original_video_path: Path
    overlay_video_path: Path
    telemetry_csv_path: Path
    frames_written: int
    dropped_frames: int
    fps: float


@dataclass(frozen=True)
class _QueuedFrame:
    original: np.ndarray
    overlay: np.ndarray
    record: TelemetryRecord


class RaceRecorder:
    """Writes synchronized original.mp4, overlay.mp4, and telemetry.csv on a background thread.

    - offline_lossless: blocks only if queue is full, guaranteeing 0 dropped frames & 1:1 parity.
    - live_drop_oldest: strictly non-blocking; drops oldest queued tuple when full so live
      control latency is never impacted, while keeping saved artifacts 1:1 synchronized.
    """

    def __init__(
        self,
        recorder_cfg: RecorderConfig,
        width: int,
        height: int,
        fps: float,
        run_name: str | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("RaceRecorder width and height must be > 0")
        if fps <= 0.0:
            raise ValueError("RaceRecorder fps must be > 0")

        self._cfg = recorder_cfg
        self._width = int(width)
        self._height = int(height)
        self._fps = float(fps)
        self._run_name = run_name or "run"

        self._queue: queue.Queue[_QueuedFrame | None] = queue.Queue(
            maxsize=self._cfg.queue_size
        )
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._started = False
        self._closed = False
        self._frames_written = 0
        self._dropped_frames = 0
        self._writer_error: BaseException | None = None

        self._run_dir: Path | None = None
        self._orig_path: Path | None = None
        self._overlay_path: Path | None = None
        self._csv_path: Path | None = None
        self._orig_writer: cv2.VideoWriter | None = None
        self._overlay_writer: cv2.VideoWriter | None = None
        self._csv_file: IO[str] | None = None
        self._csv_writer: csv.writer | None = None
        self._encode_pool: ThreadPoolExecutor | None = None

    @property
    def run_dir(self) -> Path | None:
        return self._run_dir

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return self._dropped_frames

    def _allocate_run_dir(self) -> Path:
        base = Path(self._cfg.output_dir)
        base.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = base / f"{self._run_name}_{ts}"
        suffix = 1
        while candidate.exists():
            candidate = base / f"{self._run_name}_{ts}_{suffix}"
            suffix += 1
        candidate.mkdir(parents=True, exist_ok=False)
        return candidate

    def start(self) -> Path:
        """Create output directory, open all three writers, and start the writer thread."""
        with self._lock:
            if self._started:
                assert self._run_dir is not None
                return self._run_dir
            if self._closed:
                raise RuntimeError("Cannot start a closed RaceRecorder")

            run_dir = self._allocate_run_dir()
            orig_path = run_dir / "original.mp4"
            overlay_path = run_dir / "overlay.mp4"
            csv_path = run_dir / "telemetry.csv"

            fourcc = cv2.VideoWriter_fourcc(*self._cfg.codec)
            orig_writer = cv2.VideoWriter(
                str(orig_path), fourcc, self._fps, (self._width, self._height)
            )
            overlay_writer = cv2.VideoWriter(
                str(overlay_path), fourcc, self._fps, (self._width, self._height)
            )
            if not orig_writer.isOpened() or not overlay_writer.isOpened():
                orig_writer.release()
                overlay_writer.release()
                raise RuntimeError(f"Failed to open MP4 writers in {run_dir}")

            csv_file = csv_path.open("w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(CSV_HEADER)
            csv_file.flush()

            self._run_dir = run_dir
            self._orig_path = orig_path
            self._overlay_path = overlay_path
            self._csv_path = csv_path
            self._orig_writer = orig_writer
            self._overlay_writer = overlay_writer
            self._csv_file = csv_file
            self._csv_writer = csv_writer
            self._encode_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mp4-enc")
            self._started = True

            self._thread = threading.Thread(
                target=self._writer_loop,
                name="race-recorder-writer",
                daemon=True,
            )
            self._thread.start()
            return run_dir

    def _writer_loop(self) -> None:
        assert self._orig_writer is not None
        assert self._overlay_writer is not None
        assert self._csv_writer is not None
        assert self._csv_file is not None
        pool = self._encode_pool
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                try:
                    if pool is not None:
                        f_orig = pool.submit(self._orig_writer.write, item.original)
                        f_ov = pool.submit(self._overlay_writer.write, item.overlay)
                        f_orig.result()
                        f_ov.result()
                    else:
                        self._orig_writer.write(item.original)
                        self._overlay_writer.write(item.overlay)
                    rec = item.record
                    self._csv_writer.writerow(
                        (
                            f"{rec.time:.6f}",
                            rec.frame,
                            f"{rec.wheel:.3f}",
                            f"{rec.speed:.3f}",
                        )
                    )
                    with self._lock:
                        self._frames_written += 1
                finally:
                    self._queue.task_done()
        except BaseException as exc:  # pragma: no cover - defensive capture
            with self._lock:
                self._writer_error = exc
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
            self._csv_file.flush()
            self._csv_file.close()
            self._orig_writer.release()
            self._overlay_writer.release()

    def record(
        self,
        packet: FramePacket,
        overlay_image: np.ndarray,
        command: ControlCommand,
        *,
        copy_images: bool = True,
    ) -> bool:
        """Enqueue a synchronized raw frame, overlay frame, and telemetry record."""
        if not self._started or self._closed:
            raise RuntimeError("RaceRecorder must be started and open before calling record()")
        if self._writer_error is not None:
            raise RuntimeError(f"RaceRecorder writer thread failed: {self._writer_error}")

        safe_cmd = command.clamped()
        item = _QueuedFrame(
            original=packet.image.copy() if copy_images else packet.image,
            overlay=overlay_image.copy() if copy_images else overlay_image,
            record=TelemetryRecord(
                time=max(0.0, float(packet.timestamp)),
                frame=int(packet.frame_idx),
                wheel=safe_cmd.wheel,
                speed=safe_cmd.signed_speed,  # negative only while a manoeuvre drives backwards
            ),
        )

        if self._cfg.mode == "offline_lossless":
            self._queue.put(item)
            return True

        # live_drop_oldest: strictly non-blocking so disk I/O never stalls driving
        while True:
            try:
                self._queue.put_nowait(item)
                return True
            except queue.Full:
                try:
                    old = self._queue.get_nowait()
                    self._queue.task_done()
                    if old is None:
                        self._queue.put_nowait(None)
                        return False
                    with self._lock:
                        self._dropped_frames += 1
                except queue.Empty:
                    continue

    def close(self) -> RaceRecordingBundle:
        """Drain queued frames, flush CSV, release writers, and return bundle metadata."""
        with self._lock:
            if not self._started:
                raise RuntimeError("RaceRecorder was never started")
            already_closed = self._closed
            self._closed = True
            thread = self._thread

        if not already_closed and thread is not None:
            # Ensure sentinel is enqueued even if queue is momentarily full
            self._queue.put(None)
            thread.join()

        with self._lock:
            err = self._writer_error
            frames_written = self._frames_written
            dropped_frames = self._dropped_frames
            run_dir = self._run_dir
            orig_path = self._orig_path
            overlay_path = self._overlay_path
            csv_path = self._csv_path

        if err is not None:
            raise RuntimeError(f"RaceRecorder writer error during close: {err}") from err

        assert run_dir is not None and orig_path is not None
        assert overlay_path is not None and csv_path is not None
        return RaceRecordingBundle(
            run_dir=run_dir,
            original_video_path=orig_path,
            overlay_video_path=overlay_path,
            telemetry_csv_path=csv_path,
            frames_written=frames_written,
            dropped_frames=dropped_frames,
            fps=self._fps,
        )

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
