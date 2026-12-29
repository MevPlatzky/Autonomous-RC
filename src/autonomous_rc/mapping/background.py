"""Runs a track map that is only shown in its own process, so it can never slow the drive down.

A thread is not enough: Python code of two threads takes turns, and measuring the motion in the pictures
takes longer than the time left between two frames of the camera. On 27 December 2026 the map in the
control loop cut the real car from 25 to 18 steering commands per second.
"""

from __future__ import annotations

import ctypes
import logging
import multiprocessing as mp
import queue
import sys
import threading
from typing import Any

import cv2
import numpy as np

from autonomous_rc.config import AppConfig
from autonomous_rc.core.types import ControlCommand
from autonomous_rc.mapping.track_mapper import TrackMapper
from autonomous_rc.mapping.visual_odometry import working_picture
from autonomous_rc.perception.types import LaneEstimate

LOG = logging.getLogger(__name__)
_QUEUE_FRAMES = 6  # beyond that frames are left out; the map copes with gaps, the car would not
_PARENT_CHECK_S = 2.0
_BELOW_NORMAL = 0x4000


class BackgroundMapper:
    """Same calls as TrackMapper, for show mode only: update() never returns a hint."""

    steers = False
    assist_allowed = False

    def __init__(self, config: AppConfig) -> None:
        if config.mapping.assist:
            raise ValueError("a map that steers must run in the control loop")
        self._visual = config.mapping.visual_odometry
        idle = TrackMapper(config)
        self._idle = idle.snapshot(), idle.report()  # shown until the process answers
        self._status, self._report = self._idle
        self._geometry: dict[str, Any] = {}
        self._drive = 0  # answers about an earlier START are ignored
        self._frame: tuple[Any, ...] | None = None
        self.skipped = 0
        self.failed = False
        context = mp.get_context("spawn")
        self._inbox: Any = context.Queue()
        # Pictures that the process never took must not keep the program open when it ends.
        self._inbox.cancel_join_thread()
        self._outbox: Any = context.Queue()
        self._waiting = context.Semaphore(_QUEUE_FRAMES)
        self._process = context.Process(
            target=_work, args=(config, self._inbox, self._outbox, self._waiting), name="track-mapper", daemon=True
        )
        # Starting a process takes a while, and the car may already be moving.
        self._starter = threading.Thread(target=self._process.start, name="track-mapper-start", daemon=True)
        self._starter.start()

    def reset(self) -> None:
        self._drive += 1
        self._status, self._report = self._idle
        self._geometry = {}
        self._frame = None
        self._inbox.put(("reset", self._drive))

    def update(
        self,
        lane: LaneEstimate,
        timestamp: float,
        frame_size: tuple[int, int],
        image: np.ndarray | None = None,
    ) -> None:
        """Remember the picture; note_sent() hands it over together with its command."""
        small = working_picture(image) if self._visual and image is not None else None
        self._frame = lane, timestamp, frame_size, small

    def note_sent(self, command: ControlCommand) -> None:
        frame, self._frame = self._frame, None
        if frame is None:
            return
        if self._waiting.acquire(block=False):
            self._inbox.put(("frame", frame, command))
        else:
            self.skipped += 1

    def _collect(self) -> None:
        while True:
            try:
                drive, status, geometry, report = self._outbox.get_nowait()
            except (queue.Empty, OSError, ValueError):
                return
            if drive != self._drive:
                continue
            if status is None:
                self.failed = True
                return
            self._status, self._report = status, report
            if geometry is not None:
                self._geometry = geometry

    def snapshot(self) -> dict[str, Any] | None:
        self._collect()
        return None if self.failed else {**self._idle[0], **self._status, **self._geometry}

    def report(self) -> dict[str, Any] | None:
        self._collect()
        return self._report

    def close(self) -> None:
        """Does not wait: closing must not hold up a moving car."""
        threading.Thread(target=self._finish, name="track-mapper-stop", daemon=True).start()

    def _finish(self) -> None:
        self._starter.join()  # the queue must stay open until the process has it
        self._inbox.put(None)
        self._inbox.close()


def _work(config: AppConfig, inbox: Any, outbox: Any, waiting: Any) -> None:
    """The process: one picture after the other, until told to stop or the program is gone."""
    cv2.setNumThreads(1)
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), _BELOW_NORMAL)
    outbox.cancel_join_thread()
    mapper, drive, sent_rev = TrackMapper(config), 0, 0
    parent = mp.parent_process()
    while True:
        try:
            job = inbox.get(timeout=_PARENT_CHECK_S)
        except queue.Empty:
            if parent is not None and not parent.is_alive():
                return
            continue
        except (EOFError, OSError, KeyboardInterrupt):
            return
        if job is None:
            return
        if job[0] == "reset":
            drive, sent_rev = job[1], 0
            mapper.reset()
            continue
        waiting.release()
        _, (lane, timestamp, size, image), command = job
        try:
            mapper.update(lane, timestamp, size, image)
            mapper.note_sent(command)
            state = mapper.snapshot()
            geometry = {k: state.pop(k) for k in ("rev", "left", "right", "corridor_left", "corridor_right", "line")}
            outbox.put((drive, state, geometry if geometry["rev"] != sent_rev else None, mapper.report()))
            sent_rev = geometry["rev"]
        except Exception:
            LOG.exception("track map switched off")
            outbox.put((drive, None, None, None))
            outbox.close()
            outbox.join_thread()
            return
