"""Map results of one recording, for run_meta.json."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class MapLog:
    """Keeps TrackMapper.report() on the clock of telemetry.csv.

    Every START begins a new map, so the last drive that closed a lap wins over later ones that did not.
    """

    def __init__(self) -> None:
        self._report: dict[str, Any] | None = None
        self._closed_at: float | None = None  # clock of the pictures
        self._record_time = 0.0

    def note(self, report: Mapping[str, Any] | None, record_time: float) -> None:
        """Call once per recorded frame."""
        if report is None:
            return
        closed_at = report["closure_time_s"]
        if closed_at is None:
            if self._closed_at is None:
                self._report = dict(report)
            return
        if closed_at != self._closed_at:
            self._closed_at, self._record_time = closed_at, record_time
        self._report = {**report, "closure_time_s": round(self._record_time, 2)}

    @property
    def report(self) -> dict[str, Any] | None:
        """None when no map was learned during the recording."""
        return self._report
