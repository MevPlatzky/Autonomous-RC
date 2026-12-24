"""Discrete battery status estimator with optional hardware telemetry hook."""

from __future__ import annotations

from collections.abc import Callable
import threading
import time

from autonomous_rc.config import BatteryConfig
from autonomous_rc.core.types import BatteryLevel


class BatteryMonitor:
    """Estimates battery state (Full / Medium / Empty) from active runtime.

    If a telemetry_provider returns a BatteryLevel, that value overrides
    the runtime-based estimate.
    """

    def __init__(
        self,
        config: BatteryConfig,
        clock: Callable[[], float] = time.monotonic,
        telemetry_provider: Callable[[], BatteryLevel | None] | None = None,
    ) -> None:
        self._config = config
        self._clock = clock
        self._telemetry_provider = telemetry_provider
        self._lock = threading.Lock()
        self._accumulated_s = 0.0
        self._started_at: float | None = None

    def start(self) -> None:
        """Start or resume accumulating active operating runtime."""
        with self._lock:
            if self._started_at is None:
                self._started_at = self._clock()

    def pause(self) -> None:
        """Pause accumulating active operating runtime."""
        with self._lock:
            if self._started_at is not None:
                self._accumulated_s += max(0.0, self._clock() - self._started_at)
                self._started_at = None

    def elapsed_minutes(self) -> float:
        """Return total accumulated active runtime in minutes."""
        with self._lock:
            total_s = self._accumulated_s
            if self._started_at is not None:
                total_s += max(0.0, self._clock() - self._started_at)
            return total_s / 60.0

    def status(self) -> BatteryLevel:
        """Return current discrete BatteryLevel."""
        if self._telemetry_provider is not None:
            reading = self._telemetry_provider()
            if reading is not None:
                return reading

        mins = self.elapsed_minutes()
        if mins < self._config.full_until_minutes:
            return BatteryLevel.FULL
        if mins < self._config.medium_until_minutes:
            return BatteryLevel.MEDIUM
        return BatteryLevel.EMPTY

    def reset(self) -> None:
        """Reset runtime counter to zero (call after charging or swapping battery)."""
        with self._lock:
            self._accumulated_s = 0.0
            if self._started_at is not None:
                self._started_at = self._clock()
