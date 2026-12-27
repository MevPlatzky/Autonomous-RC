"""Track map learned from the camera while driving, and the racing line planned on it."""

from __future__ import annotations

from dataclasses import replace

from autonomous_rc.config import AppConfig
from autonomous_rc.mapping.run_log import MapLog
from autonomous_rc.mapping.track_mapper import MapHint, MapState, TrackMapper

MAP_MODES = ("off", "show", "assist")


def with_map_mode(config: AppConfig, mode: str | None) -> AppConfig:
    """Apply a --map option; None keeps what the config file says."""
    if mode is None:
        return config
    return replace(config, mapping=replace(config.mapping, enabled=mode != "off", assist=mode == "assist"))


def with_map_shown(config: AppConfig, mode: str | None = None) -> AppConfig:
    """As with_map_mode, but None draws the map (without steering) unless the config already uses it."""
    return with_map_mode(config, "show" if mode is None and not config.mapping.enabled else mode)


__all__ = ["MAP_MODES", "MapHint", "MapLog", "MapState", "TrackMapper", "with_map_mode", "with_map_shown"]
