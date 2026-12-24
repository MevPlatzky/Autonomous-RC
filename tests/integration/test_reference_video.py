"""Integration test reading the local reference 1080p FPV video if available."""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_rc.backends.video_file import VideoFileBackend


def test_reference_video_full_playback(repo_root: Path) -> None:
    video_path = repo_root / "reference" / "my-car-control" / "video" / "20260629103348.mp4"
    if not video_path.is_file():
        pytest.skip(f"Reference video not present locally: {video_path}")

    backend = VideoFileBackend(video_path)
    with backend:
        meta = backend.get_metadata()
        assert (meta.width, meta.height) == (1920, 1080)
        assert meta.fps > 20.0

        count = 0
        while (pkt := backend.read_frame()) is not None:
            assert pkt.frame_idx == count
            assert pkt.image.shape == (1080, 1920, 3)
            count += 1

        assert count == 1505
        assert backend.read_frame() is None
