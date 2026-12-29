"""Offline video & still-image runner for the Phase 2 autonomous driving pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys

import cv2

# Allow running directly as `python scripts/run_video_pipeline.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from autonomous_rc.backends.video_file import VideoFileBackend
from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception.lane_detector import AUTO_PROFILE, LaneDetector
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.pipeline import AutonomousPipeline, PipelineRunSummary, StepResult
from autonomous_rc.recording.race_recorder import RaceRecorder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Track-Color-Agnostic CV + PID + Overlay + RaceRecorder on FPV videos or images."
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--video", type=Path, help="Path to a single .mp4 FPV video file.")
    src.add_argument("--dir", type=Path, help="Directory of .mp4 video files (non-recursive).")
    src.add_argument("--image", type=Path, help="Still image path (e.g., tracks/board_4_pink.jpeg).")

    parser.add_argument(
        "--profile",
        type=str,
        default=AUTO_PROFILE,
        help="Debug only: force a track profile (default: detect the surface automatically).",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"), help="Path to config.yaml.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override recorder.output_dir.")
    parser.add_argument(
        "--mode",
        choices=("offline_lossless", "live_drop_oldest"),
        default=None,
        help="Override recorder.mode.",
    )
    parser.add_argument("--show", action="store_true", help="Display live preview window (q/ESC stops).")
    parser.add_argument("--no-record", action="store_true", help="Skip saving runs/ output artifacts.")
    parser.add_argument("--list-profiles", action="store_true", help="List track profiles and exit.")
    return parser


def _print_summary(summary: PipelineRunSummary) -> None:
    name = Path(summary.source_path).name
    print(f"\n=== Pipeline Summary: {name} ===")
    print(f"  Profile         : {summary.profile_name}")
    print(
        f"  Frames          : {summary.total_frames} "
        f"(TRACKING={summary.tracked_frames}, COASTING={summary.coasting_frames}, LOST={summary.lost_frames})"
    )
    print(f"  Detection Rate  : {summary.detection_rate_pct:.1f}%")
    print(
        f"  Throughput      : {summary.avg_fps:.1f} FPS "
        f"(step latency avg={summary.avg_latency_ms:.2f} ms, max={summary.max_latency_ms:.2f} ms)"
    )
    print(f"  Wheel Range     : [{summary.wheel_min:.1f}%, {summary.wheel_max:.1f}%]")
    print(f"  Speed Range     : [{summary.speed_min:.1f}%, {summary.speed_max:.1f}%]")
    if summary.bundle is not None:
        b = summary.bundle
        print(f"  Output Dir      : {b.run_dir}")
        print(
            f"  Recorded Frames : {b.frames_written} "
            f"(dropped={b.dropped_frames}, fps={b.fps:.2f})"
        )


def _run_on_image(
    cfg: AppConfig,
    image_path: Path,
    profile_name: str,
    output_dir: Path,
    *,
    show: bool,
    record: bool,
) -> int:
    if not image_path.is_file():
        print(f"ERROR: Image file not found: {image_path}", file=sys.stderr)
        return 1
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"ERROR: Could not decode image: {image_path}", file=sys.stderr)
        return 1

    detector = LaneDetector(cfg.perception, profile_name=profile_name)
    controller = PidSpeedController(cfg.control)
    renderer = OverlayRenderer(cfg.overlay)
    pipeline = AutonomousPipeline(detector, controller, renderer)

    packet = FramePacket(timestamp=0.0, frame_idx=0, image=image)
    result = pipeline.step(packet, fps=0.0)

    print(f"\n=== Image Verification: {image_path.name} ===")
    print(f"  Profile         : {result.lane.profile_name}")
    print(f"  Status          : {result.lane.status.value} (conf={result.lane.confidence * 100:.0f}%)")
    print(f"  Matched Bands   : {result.lane.matched_scanlines}/{result.lane.total_scanlines}")
    print(f"  Lateral Error   : {result.lane.lateral_error:+.3f}")
    print(f"  Command         : wheel={result.command.wheel:.1f}%, speed={result.command.speed:.1f}%")
    print(f"  Latency         : {result.processing_ms:.2f} ms")

    if record:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = output_dir / f"image_{image_path.stem}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        out_path = run_dir / "overlay.png"
        cv2.imwrite(str(out_path), result.overlay_image)
        print(f"  Overlay Saved   : {out_path}")

    if show:
        cv2.imshow(f"Overlay - {image_path.name}", result.overlay_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def _run_on_video(
    cfg: AppConfig,
    video_path: Path,
    profile_name: str,
    *,
    show: bool,
    record: bool,
) -> PipelineRunSummary:
    detector = LaneDetector(cfg.perception, profile_name=profile_name)
    controller = PidSpeedController(cfg.control)
    renderer = OverlayRenderer(cfg.overlay)
    pipeline = AutonomousPipeline(detector, controller, renderer)

    on_step = None
    if show:
        win_name = f"Autonomous RC - {video_path.name}"

        def _preview(_packet: FramePacket, result: StepResult) -> bool:
            cv2.imshow(win_name, result.overlay_image)
            key = cv2.waitKey(1) & 0xFF
            return key not in (ord("q"), ord("Q"), 27)

        on_step = _preview

    try:
        with VideoFileBackend(video_path, fallback_fps=cfg.video_file.fallback_fps) as backend:
            meta = backend.get_metadata()
            recorder = (
                RaceRecorder(
                    cfg.recorder,
                    width=meta.width,
                    height=meta.height,
                    fps=meta.fps,
                    run_name=video_path.stem,
                )
                if record
                else None
            )
            summary = pipeline.run(
                backend,
                recorder=recorder,
                on_step=on_step,
                source_path=str(video_path),
            )
    finally:
        if show:
            cv2.destroyAllWindows()

    _print_summary(summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.list_profiles:
        print(f"{AUTO_PROFILE} (default): detects the surface at runtime")
        for name in sorted(cfg.perception.profiles.keys()):
            prof = cfg.perception.profiles[name]
            print(f"{name}: polarity={prof.polarity}, solid_filter={prof.filter_solid_borders}")
        return 0

    profile_name = args.profile
    if profile_name != AUTO_PROFILE and profile_name not in cfg.perception.profiles:
        available = ", ".join([AUTO_PROFILE, *sorted(cfg.perception.profiles.keys())])
        print(
            f"ERROR: Unknown profile '{profile_name}'. Available: {available}",
            file=sys.stderr,
        )
        return 1

    rec_cfg = cfg.recorder
    if args.output_dir is not None:
        rec_cfg = replace(rec_cfg, output_dir=str(args.output_dir))
    if args.mode is not None:
        rec_cfg = replace(rec_cfg, mode=args.mode)
    cfg = replace(cfg, recorder=rec_cfg)

    record = not args.no_record

    if args.image is not None:
        return _run_on_image(
            cfg,
            args.image,
            profile_name,
            Path(cfg.recorder.output_dir),
            show=args.show,
            record=record,
        )

    if args.video is not None:
        if not args.video.is_file():
            print(f"ERROR: Video file not found: {args.video}", file=sys.stderr)
            return 1
        _run_on_video(cfg, args.video, profile_name, show=args.show, record=record)
        return 0

    if args.dir is not None:
        if not args.dir.is_dir():
            print(f"ERROR: Directory not found: {args.dir}", file=sys.stderr)
            return 1
        videos = sorted(p for p in args.dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
        if not videos:
            print(f"ERROR: No .mp4 files found in {args.dir}", file=sys.stderr)
            return 1
        for vid in videos:
            _run_on_video(cfg, vid, profile_name, show=args.show, record=record)
        return 0

    parser.print_help(sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
