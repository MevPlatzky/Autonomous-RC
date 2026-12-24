"""Closed-loop FPV simulator runner & headless benchmark using Phase 2 AutonomousPipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

# Allow running directly as `python scripts/run_simulator.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.core.types import FramePacket
from autonomous_rc.perception.lane_detector import LaneDetector
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.pipeline import AutonomousPipeline, StepResult
from autonomous_rc.recording.race_recorder import RaceRecorder
from autonomous_rc.simulation import (
    TRACK_DEFAULT_PROFILES,
    EpisodeReport,
    SimulatorBackend,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AutonomousPipeline on the closed-loop 3D perspective FPV simulator."
    )
    parser.add_argument(
        "--track",
        choices=("white_board", "pink_board", "dark_mat", "all"),
        default="white_board",
        help="Track to run ('all' runs primary white_board and pink_board).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Override perception profile name (defaults to track's matching profile).",
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml.")
    parser.add_argument("--width", type=int, default=None, help="Override frame width.")
    parser.add_argument("--height", type=int, default=None, help="Override frame height.")
    parser.add_argument("--hd", action="store_true", help="Render at native 1280x720 resolution.")
    parser.add_argument("--laps", type=int, default=None, help="Override target_laps (0 = run until max-time).")
    parser.add_argument("--max-time", type=float, default=None, help="Override max_episode_time_s.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed.")
    parser.add_argument("--randomize", action="store_true", help="Enable light domain randomization.")
    parser.add_argument("--latency-frames", type=int, default=None, help="Override command latency_frames.")
    parser.add_argument("--frame-drop-prob", type=float, default=None, help="Override frame_drop_prob.")
    parser.add_argument("--track-image", type=Path, default=None, help="Optional top-down board image path.")
    parser.add_argument("--show", action="store_true", help="Show FPV overlay + live top-down minimap.")
    parser.add_argument("--realtime", action="store_true", help="Pace --show display to simulator FPS.")
    parser.add_argument("--record", action="store_true", help="Save original.mp4, overlay.mp4, telemetry.csv.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override recorder.output_dir.")
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON report to this path.")
    return parser


def _compose_visual_frame(overlay: np.ndarray, minimap: np.ndarray) -> np.ndarray:
    """Place the live top-down minimap panel beside the FPV overlay."""
    ov_h, ov_w = overlay.shape[:2]
    mm_h, mm_w = minimap.shape[:2]
    panel_w = max(240, min(360, int(round(ov_w * 0.42))))
    scale = panel_w / max(mm_w, 1)
    scaled_h = min(ov_h, int(round(mm_h * scale)))
    mm_resized = cv2.resize(minimap, (panel_w, scaled_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((ov_h, ov_w + panel_w, 3), 26, dtype=np.uint8)
    canvas[:, :ov_w] = overlay
    y_off = (ov_h - scaled_h) // 2
    canvas[y_off : y_off + scaled_h, ov_w : ov_w + panel_w] = mm_resized
    cv2.putText(
        canvas,
        "TOP-DOWN MINI-MAP (q/ESC to quit)",
        (ov_w + 10, max(20, y_off - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return canvas


def run_episode(
    cfg: AppConfig,
    track_name: str,
    *,
    profile_name: str | None = None,
    seed: int = 0,
    randomize: bool = False,
    track_image_path: Path | None = None,
    show: bool = False,
    realtime: bool = False,
    record: bool = False,
) -> EpisodeReport:
    """Execute one closed-loop episode using the unmodified Phase 2 AutonomousPipeline."""
    resolved_profile = profile_name or TRACK_DEFAULT_PROFILES[track_name]
    detector = LaneDetector(cfg.perception, profile_name=resolved_profile)
    controller = PidSpeedController(cfg.control)
    renderer = OverlayRenderer(cfg.overlay)
    pipeline = AutonomousPipeline(detector, controller, renderer)

    sim_cfg = cfg.simulation
    with SimulatorBackend(
        cfg,
        track_name=track_name,
        sim_cfg=sim_cfg,
        seed=seed,
        randomize=randomize,
        track_image_path=track_image_path,
    ) as backend:
        meta = backend.get_metadata()
        recorder = (
            RaceRecorder(
                cfg.recorder,
                width=meta.width,
                height=meta.height,
                fps=meta.fps,
                run_name=f"sim_{track_name}",
            )
            if record
            else None
        )

        on_step = None
        if show:
            win_name = f"FPV Simulator - {track_name}"
            frame_budget_s = 1.0 / max(meta.fps, 1.0)
            last_show_t = time.perf_counter()

            def _preview(_packet: FramePacket, result: StepResult) -> bool:
                nonlocal last_show_t
                minimap = backend.render_minimap(width=300, height=210)
                view = _compose_visual_frame(result.overlay_image, minimap)
                cv2.imshow(win_name, view)
                wait_ms = 1
                if realtime:
                    elapsed = time.perf_counter() - last_show_t
                    rem_ms = int(round((frame_budget_s - elapsed) * 1000.0))
                    wait_ms = max(1, rem_ms)
                last_show_t = time.perf_counter()
                key = cv2.waitKey(wait_ms) & 0xFF
                return key not in (ord("q"), ord("Q"), 27)

            on_step = _preview

        t0 = time.perf_counter()
        try:
            summary = pipeline.run(
                backend,
                recorder=recorder,
                on_step=on_step,
                source_path=f"sim://{track_name}",
            )
        finally:
            if show:
                cv2.destroyAllWindows()
        wall_s = time.perf_counter() - t0
        report = backend.build_report(pipeline_summary=summary, wall_time_s=wall_s)

        if summary.bundle is not None:
            print(f"[recorded] {summary.bundle.run_dir} ({summary.bundle.frames_written} frames)")

    return report


def _apply_overrides(cfg: AppConfig, args: argparse.Namespace) -> AppConfig:
    sim = cfg.simulation
    if args.hd:
        sim = replace(sim, width=1280, height=720)
    if args.width is not None:
        sim = replace(sim, width=args.width)
    if args.height is not None:
        sim = replace(sim, height=args.height)
    if args.laps is not None:
        sim = replace(sim, target_laps=args.laps)
    if args.max_time is not None:
        sim = replace(sim, max_episode_time_s=args.max_time)
    if args.latency_frames is not None:
        sim = replace(sim, latency_frames=args.latency_frames)
    if args.frame_drop_prob is not None:
        sim = replace(sim, frame_drop_prob=args.frame_drop_prob)

    rec = cfg.recorder
    if args.output_dir is not None:
        rec = replace(rec, output_dir=str(args.output_dir))
    return replace(cfg, simulation=sim, recorder=rec)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = _apply_overrides(load_config(args.config), args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    tracks = ["white_board", "pink_board"] if args.track == "all" else [args.track]
    reports: list[EpisodeReport] = []
    for trk in tracks:
        report = run_episode(
            cfg,
            trk,
            profile_name=args.profile,
            seed=args.seed,
            randomize=args.randomize,
            track_image_path=args.track_image,
            show=args.show,
            realtime=args.realtime,
            record=args.record,
        )
        reports.append(report)

    payload: dict[str, object] = (
        {"reports": [r.to_dict() for r in reports]}
        if len(reports) > 1
        else reports[0].to_dict()
    )
    text = json.dumps(payload, indent=2)
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
