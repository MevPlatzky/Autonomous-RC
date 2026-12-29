"""Closed-loop FPV simulator runner & 60s headless benchmark over real rectified tracks."""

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

from autonomous_rc.config import AppConfig, ControlConfig, load_config
from autonomous_rc.control.pid_controller import PidSpeedController, SteeringHint
from autonomous_rc.core.types import ControlCommand, FramePacket
from autonomous_rc.mapping import MAP_MODES, TrackMapper, with_map_mode, with_map_shown
from autonomous_rc.perception.lane_detector import AUTO_PROFILE, LaneDetector
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.perception.types import LaneEstimate
from autonomous_rc.pipeline import AutonomousPipeline, StepResult
from autonomous_rc.recording.race_recorder import RaceRecorder
from autonomous_rc.simulation import (
    EpisodeReport,
    SimulatorBackend,
    build_track,
    list_available_tracks,
    load_track_manifest,
    resolve_track_name,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AutonomousPipeline on the closed-loop 3D perspective FPV simulator."
    )
    parser.add_argument(
        "--list-tracks",
        action="store_true",
        help="List all real & fallback tracks from sim_tracks.yaml, save previews, and exit.",
    )
    parser.add_argument(
        "--track",
        type=str,
        default=None,
        help="Track name from sim_tracks.yaml, alias (white_board/pink_board), dark_mat, or 'all'.",
    )
    parser.add_argument(
        "--direction",
        choices=("ccw", "cw"),
        default=None,
        help="Travel direction along the loop (default from config.yaml: ccw).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=AUTO_PROFILE,
        help="Debug only: force a perception profile (default: detect the surface automatically).",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"), help="Path to config.yaml.")
    parser.add_argument("--manifest", type=Path, default=None, help="Override sim_tracks.yaml path.")
    parser.add_argument("--width", type=int, default=None, help="Override frame width.")
    parser.add_argument("--height", type=int, default=None, help="Override frame height.")
    parser.add_argument("--hd", action="store_true", help="Render at native 1280x720 resolution.")
    parser.add_argument("--duration", type=float, default=None, help="Run duration in seconds (default: 60.0).")
    parser.add_argument("--max-time", type=float, default=None, help="Alias for --duration.")
    parser.add_argument("--laps", type=int, default=None, help="Optional target_laps stop (0 = full duration).")
    parser.add_argument(
        "--stop-on-offtrack",
        action="store_true",
        help="Terminate immediately on first off-track exit (default: run full duration).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed.")
    parser.add_argument("--randomize", action="store_true", help="Enable light domain randomization.")
    parser.add_argument("--latency-frames", type=int, default=None, help="Override command latency_frames.")
    parser.add_argument(
        "--speed-cap", type=float, default=100.0, help="Upper limit of the throttle percent, as the web slider (default 100)."
    )
    parser.add_argument("--frame-drop-prob", type=float, default=None, help="Override frame_drop_prob.")
    parser.add_argument(
        "--map",
        choices=MAP_MODES,
        default=None,
        help="Track map: off, show (learn and draw only), assist (default: show with --record or --show).",
    )
    parser.add_argument("--track-image", type=Path, default=None, help="Optional custom board image path.")
    parser.add_argument("--no-previews", action="store_true", help="Skip saving runs/sim_tracks previews.")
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
    scaled_h = min(ov_h - 32, int(round(mm_h * scale)))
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


def _print_comparison_table(reports: list[EpisodeReport]) -> None:
    print(
        "\nTrack            | Dir | Time  | Laps/Prog | Dist(m) | OffCnt/s   | Wheels/s   | Cuts | T/C/L %         | Zigzag | Score   | End"
    )
    print(
        "-----------------+-----+-------+-----------+---------+------------+------------+------+-----------------+--------+---------+----------"
    )
    for r in reports:
        tcl = (
            f"{r.tracking_pct:4.1f}/{r.coasting_pct:4.1f}/{r.lost_pct:4.1f}"
            if r.tracking_pct is not None and r.coasting_pct is not None and r.lost_pct is not None
            else "n/a"
        )
        end = r.failure_reason or "completed"
        print(
            f"{r.track:16s} | {r.direction:3s} | {r.sim_time_s:5.1f} | "
            f"{r.laps_completed} ({r.progress_laps:4.2f})  | {r.distance_m:7.2f} | "
            f"{r.off_track_count:3d}/{r.off_track_seconds:5.2f}s | "
            f"{r.wheel_over_line_events:3d}/{r.wheel_over_line_seconds:5.2f}s | {r.shortcut_events:4d} | {tcl:15s} | "
            f"{r.steering_zigzag:6.2f} | {r.score:7.2f} | {end}"
        )


def _handle_list_tracks(manifest_path: Path, direction: str, *, save_previews: bool) -> int:
    entries = list_available_tracks(manifest_path)
    _, aliases = load_track_manifest(manifest_path)
    if not entries:
        print(f"No tracks found in {manifest_path}", file=sys.stderr)
        return 1

    print(f"Tracks in {manifest_path} (previews -> runs/sim_tracks/):")
    print("Name             | Size(cm)  | Profile                | Source                    | Primary")
    print("-----------------+-----------+------------------------+---------------------------+--------")
    for e in entries:
        src = e.image_path if e.image_path else "(synthetic fallback)"
        if save_previews and not e.synthetic and e.image_path and Path(e.image_path).is_file():
            build_track(
                e.name,
                direction=direction,
                manifest_path=manifest_path,
                save_previews=True,
            )
        print(
            f"{e.name:16s} | {e.width_cm:4.0f}x{e.height_cm:<4.0f} | {e.profile:22s} | "
            f"{src:25s} | {'yes' if e.primary else 'backup'}"
        )
    if aliases:
        alias_str = ", ".join(f"{k}->{v}" for k, v in sorted(aliases.items()))
        print(f"Aliases: {alias_str}")
    return 0


class CappedController(PidSpeedController):
    """The controller behind the speed cap of the live session: a plain upper limit."""

    def __init__(self, control_cfg: ControlConfig, speed_cap: float) -> None:
        super().__init__(control_cfg)
        self._speed_cap = speed_cap

    def compute(self, lane: LaneEstimate, timestamp: float, hint: SteeringHint | None = None) -> ControlCommand:
        command = super().compute(lane, timestamp, hint)
        command = replace(command, speed=min(command.speed, self._speed_cap))
        self.note_sent(command)
        return command


def run_episode(
    cfg: AppConfig,
    track_name: str,
    *,
    direction: str,
    profile_name: str = AUTO_PROFILE,
    manifest_path: Path | None = None,
    seed: int = 0,
    randomize: bool = False,
    track_image_path: Path | None = None,
    save_previews: bool = False,
    show: bool = False,
    realtime: bool = False,
    record: bool = False,
    speed_cap: float = 100.0,
) -> EpisodeReport:
    """Execute one closed-loop episode using the unmodified Phase 2 AutonomousPipeline."""
    mpath = manifest_path or Path(cfg.simulation.tracks_manifest)
    resolved_name = resolve_track_name(track_name, mpath) if track_image_path is None else track_name
    world = build_track(
        resolved_name,
        direction=direction,
        seed=seed,
        manifest_path=mpath,
        track_image_path=track_image_path,
        save_previews=save_previews,
    )
    detector = LaneDetector(cfg.perception, profile_name=profile_name)
    controller = CappedController(cfg.control, speed_cap)
    renderer = OverlayRenderer(cfg.overlay)
    # In the simulator time stands still while the map is computed, so results stay repeatable.
    mapper = TrackMapper(cfg, synchronous=True) if cfg.mapping.enabled else None
    pipeline = AutonomousPipeline(detector, controller, renderer, mapper)

    with SimulatorBackend(
        cfg,
        track_name=world.name,
        direction=direction,
        sim_cfg=cfg.simulation,
        seed=seed,
        randomize=randomize,
        manifest_path=mpath,
        track=world,
    ) as backend:
        meta = backend.get_metadata()
        recorder = (
            RaceRecorder(
                cfg.recorder,
                width=meta.width,
                height=meta.height,
                fps=meta.fps,
                run_name=f"sim_{world.name}_{direction}",
            )
            if record
            else None
        )

        on_step = None
        if show:
            win_name = f"FPV Simulator - {world.name} ({direction.upper()})"
            frame_budget_s = 1.0 / max(meta.fps, 1.0)
            last_show_t = time.perf_counter()

            def _preview(_packet: FramePacket, result: StepResult) -> bool:
                nonlocal last_show_t
                minimap = backend.render_minimap(width=300, height=280)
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
            # Strict blindfold: AutonomousPipeline receives only FramePacket(timestamp, frame_idx, image).
            summary = pipeline.run(
                backend,
                recorder=recorder,
                on_step=on_step,
                source_path=f"sim://{world.name}",
            )
        finally:
            if show:
                cv2.destroyAllWindows()
        wall_s = time.perf_counter() - t0
        report = backend.build_report(pipeline_summary=summary, wall_time_s=wall_s)

        map_report = mapper.report() if mapper is not None else None
        if map_report is not None:
            print(f"[track map] {json.dumps(map_report)}")
        if summary.bundle is not None:
            if map_report is not None:
                run_meta = {"mode": "sim", "track": world.name, "direction": direction, "mapping": map_report}
                (summary.bundle.run_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=1), encoding="utf-8")
            print(f"[recorded] {summary.bundle.run_dir} ({summary.bundle.frames_written} frames)")

    return report


def _apply_overrides(cfg: AppConfig, args: argparse.Namespace) -> AppConfig:
    sim = cfg.simulation
    if args.manifest is not None:
        sim = replace(sim, tracks_manifest=str(args.manifest))
    if args.direction is not None:
        sim = replace(sim, default_direction=args.direction)
    if args.hd:
        sim = replace(sim, width=1280, height=720)
    if args.width is not None:
        sim = replace(sim, width=args.width)
    if args.height is not None:
        sim = replace(sim, height=args.height)
    dur = args.duration if args.duration is not None else args.max_time
    if dur is not None:
        sim = replace(sim, duration_s=dur)
    if args.laps is not None:
        sim = replace(sim, target_laps=args.laps)
    if args.stop_on_offtrack:
        sim = replace(sim, stop_on_offtrack=True)
    if args.latency_frames is not None:
        sim = replace(sim, latency_frames=args.latency_frames)
    if args.frame_drop_prob is not None:
        sim = replace(sim, frame_drop_prob=args.frame_drop_prob)

    rec = cfg.recorder
    if args.output_dir is not None:
        rec = replace(rec, output_dir=str(args.output_dir))
    with_map = with_map_shown if args.record or args.show else with_map_mode  # nothing is drawn in a benchmark
    return with_map(replace(cfg, simulation=sim, recorder=rec), args.map)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.speed_cap <= 100.0:
        parser.error("--speed-cap must be in range 0..100")

    try:
        cfg = _apply_overrides(load_config(args.config), args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    mpath = Path(cfg.simulation.tracks_manifest)
    direction = cfg.simulation.default_direction

    if args.list_tracks:
        return _handle_list_tracks(mpath, direction, save_previews=not args.no_previews)

    track_arg = args.track or cfg.simulation.default_track
    if track_arg == "all":
        entries = list_available_tracks(mpath)
        tracks = [e.name for e in entries if e.primary and not e.synthetic]
        if not tracks:
            print(f"ERROR: No primary real tracks found in {mpath}", file=sys.stderr)
            return 1
    else:
        tracks = [track_arg]

    reports: list[EpisodeReport] = []
    for trk in tracks:
        report = run_episode(
            cfg,
            trk,
            direction=direction,
            profile_name=args.profile,
            manifest_path=mpath,
            seed=args.seed,
            randomize=args.randomize,
            track_image_path=args.track_image,
            save_previews=not args.no_previews and args.track_image is None,
            show=args.show,
            realtime=args.realtime,
            record=args.record,
            speed_cap=args.speed_cap,
        )
        reports.append(report)

    _print_comparison_table(reports)

    payload: dict[str, object] = (
        {"reports": [r.to_dict() for r in reports]}
        if len(reports) > 1
        else reports[0].to_dict()
    )
    text = json.dumps(payload, indent=2)
    print("\n" + text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
