"""Multi-track competition Auto-Tuner (CW + CCW) over real rectified FPV poster boards."""

from __future__ import annotations

import argparse
from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.control.pid_controller import PidSpeedController
from autonomous_rc.perception.lane_detector import LaneDetector
from autonomous_rc.perception.overlay import OverlayRenderer
from autonomous_rc.pipeline import AutonomousPipeline
from autonomous_rc.simulation import (
    EpisodeReport,
    SimulatorBackend,
    TrackWorld,
    build_track,
    list_available_tracks,
    resolve_track_name,
)


@dataclass(frozen=True)
class TunableParams:
    """The ten parameters that the search changes."""

    kp: float
    ki: float
    kd: float
    lookahead_ratio: float
    min_speed: float
    max_speed: float
    speed_curve_power: float
    curvature_speed_weight: float
    max_wheel_step: float
    ema_alpha: float

    @classmethod
    def from_config(cls, cfg: AppConfig) -> TunableParams:
        return cls(
            kp=cfg.control.kp,
            ki=cfg.control.ki,
            kd=cfg.control.kd,
            lookahead_ratio=cfg.perception.lookahead_ratio,
            min_speed=cfg.control.min_speed,
            max_speed=cfg.control.max_speed,
            speed_curve_power=cfg.control.speed_curve_power,
            curvature_speed_weight=cfg.control.curvature_speed_weight,
            max_wheel_step=cfg.control.max_wheel_step,
            ema_alpha=cfg.perception.ema_alpha,
        )

    def clamped(self) -> TunableParams:
        min_s = float(np.clip(self.min_speed, 8.0, 60.0))
        max_s = float(np.clip(self.max_speed, min_s + 10.0, 100.0))
        return TunableParams(
            kp=round(float(np.clip(self.kp, 25.0, 150.0)), 3),
            ki=round(float(np.clip(self.ki, 0.0, 8.0)), 3),
            kd=round(float(np.clip(self.kd, 0.0, 25.0)), 3),
            lookahead_ratio=round(float(np.clip(self.lookahead_ratio, 0.20, 0.75)), 3),
            min_speed=round(min_s, 2),
            max_speed=round(max_s, 2),
            speed_curve_power=round(float(np.clip(self.speed_curve_power, 0.20, 1.50)), 3),
            curvature_speed_weight=round(float(np.clip(self.curvature_speed_weight, 0.0, 2.50)), 3),
            max_wheel_step=round(float(np.clip(self.max_wheel_step, 15.0, 75.0)), 2),
            ema_alpha=round(float(np.clip(self.ema_alpha, 0.25, 0.90)), 3),
        )

    def apply_to(self, cfg: AppConfig) -> AppConfig:
        p = self.clamped()
        control = replace(
            cfg.control,
            kp=p.kp,
            ki=p.ki,
            kd=p.kd,
            min_speed=p.min_speed,
            max_speed=p.max_speed,
            lost_lane_speed=min(cfg.control.lost_lane_speed, p.max_speed),
            speed_curve_power=p.speed_curve_power,
            curvature_speed_weight=p.curvature_speed_weight,
            max_wheel_step=p.max_wheel_step,
        )
        perception = replace(
            cfg.perception,
            lookahead_ratio=p.lookahead_ratio,
            ema_alpha=p.ema_alpha,
        )
        return replace(cfg, control=control, perception=perception)


# Physically motivated warm-start seeds for sharp 70x100/45x130 boards.
_WARM_STARTS: tuple[tuple[str, TunableParams], ...] = (
    (
        "high_kp_slow_turn",
        TunableParams(80.0, 0.5, 9.0, 0.45, 16.0, 88.0, 0.45, 0.5, 50.0, 0.55),
    ),
    (
        "very_high_kp_close_la",
        TunableParams(105.0, 0.2, 10.0, 0.35, 14.0, 78.0, 0.38, 1.0, 55.0, 0.65),
    ),
    (
        "balanced_curv_brake",
        TunableParams(90.0, 0.5, 8.0, 0.48, 14.0, 95.0, 0.40, 1.5, 55.0, 0.60),
    ),
    (
        "agile_safe",
        TunableParams(120.0, 0.0, 12.0, 0.38, 15.0, 70.0, 0.35, 1.2, 60.0, 0.70),
    ),
    (
        "agile_safe_refined",
        TunableParams(135.0, 0.0, 12.0, 0.38, 21.0, 80.0, 0.35, 1.2, 50.0, 0.70),
    ),
)

_COORD_STEPS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("kp", (-15.0, 15.0)),
    ("kd", (-3.0, 3.0)),
    ("lookahead_ratio", (-0.08, 0.08)),
    ("min_speed", (-4.0, 6.0)),
    ("max_speed", (-10.0, 10.0)),
    ("speed_curve_power", (-0.12, 0.15)),
    ("curvature_speed_weight", (-0.4, 0.5)),
    ("max_wheel_step", (-10.0, 12.0)),
    ("ema_alpha", (-0.12, 0.12)),
    ("ki", (-0.5, 0.5)),
)


_worker_worlds: dict[tuple[str, str], TrackWorld] = {}


def _init_worker(worlds: dict[tuple[str, str], TrackWorld]) -> None:
    """Hand the boards to a worker process once, not with every drive."""
    cv2.setNumThreads(1)
    _worker_worlds.update(worlds)


def _drive_in_worker(cfg: AppConfig, name: str, direction: str, seed: int, randomize: bool) -> EpisodeReport:
    return _drive(cfg, _worker_worlds[(name, direction)], name, direction, seed, randomize)


def _drive(cfg: AppConfig, world: TrackWorld, name: str, direction: str, seed: int, randomize: bool) -> EpisodeReport:
    """One simulated drive on one board in one direction."""
    detector = LaneDetector(cfg.perception, profile_name=world.default_profile)
    controller = PidSpeedController(cfg.control)
    renderer = OverlayRenderer(cfg.overlay)
    pipeline = AutonomousPipeline(detector, controller, renderer)
    with SimulatorBackend(
        cfg,
        track_name=name,
        direction=direction,
        track=world,
        seed=seed,
        randomize=randomize,
    ) as backend:
        t0 = time.perf_counter()
        summary = pipeline.run(backend, recorder=None, source_path=f"sim://{name}")
        wall_s = time.perf_counter() - t0
        return backend.build_report(pipeline_summary=summary, wall_time_s=wall_s)


def _evaluate_suite(
    base_cfg: AppConfig,
    params: TunableParams,
    worlds: dict[tuple[str, str], TrackWorld],
    *,
    track_names: list[str],
    directions: list[str],
    duration_s: float,
    latency_frames: int,
    seed: int,
    randomize: bool,
    early_skip_cw_below: float | None = None,
    pool: Executor | None = None,
) -> tuple[float, dict[tuple[str, str], EpisodeReport]]:
    """Score one candidate on every board and direction; with a pool the drives run at the same time."""
    cand_cfg = params.apply_to(base_cfg)
    cand_cfg = replace(
        cand_cfg,
        simulation=replace(
            cand_cfg.simulation,
            duration_s=duration_s,
            target_laps=0,
            stop_on_offtrack=False,
            latency_frames=latency_frames,
        ),
    )

    futures = {}
    if pool is not None:
        futures = {
            (name, d): pool.submit(_drive_in_worker, cand_cfg, name, d, seed, randomize)
            for d in directions
            for name in track_names
        }

    reports: dict[tuple[str, str], EpisodeReport] = {}
    dir_means: dict[str, float] = {}
    for d_idx, direction in enumerate(directions):
        scores: list[float] = []
        for name in track_names:
            key = (name, direction)
            if pool is not None:
                rep = futures[key].result()
            else:
                rep = _drive(cand_cfg, worlds[key], name, direction, seed, randomize)
            reports[key] = rep
            scores.append(rep.score)
        dir_means[direction] = float(sum(scores) / len(scores))
        if (
            d_idx == 0
            and direction == "cw"
            and len(directions) > 1
            and early_skip_cw_below is not None
            and dir_means["cw"] < early_skip_cw_below
        ):
            for future in futures.values():
                future.cancel()
            return dir_means["cw"] - 100.0, reports

    if "cw" in dir_means and "ccw" in dir_means:
        obj = 0.6 * dir_means["cw"] + 0.4 * dir_means["ccw"]
    else:
        obj = float(sum(dir_means.values()) / len(dir_means))
    return obj, reports


def _print_comparison_table(
    title: str,
    track_names: list[str],
    directions: list[str],
    before: dict[tuple[str, str], EpisodeReport],
    after: dict[tuple[str, str], EpisodeReport],
) -> None:
    print(f"\n=== {title} ===")
    print(
        "Track           | Dir | Laps/Prog (B -> A)   | OffCnt/s (B -> A)     | "
        "T/C/L% (After)  | AvgV(m/s)   | Score (B -> A)"
    )
    print(
        "----------------+-----+----------------------+-----------------------+-"
        "----------------+-------------+------------------"
    )
    for d in directions:
        for name in track_names:
            b = before.get((name, d))
            a = after.get((name, d))
            if b is None or a is None:
                continue
            tcl_a = (
                f"{a.tracking_pct:4.1f}/{a.coasting_pct:4.1f}/{a.lost_pct:4.1f}"
                if a.tracking_pct is not None and a.coasting_pct is not None and a.lost_pct is not None
                else "n/a"
            )
            print(
                f"{name:15s} | {d:3s} | "
                f"{b.laps_completed}({b.progress_laps:4.2f})->{a.laps_completed}({a.progress_laps:4.2f})  | "
                f"{b.off_track_count:2d}/{b.off_track_seconds:4.1f}s->{a.off_track_count:2d}/{a.off_track_seconds:4.1f}s | "
                f"{tcl_a:15s} | {b.avg_speed_mps:.2f}->{a.avg_speed_mps:.2f}  | "
                f"{b.score:6.1f}->{a.score:6.1f}"
            )


def _export_tuned_yaml(base_yaml_path: Path, output_path: Path, best: TunableParams) -> None:
    raw: dict[str, Any] = yaml.safe_load(base_yaml_path.read_text(encoding="utf-8"))
    raw["control"]["kp"] = best.kp
    raw["control"]["ki"] = best.ki
    raw["control"]["kd"] = best.kd
    raw["control"]["min_speed"] = best.min_speed
    raw["control"]["max_speed"] = best.max_speed
    raw["control"]["lost_lane_speed"] = min(float(raw["control"]["lost_lane_speed"]), best.max_speed)
    raw["control"]["speed_curve_power"] = best.speed_curve_power
    raw["control"]["curvature_speed_weight"] = best.curvature_speed_weight
    raw["control"]["max_wheel_step"] = best.max_wheel_step
    raw["perception"]["lookahead_ratio"] = best.lookahead_ratio
    raw["perception"]["ema_alpha"] = best.ema_alpha

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Auto-tuned proposal generated by scripts/tune_simulator.py (config.yaml unchanged)\n"
    output_path.write_text(header + yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    load_config(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Competition Auto-Tuner over all 4 real poster boards (CW + CCW)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"), help="Base config.yaml path.")
    parser.add_argument("--output", type=Path, default=Path("configs/config.tuned.yaml"), help="Output tuned YAML path.")
    parser.add_argument("--tracks", nargs="+", default=None, help="Track names (default: all primary real tracks).")
    parser.add_argument("--directions", nargs="+", choices=("cw", "ccw"), default=["cw", "ccw"])
    parser.add_argument("--screen-duration", type=float, default=18.0, help="Fast screening duration (s).")
    parser.add_argument("--final-duration", type=float, default=60.0, help="Full verification duration (s).")
    parser.add_argument("--latency-frames", type=int, default=2, help="Conservative command latency (>=2).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--coord-passes", type=int, default=1, help="Coordinate ascent passes.")
    parser.add_argument("--random-trials", type=int, default=16, help="Random local search trials.")
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="Drives at the same time, at most one per board and direction (default: half the threads).",
    )
    parser.add_argument("--no-randomize", action="store_true", help="Disable light domain randomization.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    try:
        base_cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    mpath = Path(base_cfg.simulation.tracks_manifest)
    if args.tracks:
        track_names = [resolve_track_name(t, mpath) for t in args.tracks]
    else:
        entries = list_available_tracks(mpath)
        track_names = [e.name for e in entries if e.primary and not e.synthetic]
        if not track_names:
            track_names = ["dark_mat"]

    directions = list(dict.fromkeys(args.directions))
    randomize = not args.no_randomize
    worlds: dict[tuple[str, str], TrackWorld] = {
        (name, d): build_track(name, direction=d, seed=args.seed, manifest_path=mpath)
        for name in track_names
        for d in directions
    }
    jobs = min(args.jobs, len(worlds))
    workers = ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(worlds,)) if jobs > 1 else nullcontext()
    with workers as pool:
        return _tune(args, base_cfg, worlds, track_names, directions, randomize, pool)


def _tune(
    args: argparse.Namespace,
    base_cfg: AppConfig,
    worlds: dict[tuple[str, str], TrackWorld],
    track_names: list[str],
    directions: list[str],
    randomize: bool,
    pool: Executor | None,
) -> int:
    """Search, export the best values and compare them with the start values."""
    rng = np.random.default_rng(args.seed)

    t_start = time.perf_counter()
    eval_count = 0

    baseline_params = TunableParams.from_config(base_cfg).clamped()
    best_params = baseline_params
    best_score, best_screen_reps = _evaluate_suite(
        base_cfg,
        baseline_params,
        worlds,
        track_names=track_names,
        directions=directions,
        duration_s=args.screen_duration,
        latency_frames=args.latency_frames,
        seed=args.seed,
        randomize=randomize,
        pool=pool,
    )
    eval_count += 1
    best_cw = (
        float(sum(best_screen_reps[(n, "cw")].score for n in track_names) / len(track_names))
        if "cw" in directions
        else None
    )
    print(f"[seed] baseline: screen_obj={best_score:.1f}", flush=True)

    # Warm-start evaluations
    for label, ws_params in _WARM_STARTS:
        cand = ws_params.clamped()
        score, reps = _evaluate_suite(
            base_cfg,
            cand,
            worlds,
            track_names=track_names,
            directions=directions,
            duration_s=args.screen_duration,
            latency_frames=args.latency_frames,
            seed=args.seed,
            randomize=randomize,
            pool=pool,
        )
        eval_count += 1
        print(f"[warm] {label:22s}: screen_obj={score:.1f}", flush=True)
        if score > best_score:
            best_params, best_score, best_screen_reps = cand, score, reps
            if "cw" in directions:
                best_cw = float(sum(reps[(n, "cw")].score for n in track_names) / len(track_names))

    # Coordinate ascent passes
    for _pass in range(max(0, args.coord_passes)):
        improved = False
        for field_name, deltas in _COORD_STEPS:
            cur_val = getattr(best_params, field_name)
            for delta in deltas:
                cand = replace(best_params, **{field_name: cur_val + delta}).clamped()
                if cand == best_params:
                    continue
                skip_thr = (best_cw - 150.0) if best_cw is not None else None
                score, reps = _evaluate_suite(
                    base_cfg,
                    cand,
                    worlds,
                    track_names=track_names,
                    directions=directions,
                    duration_s=args.screen_duration,
                    latency_frames=args.latency_frames,
                    seed=args.seed,
                    randomize=randomize,
                    pool=pool,
                    early_skip_cw_below=skip_thr,
                )
                eval_count += 1
                if score > best_score:
                    best_params, best_score, best_screen_reps = cand, score, reps
                    if "cw" in directions and all((n, "cw") in reps for n in track_names):
                        best_cw = float(sum(reps[(n, "cw")].score for n in track_names) / len(track_names))
                    improved = True
                    print(f"[coord] improved {field_name}={getattr(cand, field_name)} -> {score:.1f}", flush=True)
        if not improved:
            break

    # Random local search around best candidate
    for idx in range(max(0, args.random_trials)):
        cand = TunableParams(
            kp=best_params.kp + float(rng.normal(0.0, 10.0)),
            ki=best_params.ki + float(rng.normal(0.0, 0.4)),
            kd=best_params.kd + float(rng.normal(0.0, 2.5)),
            lookahead_ratio=best_params.lookahead_ratio + float(rng.normal(0.0, 0.06)),
            min_speed=best_params.min_speed + float(rng.normal(0.0, 3.0)),
            max_speed=best_params.max_speed + float(rng.normal(0.0, 8.0)),
            speed_curve_power=best_params.speed_curve_power + float(rng.normal(0.0, 0.10)),
            curvature_speed_weight=best_params.curvature_speed_weight + float(rng.normal(0.0, 0.35)),
            max_wheel_step=best_params.max_wheel_step + float(rng.normal(0.0, 8.0)),
            ema_alpha=best_params.ema_alpha + float(rng.normal(0.0, 0.08)),
        ).clamped()
        if cand == best_params:
            continue
        skip_thr = (best_cw - 150.0) if best_cw is not None else None
        score, reps = _evaluate_suite(
            base_cfg,
            cand,
            worlds,
            track_names=track_names,
            directions=directions,
            duration_s=args.screen_duration,
            latency_frames=args.latency_frames,
            seed=args.seed,
            randomize=randomize,
            pool=pool,
            early_skip_cw_below=skip_thr,
        )
        eval_count += 1
        if score > best_score:
            best_params, best_score, best_screen_reps = cand, score, reps
            if "cw" in directions and all((n, "cw") in reps for n in track_names):
                best_cw = float(sum(reps[(n, "cw")].score for n in track_names) / len(track_names))
            print(f"[rand {idx+1}] improved -> {score:.1f}", flush=True)

    _export_tuned_yaml(args.config, args.output, best_params)

    # Stage 2: full verification (e.g., 60s) on ALL tracks & directions for baseline vs tuned
    base_final_score, base_final = _evaluate_suite(
        base_cfg,
        baseline_params,
        worlds,
        track_names=track_names,
        directions=directions,
        duration_s=args.final_duration,
        latency_frames=args.latency_frames,
        seed=args.seed,
        randomize=randomize,
        pool=pool,
    )
    tuned_final_score, tuned_final = _evaluate_suite(
        base_cfg,
        best_params,
        worlds,
        track_names=track_names,
        directions=directions,
        duration_s=args.final_duration,
        latency_frames=args.latency_frames,
        seed=args.seed,
        randomize=randomize,
        pool=pool,
    )

    # Robustness check at latency_frames = 3 (20s across all tracks & directions)
    _, rob_lat3_base = _evaluate_suite(
        base_cfg,
        baseline_params,
        worlds,
        track_names=track_names,
        directions=directions,
        duration_s=min(25.0, args.final_duration),
        latency_frames=max(3, args.latency_frames + 1),
        seed=args.seed,
        randomize=randomize,
        pool=pool,
    )
    rob_lat3_score, rob_lat3_tuned = _evaluate_suite(
        base_cfg,
        best_params,
        worlds,
        track_names=track_names,
        directions=directions,
        duration_s=min(25.0, args.final_duration),
        latency_frames=max(3, args.latency_frames + 1),
        seed=args.seed,
        randomize=randomize,
        pool=pool,
    )

    elapsed = time.perf_counter() - t_start
    print(f"\n=== Auto-Tuner Complete ({eval_count} screen evals in {elapsed:.1f}s) ===")
    _print_comparison_table(
        f"FULL {args.final_duration:.0f}s VERIFICATION (latency_frames={args.latency_frames})",
        track_names,
        directions,
        base_final,
        tuned_final,
    )
    print(
        f"Weighted mean score ({args.final_duration:.0f}s, lat={args.latency_frames}): "
        f"BEFORE={base_final_score:.2f} -> AFTER={tuned_final_score:.2f} (delta={tuned_final_score - base_final_score:+.2f})"
    )
    _print_comparison_table(
        f"ROBUSTNESS CHECK ({min(25.0, args.final_duration):.0f}s, latency_frames={max(3, args.latency_frames + 1)})",
        track_names,
        directions,
        rob_lat3_base,
        rob_lat3_tuned,
    )
    print(f"Robustness mean score (lat=3): AFTER={rob_lat3_score:.2f}")
    print(f"\nParams BEFORE: {baseline_params}")
    print(f"Params AFTER : {best_params}")
    print(f"Saved validated proposal to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
