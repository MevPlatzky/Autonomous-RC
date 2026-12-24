"""Fast headless Auto-Tuner (Coordinate Search + Random Local Search) over real FPV tracks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import time
from typing import Any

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
    kp: float
    ki: float
    kd: float
    lookahead_ratio: float
    min_speed: float
    max_speed: float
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
            ema_alpha=cfg.perception.ema_alpha,
        )

    def clamped(self) -> TunableParams:
        min_s = float(np.clip(self.min_speed, 5.0, 90.0))
        max_s = float(np.clip(self.max_speed, min_s + 5.0, 100.0))
        return TunableParams(
            kp=round(float(np.clip(self.kp, 10.0, 90.0)), 3),
            ki=round(float(np.clip(self.ki, 0.0, 12.0)), 3),
            kd=round(float(np.clip(self.kd, 0.0, 25.0)), 3),
            lookahead_ratio=round(float(np.clip(self.lookahead_ratio, 0.15, 0.85)), 3),
            min_speed=round(min_s, 2),
            max_speed=round(max_s, 2),
            ema_alpha=round(float(np.clip(self.ema_alpha, 0.15, 0.90)), 3),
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
        )
        perception = replace(
            cfg.perception,
            lookahead_ratio=p.lookahead_ratio,
            ema_alpha=p.ema_alpha,
        )
        return replace(cfg, control=control, perception=perception)


_COORD_STEPS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("kp", (-8.0, 8.0, 16.0)),
    ("kd", (-3.0, 3.0)),
    ("ki", (-0.8, 0.8)),
    ("lookahead_ratio", (-0.10, 0.10)),
    ("min_speed", (-8.0, 8.0)),
    ("max_speed", (-10.0, 10.0)),
    ("ema_alpha", (-0.12, 0.12)),
)


def _evaluate_candidate(
    base_cfg: AppConfig,
    params: TunableParams,
    tracks: dict[str, TrackWorld],
    *,
    direction: str,
    seed: int,
    randomize: bool,
) -> tuple[float, dict[str, EpisodeReport]]:
    cand_cfg = params.apply_to(base_cfg)
    reports: dict[str, EpisodeReport] = {}
    scores: list[float] = []
    for name, world in tracks.items():
        detector = LaneDetector(cand_cfg.perception, profile_name=world.default_profile)
        controller = PidSpeedController(cand_cfg.control)
        renderer = OverlayRenderer(cand_cfg.overlay)
        pipeline = AutonomousPipeline(detector, controller, renderer)

        with SimulatorBackend(
            cand_cfg,
            track_name=name,
            direction=direction,
            track=world,
            seed=seed,
            randomize=randomize,
        ) as backend:
            t0 = time.perf_counter()
            summary = pipeline.run(backend, recorder=None, source_path=f"sim://{name}")
            wall_s = time.perf_counter() - t0
            rep = backend.build_report(pipeline_summary=summary, wall_time_s=wall_s)
        reports[name] = rep
        scores.append(rep.score)

    return float(sum(scores) / len(scores)), reports


def _format_reports(
    label: str,
    track_names: list[str],
    mean_score: float,
    reports: dict[str, EpisodeReport],
) -> str:
    lines = [f"{label}: mean_score={mean_score:.2f}"]
    for name in track_names:
        r = reports[name]
        lap = f"{r.first_lap_time_s:.2f}s" if r.first_lap_time_s is not None else "DNF"
        lines.append(
            f"  {name:15s} | score={r.score:7.2f} | lap={lap:>7s} | dist={r.distance_m:5.2f}m | "
            f"off={r.off_track_count} ({r.off_track_seconds:4.1f}s) | zigzag={r.steering_zigzag:.2f}"
        )
    return "\n".join(lines)


def _export_tuned_yaml(base_yaml_path: Path, output_path: Path, best: TunableParams) -> None:
    raw: dict[str, Any] = yaml.safe_load(base_yaml_path.read_text(encoding="utf-8"))
    raw["control"]["kp"] = best.kp
    raw["control"]["ki"] = best.ki
    raw["control"]["kd"] = best.kd
    raw["control"]["min_speed"] = best.min_speed
    raw["control"]["max_speed"] = best.max_speed
    raw["control"]["lost_lane_speed"] = min(float(raw["control"]["lost_lane_speed"]), best.max_speed)
    raw["perception"]["lookahead_ratio"] = best.lookahead_ratio
    raw["perception"]["ema_alpha"] = best.ema_alpha

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Auto-tuned proposal generated by scripts/tune_simulator.py (config.yaml unchanged)\n"
    output_path.write_text(header + yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    load_config(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Coordinate + Random Search Auto-Tuner over real rectified FPV tracks."
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Base config.yaml path.")
    parser.add_argument("--output", type=Path, default=Path("config.tuned.yaml"), help="Output tuned YAML path.")
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=None,
        help="Track names from sim_tracks.yaml (default: primary real tracks).",
    )
    parser.add_argument("--direction", choices=("ccw", "cw"), default=None, help="Loop direction.")
    parser.add_argument("--duration", type=float, default=None, help="Evaluation duration per track (seconds).")
    parser.add_argument("--max-time", type=float, default=None, help="Alias for --duration.")
    parser.add_argument("--seed", type=int, default=42, help="Fixed RNG seed for reproducible evaluation.")
    parser.add_argument("--coord-passes", type=int, default=1, help="Number of coordinate-search passes.")
    parser.add_argument("--random-trials", type=int, default=10, help="Random local search trials.")
    parser.add_argument("--no-randomize", action="store_true", help="Disable light domain randomization.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        base_cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    sim = base_cfg.simulation
    direction = args.direction or sim.default_direction
    dur = args.duration if args.duration is not None else args.max_time
    if dur is not None:
        sim = replace(sim, duration_s=dur)
    sim = replace(sim, target_laps=0, default_direction=direction)
    base_cfg = replace(base_cfg, simulation=sim)

    mpath = Path(sim.tracks_manifest)
    if args.tracks:
        track_names = [resolve_track_name(t, mpath) for t in args.tracks]
    else:
        entries = list_available_tracks(mpath)
        track_names = [e.name for e in entries if e.primary and not e.synthetic]
        if not track_names:
            track_names = ["dark_mat"]

    randomize = not args.no_randomize
    tracks = {
        name: build_track(name, direction=direction, seed=args.seed, manifest_path=mpath)
        for name in track_names
    }
    rng = np.random.default_rng(args.seed)

    baseline_params = TunableParams.from_config(base_cfg).clamped()
    baseline_score, baseline_reports = _evaluate_candidate(
        base_cfg, baseline_params, tracks, direction=direction, seed=args.seed, randomize=randomize
    )
    best_params = baseline_params
    best_score = baseline_score
    best_reports = baseline_reports

    eval_count = 1
    t_start = time.perf_counter()

    for _pass in range(max(0, args.coord_passes)):
        improved = False
        for field_name, deltas in _COORD_STEPS:
            cur_val = getattr(best_params, field_name)
            for delta in deltas:
                cand = replace(best_params, **{field_name: cur_val + delta}).clamped()
                if cand == best_params:
                    continue
                score, reports = _evaluate_candidate(
                    base_cfg, cand, tracks, direction=direction, seed=args.seed, randomize=randomize
                )
                eval_count += 1
                if score > best_score:
                    best_params, best_score, best_reports = cand, score, reports
                    improved = True
        if not improved:
            break

    for _ in range(max(0, args.random_trials)):
        cand = TunableParams(
            kp=best_params.kp + float(rng.normal(0.0, 6.0)),
            ki=best_params.ki + float(rng.normal(0.0, 0.5)),
            kd=best_params.kd + float(rng.normal(0.0, 2.0)),
            lookahead_ratio=best_params.lookahead_ratio + float(rng.normal(0.0, 0.06)),
            min_speed=best_params.min_speed + float(rng.normal(0.0, 5.0)),
            max_speed=best_params.max_speed + float(rng.normal(0.0, 8.0)),
            ema_alpha=best_params.ema_alpha + float(rng.normal(0.0, 0.08)),
        ).clamped()
        if cand == best_params:
            continue
        score, reports = _evaluate_candidate(
            base_cfg, cand, tracks, direction=direction, seed=args.seed, randomize=randomize
        )
        eval_count += 1
        if score > best_score:
            best_params, best_score, best_reports = cand, score, reports

    elapsed = time.perf_counter() - t_start
    _export_tuned_yaml(args.config, args.output, best_params)

    print(f"=== Auto-Tuner Complete ({eval_count} evals in {elapsed:.1f}s) ===")
    print(_format_reports("BEFORE", track_names, baseline_score, baseline_reports))
    print(_format_reports("AFTER ", track_names, best_score, best_reports))
    print(f"Delta mean score: {best_score - baseline_score:+.2f}")
    print(f"Params BEFORE: {baseline_params}")
    print(f"Params AFTER : {best_params}")
    print(f"Saved validated proposal to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
