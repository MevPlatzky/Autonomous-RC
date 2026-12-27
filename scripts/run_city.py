"""Drive the simulated city: traffic lights, signs, people, obstacles, other cars.

python scripts/run_city.py                              every scenario, pass or fail
python scripts/run_city.py --scenario rush_hour --show  watch one
python scripts/run_city.py --park --seeds 8              park backwards, bay on the right (cw) and on the left (ccw)
python scripts/run_city.py --junctions --seeds 3         turn at every junction, around the left and the right block
python scripts/run_city.py --draw board.png             the board seen from above, to copy on paper
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autonomous_rc.behavior import CityDriver  # noqa: E402
from autonomous_rc.config import load_config  # noqa: E402
from autonomous_rc.control.pid_controller import PidSpeedController  # noqa: E402
from autonomous_rc.core.types import FramePacket  # noqa: E402
from autonomous_rc.perception.lane_detector import LaneDetector  # noqa: E402
from autonomous_rc.perception.overlay import OverlayRenderer  # noqa: E402
from autonomous_rc.pipeline import AutonomousPipeline, StepResult  # noqa: E402
from autonomous_rc.recording.race_recorder import RaceRecorder  # noqa: E402
from autonomous_rc.simulation.city import BOARD_COLORS, build_city_track, draw_city_board  # noqa: E402
from autonomous_rc.simulation.junction_trial import JunctionResult, run_junctions  # noqa: E402
from autonomous_rc.simulation.parking_trial import ParkingResult, run_parking  # noqa: E402
from autonomous_rc.simulation.city_backend import SCENARIO_FILE, CityBackend, CityReport, SensorModel, load_scenarios  # noqa: E402


def run(name: str, args: argparse.Namespace, seed: int, direction: str) -> CityReport:
    cfg = load_config(args.config)
    scenario = load_scenarios(args.scenarios)[name]
    sim = replace(cfg.simulation, duration_s=args.duration, width=1280 if args.hd else cfg.simulation.width, height=720 if args.hd else cfg.simulation.height)
    sensor = SensorModel(range_m=args.sight, miss_rate=args.miss, delay_frames=args.delay, false_rate=args.false_rate)
    track = build_city_track("ring", direction=direction, color=args.color)
    with CityBackend(cfg, track, scenario, sim_cfg=sim, sensor=sensor, seed=seed, randomize=seed > 0) as backend:
        city = CityDriver(cfg)
        pipeline = AutonomousPipeline(LaneDetector(cfg.perception, profile_name=track.default_profile), PidSpeedController(cfg.control),
                                      OverlayRenderer(cfg.overlay), city=city, sensor=backend)
        recorder = RaceRecorder(cfg.recorder, width=sim.width, height=sim.height, fps=sim.fps, run_name=f"city_{name}") if args.record else None

        def show(_packet: FramePacket, result: StepResult) -> bool:
            cv2.imshow("City", result.overlay_image)
            cv2.imshow("From above", backend.render_minimap(420, 300))
            return cv2.waitKey(round(1000 / sim.fps)) & 0xFF not in (27, ord("q"))

        pipeline.run(backend, recorder=recorder, on_step=show if args.show else None, source_path=f"sim://city/{name}")
        return backend.city_report()


def _job(job: tuple[str, argparse.Namespace, int, str]) -> tuple[CityReport, int, str]:
    cv2.setNumThreads(1)
    name, args, seed, direction = job
    return run(name, args, seed, direction), seed, direction


def _park(job: tuple[argparse.Namespace, int, str]) -> tuple[ParkingResult, int, str]:
    cv2.setNumThreads(1)
    args, seed, direction = job
    return run_parking(load_config(args.config), direction, seed=seed, color=args.color), seed, direction


def _turn(job: tuple[argparse.Namespace, int, str, str]) -> tuple[JunctionResult, int, str, str]:
    cv2.setNumThreads(1)
    args, seed, direction, route = job
    return run_junctions(load_config(args.config), route, direction, seed=seed), seed, direction, route


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.city.yaml")
    p.add_argument("--scenarios", default=str(SCENARIO_FILE))
    p.add_argument("--scenario", nargs="*", help="names; default all")
    p.add_argument("--direction", choices=("cw", "ccw", "both"), default="both")
    p.add_argument("--color", choices=sorted(BOARD_COLORS), default="white")
    p.add_argument("--seeds", type=int, default=1, help="runs per scenario; from the second on with random light and start")
    p.add_argument("--duration", type=float, default=22.0)
    p.add_argument("--sight", type=float, default=0.60, help="metres from which things are detected")
    p.add_argument("--miss", type=float, default=0.15, help="share of pictures in which a thing is missed")
    p.add_argument("--delay", type=int, default=3, help="pictures until a detection arrives")
    p.add_argument("--false-rate", type=float, default=0.0, help="share of pictures with a ghost obstacle")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--hd", action="store_true", help="1280x720 like the real camera")
    p.add_argument("--show", action="store_true")
    p.add_argument("--record", action="store_true", help="save the three race files under runs/")
    p.add_argument("--park", action="store_true", help="reverse parking instead of the scenarios")
    p.add_argument("--junctions", action="store_true", help="turning at junctions instead of the scenarios")
    p.add_argument("--draw", type=Path, help="only save the board as a picture")
    args = p.parse_args()
    if args.draw is not None:
        if not cv2.imwrite(str(args.draw), draw_city_board(args.color)):
            raise SystemExit(f"Could not write {args.draw}")
        print(f"Saved {args.draw} (1 pixel = 1 mm, 140 x 100 cm)")
        return 0
    directions = ("cw", "ccw") if args.direction == "both" else (args.direction,)
    if args.park:
        tries = [(args, s, d) for d in directions for s in range(args.seeds)]
        good = 0
        with ProcessPoolExecutor(min(args.jobs, len(tries))) as pool:
            for result, seed, direction in pool.map(_park, tries):
                good += result.parked
                print(f"{'ok  ' if result.parked else 'FAIL'} {direction:3s} #{seed}  {result.seconds} s, {result.side_cm:+.1f} cm from the middle, "
                      f"{result.angle_deg:+.1f} deg, {result.over_line_cm} cm over a line, {result.sticking_out_cm} cm on the road ({result.state})", flush=True)
        print(f"{good} of {len(tries)} parked between the lines")
        return 0 if good == len(tries) else 1
    if args.junctions:
        drives = [(args, s, d, r) for r in ("left", "right") for d in directions for s in range(args.seeds)]
        bad = 0
        with ProcessPoolExecutor(min(args.jobs, len(drives))) as pool:
            for turned, seed, direction, route in pool.map(_turn, drives):
                bad += turned.exits > 0 or turned.laps < 1.0
                print(f"{'FAIL' if turned.exits or turned.laps < 1.0 else 'ok  '} {route:5s} block {direction:3s} #{seed}  {turned.turns} turns, {turned.laps:.2f} laps, "
                      f"{turned.exits} exits, at most {turned.max_side_cm} cm from the middle line", flush=True)
        print(f"{len(drives) - bad} of {len(drives)} drives without leaving the road")
        return 1 if bad else 0
    known = load_scenarios(args.scenarios)
    names = args.scenario or list(known)
    if missing := [n for n in names if n not in known]:
        p.error(f"unknown scenario {', '.join(missing)}; available: {', '.join(known)}")
    jobs = [(n, args, s, d) for n in names for d in directions for s in range(args.seeds)]
    failed = 0
    with ProcessPoolExecutor(1 if args.show else min(args.jobs, len(jobs))) as pool:
        for report, seed, direction in pool.map(_job, jobs):
            failed += not report.passed
            gap = "" if report.min_gap_cm is None else f", nearest {report.min_gap_cm} cm"
            print(f"{'ok  ' if report.passed else 'FAIL'} {report.scenario:20s} {direction:3s} #{seed}  {report.reached_m:.2f} m, {report.stops} stops"
                  f" {report.stop_gaps_cm}, {report.seconds_standing} s standing{gap}  {'; '.join(report.problems)}", flush=True)
    print(f"{len(jobs) - failed} of {len(jobs)} runs passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
