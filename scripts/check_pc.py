"""Measure how fast this computer does what the car needs, and say what is missing.

python scripts/check_pc.py            about 20 seconds
python scripts/check_pc.py --yolo yolo26n.pt    also the detector (downloads the file the first time)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import platform
import sys
import threading
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autonomous_rc.config import load_config  # noqa: E402
from autonomous_rc.control.pid_controller import PidSpeedController  # noqa: E402
from autonomous_rc.mapping.visual_odometry import Lens, VisualOdometry  # noqa: E402
from autonomous_rc.perception.lane_detector import LaneDetector  # noqa: E402
from autonomous_rc.perception.overlay import OverlayRenderer  # noqa: E402
from autonomous_rc.simulation import SimulatorBackend  # noqa: E402
from autonomous_rc.simulation.city import build_city_track  # noqa: E402

FRAME_MS = 1000.0 / 25.3
NOT_IN_GIT = ("runs", "reference", "assets", "my_signs", "datasets")


def pictures(count: int) -> list:
    """Frames in the size of the real camera."""
    cfg = load_config("config.live_v6.yaml")
    sim = replace(cfg.simulation, width=1280, height=720, duration_s=60.0)
    out, detector, controller = [], LaneDetector(cfg.perception), PidSpeedController(cfg.control)
    with SimulatorBackend(cfg, track=build_city_track(), sim_cfg=sim) as backend:
        while len(out) < count and (packet := backend.read_frame()) is not None:
            out.append(packet)
            backend.send_command(controller.compute(detector.detect(packet), packet.timestamp))
    return out


def loop_times(packets: list, rounds: int = 3) -> dict[str, np.ndarray]:
    """Milliseconds per frame of each part of the live loop."""
    cfg = load_config("config.live_v6.yaml")
    m = cfg.mapping
    detector, controller, renderer = LaneDetector(cfg.perception), PidSpeedController(cfg.control), OverlayRenderer(cfg.overlay)
    eyes = VisualOdometry(Lens(m.horizon_ratio, m.focal_ratio, m.barrel_k1), m.camera_height_m)
    times: dict[str, list[float]] = {"lane + steering": [], "motion from pictures": [], "drawing the screen": []}
    for r in range(rounds):
        for p in packets:
            t0 = time.perf_counter()
            lane = detector.detect(p)
            command = controller.compute(lane, p.timestamp + 100.0 * r)
            t1 = time.perf_counter()
            eyes.step(p.image)
            t2 = time.perf_counter()
            renderer.render(p.image, lane, command, 25.0, "x")
            for name, ms in zip(times, (t1 - t0, t2 - t1, time.perf_counter() - t2)):
                times[name].append(1000.0 * ms)
    return {name: np.array(v[5:]) for name, v in times.items()}


def show(title: str, times: dict[str, np.ndarray]) -> None:
    print(f"\n{title}  (one frame lasts {FRAME_MS:.0f} ms)")
    for name, v in times.items():
        print(f"  {name:22s} usually {np.median(v):5.1f} ms, slowest 1 % {np.percentile(v, 99):5.1f} ms")


def _simulate(seed: int) -> float:
    cv2.setNumThreads(1)
    cfg = load_config("config.live_v6.yaml")
    detector, controller = LaneDetector(cfg.perception), PidSpeedController(cfg.control)
    with SimulatorBackend(cfg, track=build_city_track(), sim_cfg=replace(cfg.simulation, duration_s=8.0), seed=seed) as backend:
        while (packet := backend.read_frame()) is not None:
            backend.send_command(controller.compute(detector.detect(packet), packet.timestamp))
    return 8.0


def simulator_speed() -> None:
    print("\nSimulator, one core per process")
    cores = os.cpu_count() or 1
    for jobs in sorted({1, max(1, cores // 2), max(1, cores - 1)}):
        with ProcessPoolExecutor(jobs) as pool:
            list(pool.map(_warm, range(jobs)))
            t0 = time.perf_counter()
            driven = sum(pool.map(_simulate, range(jobs)))
        print(f"  {jobs:2d} processes: {driven / (time.perf_counter() - t0):5.1f} x real time")


def _warm(_: int) -> None:
    load_config("config.live_v6.yaml")


def detector_speed(weights: str, packets: list) -> None:
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(weights)
    images = [p.image for p in packets]
    for size in (640, 960, 1280):
        for image in images[:5]:
            model.predict(image, imgsz=size, device=device, half=device == 0, verbose=False)
        times = []
        for image in images[:60]:
            t0 = time.perf_counter()
            model.predict(image, imgsz=size, device=device, half=device == 0, verbose=False)
            times.append(1000.0 * (time.perf_counter() - t0))
        print(f"  {weights} at {size}: usually {np.median(times):.1f} ms, slowest 1 % {np.percentile(times, 99):.1f} ms on {device}")
    # What counts in the end: does the detector on its own thread slow down the driving loop?
    stop = threading.Event()

    def busy() -> None:
        while not stop.is_set():
            model.predict(images[0], imgsz=960, device=device, half=device == 0, verbose=False)

    worker = threading.Thread(target=busy, daemon=True)
    worker.start()
    both = loop_times(packets, 1)
    stop.set()
    worker.join()
    show("Driving loop while the detector works on another thread", both)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yolo", metavar="WEIGHTS", help="also measure this detector, e.g. yolo26n.pt")
    args = p.parse_args()
    os.chdir(ROOT)
    print(f"{platform.platform()}, {os.cpu_count()} threads, Python {platform.python_version()}, OpenCV {cv2.__version__}")
    if importlib.util.find_spec("torch") is None:
        print("PyTorch: not installed (only needed for a neural detector)")
    else:
        import torch

        if torch.cuda.is_available():
            print(f"PyTorch {torch.__version__}: {torch.cuda.get_device_name(0)}, test sum {float(torch.ones(1000, device='cuda').sum()):.0f} of 1000")
        else:
            print(f"PyTorch {torch.__version__}: NO GPU. Reinstall with scripts/setup_pc.ps1 -Gpu and update the NVIDIA driver.")
    missing = [d for d in NOT_IN_GIT if not (ROOT / d).exists()]
    if missing:
        print(f"Not here, because git does not carry them: {', '.join(missing)} (copy them from the old computer if you need them)")
    packets = pictures(120)
    show("Driving loop, 1280x720", loop_times(packets))
    simulator_speed()
    if args.yolo:
        print("\nDetector")
        detector_speed(args.yolo, packets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
