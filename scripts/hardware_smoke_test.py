"""Interactive Hardware Smoke Test & RTSP Sub-Stream Prober (Phase 1)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
import sys
import time

# Allow running directly as `python scripts/hardware_smoke_test.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import cv2
import numpy as np

from autonomous_rc.backends.physical import PhysicalCarBackend
from autonomous_rc.config import AppConfig, load_config
from autonomous_rc.core.types import BatteryLevel, CameraProfileReport, ControlCommand
from autonomous_rc.hardware.rtsp_reader import StreamProbeResult, probe_rtsp_streams


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive Hardware Smoke Test for the Wi-Fi FPV RC car."
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to the unified YAML configuration file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--clip-duration",
        type=float,
        default=None,
        help="Sample clip recording duration in seconds (default: smoke_test.default_clip_duration_s).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening a GUI preview window.",
    )
    parser.add_argument(
        "--probe-streams",
        action="store_true",
        help="Probe configured RTSP sub-stream candidates and exit without sending drive commands.",
    )
    return parser.parse_args(argv)


def format_probe_table(results: Sequence[StreamProbeResult]) -> str:
    """Format RTSP sub-stream probe results into a readable console table."""
    lines = [
        "=== RTSP Stream Probe ===",
        f"{'URL':<38} {'Status':<7} {'Resolution':<12} {'FPS':<6}",
    ]
    for res in results:
        if res.opened:
            resolution = f"{res.width} x {res.height}"
            lines.append(f"{res.url:<38} {'OPEN':<7} {resolution:<12} {res.measured_fps:.1f}")
        else:
            err = f" ({res.error})" if res.error else ""
            lines.append(f"{res.url:<38} {'FAIL':<7} {'-':<12} {'-':<6}{err}")
    return "\n".join(lines)


def format_profile_report(report: CameraProfileReport) -> str:
    """Format a CameraProfileReport for console output."""
    return "\n".join(
        [
            "=== Camera Profile Report ===",
            f"Clip:          {report.clip_path}",
            f"Resolution:    {report.width} x {report.height}",
            f"Frames:        {report.frame_count}",
            f"Duration:      {report.duration_s:.2f} s",
            f"Effective FPS: {report.effective_fps:.2f}",
        ]
    )


class ClipRecorder:
    """Writes raw unmodified FPV frames to MP4 and produces a CameraProfileReport."""

    def __init__(
        self,
        output_dir: str | Path,
        duration_s: float,
        *,
        fps_hint: float = 25.0,
        clock: callable = time.monotonic,
    ) -> None:
        self._output_dir = Path(output_dir)
        self._duration_s = float(duration_s)
        self._fps_hint = float(fps_hint) if fps_hint > 0.0 else 25.0
        self._clock = clock

        self._writer: cv2.VideoWriter | None = None
        self._clip_path: Path | None = None
        self._start_time: float | None = None
        self._frame_count = 0
        self._width = 0
        self._height = 0
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def elapsed_s(self) -> float:
        if not self._active or self._start_time is None:
            return 0.0
        return max(0.0, self._clock() - self._start_time)

    def start(self, first_frame: np.ndarray) -> Path:
        """Start recording into a timestamped folder under output_dir."""
        if self._active:
            assert self._clip_path is not None
            return self._clip_path

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self._output_dir / f"smoke_test_{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        clip_path = run_dir / "sample.mp4"

        height, width = first_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(clip_path), fourcc, self._fps_hint, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open MP4 VideoWriter at: {clip_path}")

        self._writer = writer
        self._clip_path = clip_path
        self._width = width
        self._height = height
        self._frame_count = 0
        self._start_time = self._clock()
        self._active = True
        self.write(first_frame)
        return clip_path

    def write(self, raw_frame: np.ndarray) -> CameraProfileReport | None:
        """Append a raw frame; auto-finalizes and returns report when duration elapses."""
        if not self._active or self._writer is None:
            return None
        self._writer.write(raw_frame)
        self._frame_count += 1
        if self.elapsed_s >= self._duration_s:
            return self.stop()
        return None

    def stop(self) -> CameraProfileReport | None:
        """Finalize the MP4 file safely and return the CameraProfileReport."""
        if not self._active:
            return None
        elapsed = max(self.elapsed_s, 1e-6)
        self._active = False
        if self._writer is not None:
            try:
                self._writer.release()
            finally:
                self._writer = None
        clip_path = str(self._clip_path) if self._clip_path is not None else ""
        return CameraProfileReport(
            clip_path=clip_path,
            width=self._width,
            height=self._height,
            frame_count=self._frame_count,
            duration_s=elapsed,
            effective_fps=self._frame_count / elapsed,
        )


def _battery_color(level: BatteryLevel) -> tuple[int, int, int]:
    if level == BatteryLevel.FULL:
        return (0, 220, 0)
    if level == BatteryLevel.MEDIUM:
        return (0, 180, 255)
    return (0, 0, 255)


def draw_hud(
    frame: np.ndarray,
    config: AppConfig,
    *,
    command: ControlCommand,
    reversing: bool,
    raw_steering: int,
    raw_throttle: int,
    fps: float,
    age_ms: float,
    battery: BatteryLevel,
    is_estopped: bool,
    is_faulted: bool,
    fault_reason: str | None,
    rec_elapsed_s: float | None,
) -> np.ndarray:
    """Resize a copy of the frame for display and draw the smoke-test HUD overlay."""
    display = cv2.resize(
        frame,
        (config.smoke_test.display_width, config.smoke_test.display_height),
    )
    h, w = display.shape[:2]

    speed_text = "REVERSE TEST" if reversing else f"{command.speed:5.1f}%"
    cv2.putText(
        display,
        f"Wheel: {command.wheel:5.1f}% | Speed: {speed_text}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        display,
        f"RAW: ST={raw_steering:3d} TH={raw_throttle:3d} | FPS: {fps:4.1f} | Age: {age_ms:4.0f} ms",
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
    )
    cv2.putText(
        display,
        f"Battery: {battery.value}",
        (12, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        _battery_color(battery),
        2,
    )

    if rec_elapsed_s is not None:
        cv2.putText(
            display,
            f"REC {rec_elapsed_s:.1f}s",
            (w - 125, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )

    if is_faulted:
        banner = f"FAULT STOPPED: {fault_reason or 'unknown'}"
        cv2.rectangle(display, (0, h // 2 - 24), (w, h // 2 + 16), (0, 0, 180), -1)
        cv2.putText(
            display, banner[:58], (12, h // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2
        )
    elif is_estopped:
        cv2.rectangle(display, (0, h // 2 - 24), (w, h // 2 + 16), (0, 60, 200), -1)
        cv2.putText(
            display,
            "ESTOPPED - Press E to re-arm",
            (12, h // 2 + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    elif battery == BatteryLevel.EMPTY:
        cv2.putText(
            display,
            "WARNING: Battery Empty - recharge or press B after swap",
            (12, h - 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 0, 255),
            2,
        )

    cv2.putText(
        display,
        "W/S drive | A/D steer | C ctr | SPACE stop | X ESTOP | E rearm | R rec | B batt | Q quit",
        (10, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (255, 255, 255),
        1,
    )
    return display


def _print_connection_help(config: AppConfig, err: Exception) -> None:
    print(f"ERROR: Could not connect to the RC car video stream ({err}).")
    print("Troubleshooting checklist:")
    print("  1. Power on the RC car and join its Wi-Fi network (e.g., FPV-XXXX).")
    print(f"  2. Confirm car IP ({config.car.ip}) and RTSP URL ({config.car.rtsp_url}) in configs/config.yaml.")
    print("  3. Sanity-check the stream in VLC (Media > Open Network Stream).")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    clip_duration = (
        args.clip_duration
        if args.clip_duration is not None
        else config.smoke_test.default_clip_duration_s
    )

    if args.probe_streams:
        results = probe_rtsp_streams(
            config.car.rtsp_substream_candidates,
            rtsp_transport=config.car.rtsp_transport,
            ffmpeg_options=config.car.rtsp_ffmpeg_options,
            buffer_size=config.car.rtsp_buffer_size,
        )
        print(format_probe_table(results))
        return 0

    backend = PhysicalCarBackend(config)
    try:
        backend.open()
    except Exception as exc:
        _print_connection_help(config, exc)
        return 1

    window_name = "Hardware Smoke Test - CLICK HERE"
    wheel = 50.0
    speed = 0.0
    reversing = False
    step = config.steering.step_percent
    fwd_speed = config.smoke_test.default_forward_speed

    meta = backend.get_metadata()
    recorder = ClipRecorder(
        config.smoke_test.output_dir,
        clip_duration,
        fps_hint=meta.fps,
    )

    last_frame_idx = -1
    fps_window_start = time.monotonic()
    fps_frame_count = 0
    measured_fps = 0.0
    headless_started = False

    print("Connected to RC car. Click the preview window (English keyboard layout).")
    print("Controls: W/S drive | A/D steer | C center | SPACE stop | X ESTOP | E re-arm | R rec | B reset batt | Q/ESC quit")

    try:
        while True:
            pkt = backend.read_frame()
            if pkt is None:
                time.sleep(0.01)
                continue

            if pkt.frame_idx != last_frame_idx:
                last_frame_idx = pkt.frame_idx
                fps_frame_count += 1
                now = time.monotonic()
                dt = now - fps_window_start
                if dt >= 0.5:
                    measured_fps = fps_frame_count / dt
                    fps_window_start = now
                    fps_frame_count = 0

                if args.no_display and not headless_started:
                    headless_started = True
                    path = recorder.start(pkt.image)
                    print(f"Headless recording started: {path}")
                elif recorder.active:
                    report = recorder.write(pkt.image)
                    if report is not None:
                        print(format_profile_report(report))
                        if args.no_display:
                            break

            if args.no_display:
                time.sleep(0.005)
                continue

            raw = backend.last_raw_command
            preview = draw_hud(
                pkt.image,
                config,
                command=ControlCommand(wheel=wheel, speed=speed),
                reversing=reversing,
                raw_steering=raw.steering,
                raw_throttle=raw.throttle,
                fps=measured_fps,
                age_ms=backend.frame_age_ms(),
                battery=backend.get_battery_status(),
                is_estopped=backend.is_estopped,
                is_faulted=backend.is_faulted,
                fault_reason=backend.fault_reason,
                rec_elapsed_s=recorder.elapsed_s if recorder.active else None,
            )
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(1)
            if key == -1:
                continue
            key &= 0xFF

            if key in {27, ord("q")}:
                break
            elif key == ord("w"):
                reversing = False
                speed = fwd_speed
                backend.send_command(ControlCommand(wheel=wheel, speed=speed))
            elif key == ord("s"):
                reversing = True
                speed = 0.0
                backend.send_reverse_smoke_test(wheel=wheel)
            elif key == ord("a"):
                wheel = max(0.0, wheel - step)
                if reversing:
                    backend.send_reverse_smoke_test(wheel=wheel)
                else:
                    backend.send_command(ControlCommand(wheel=wheel, speed=speed))
            elif key == ord("d"):
                wheel = min(100.0, wheel + step)
                if reversing:
                    backend.send_reverse_smoke_test(wheel=wheel)
                else:
                    backend.send_command(ControlCommand(wheel=wheel, speed=speed))
            elif key == ord("c"):
                wheel = 50.0
                if reversing:
                    backend.send_reverse_smoke_test(wheel=wheel)
                else:
                    backend.send_command(ControlCommand(wheel=wheel, speed=speed))
            elif key == ord(" "):
                reversing = False
                speed = 0.0
                backend.send_command(ControlCommand(wheel=wheel, speed=0.0))
            elif key == ord("x"):
                reversing = False
                wheel = 50.0
                speed = 0.0
                backend.emergency_stop()
            elif key == ord("e"):
                if backend.clear_emergency_stop():
                    print("Re-armed from Emergency Stop.")
                else:
                    print("Cannot re-arm: backend is not ESTOPPED or video stream is unhealthy.")
            elif key == ord("r"):
                if not recorder.active:
                    path = recorder.start(pkt.image)
                    print(f"Recording raw sample clip ({clip_duration:.1f}s): {path}")
                else:
                    report = recorder.stop()
                    if report is not None:
                        print(format_profile_report(report))
            elif key == ord("b"):
                backend.reset_battery()
                print("Battery runtime timer reset to Full.")
    except KeyboardInterrupt:
        print("\nInterrupted by user; stopping safely...")
    finally:
        if recorder.active:
            report = recorder.stop()
            if report is not None:
                print(format_profile_report(report))
        backend.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
