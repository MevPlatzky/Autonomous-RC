"""Standalone interactive raw-byte physical calibration tool for the Wi-Fi RC car.

Sends raw 16-byte XOR-checksummed UDP packets using the existing UdpCommandClient protocol,
intentionally bypassing config.yaml steering/throttle clamping for empirical live measurement.
Guarantees safe reset to neutral (128, 128) on ESTOP, quit, Ctrl+C, or any unhandled error.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys
import time

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from autonomous_rc.config import load_config
from autonomous_rc.hardware.protocol import UdpCommandClient

NEUTRAL_BYTE = 128
THROTTLE_MIN = 128
THROTTLE_MAX = 230
THROTTLE_STEP = 5
THROTTLE_INIT = 165

STEER_OFFSET_MIN = 40
STEER_OFFSET_MAX = 127
STEER_OFFSET_STEP = 5
STEER_OFFSET_INIT = 64

CENTER_TRIM_MIN = 90
CENTER_TRIM_MAX = 140
CENTER_TRIM_STEP = 2

# Windows/OpenCV waitKeyEx arrow key codes.
_UP_ARROW_CODES = {2490368, 65362, 63232}
_DOWN_ARROW_CODES = {2621440, 65364, 63233}


class _DryRunTransport:
    def __init__(self) -> None:
        self.last_payload: bytes | None = None

    def send(self, payload: bytes, _address: tuple[str, int]) -> None:
        self.last_payload = payload

    def close(self) -> None:
        pass


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Raw-byte live steering/throttle calibration tool for the physical RC car."
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to config.yaml (used for car IP, port, protocol packet, heartbeat).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use a mock transport instead of sending real UDP packets.",
    )
    return parser.parse_args(argv)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _compute_bytes(
    drive_mode: int,
    steer_dir: int,
    throttle_target: int,
    steer_offset: int,
    center_byte: int,
) -> tuple[int, int]:
    """Compute raw (steer_byte, live_throttle_byte) relative to live center_byte trim."""
    if steer_dir < 0:
        steer_byte = _clamp(center_byte - steer_offset, 0, 255)
    elif steer_dir > 0:
        steer_byte = _clamp(center_byte + steer_offset, 0, 255)
    else:
        steer_byte = _clamp(center_byte, 0, 255)

    if drive_mode > 0:
        throttle_byte = _clamp(throttle_target, THROTTLE_MIN, THROTTLE_MAX)
    elif drive_mode < 0:
        delta = throttle_target - NEUTRAL_BYTE
        throttle_byte = _clamp(NEUTRAL_BYTE - delta, 0, 255)
    else:
        throttle_byte = NEUTRAL_BYTE

    return steer_byte, throttle_byte


def _render_panel(
    *,
    center_byte: int,
    steer_byte: int,
    live_throttle_byte: int,
    throttle_target: int,
    steer_offset: int,
    drive_mode: int,
    steer_dir: int,
    estopped: bool,
    dry_run: bool,
) -> np.ndarray:
    panel = np.full((340, 650, 3), 28, dtype=np.uint8)
    drive_lbl = "FWD" if drive_mode > 0 else ("REV" if drive_mode < 0 else "STOP")
    steer_lbl = "LEFT" if steer_dir < 0 else ("RIGHT" if steer_dir > 0 else "CENTER")
    mode_tag = " [DRY-RUN]" if dry_run else ""

    cv2.putText(
        panel,
        f"RC Raw Calibration Tool{mode_tag}",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 230, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"center_byte:        {center_byte:3d}  (trim , / . in {CENTER_TRIM_MIN}..{CENTER_TRIM_MAX})",
        (16, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 220, 120),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"steer_byte:         {steer_byte:3d}  (0x{steer_byte:02X})   [{steer_lbl}]",
        (16, 114),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"steer_offset:       {steer_offset:3d}  (L={max(0, center_byte - steer_offset):3d}, R={min(255, center_byte + steer_offset):3d})",
        (16, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (120, 240, 140),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"target_throttle:    {throttle_target:3d}  (selected with +/- or Up/Down)",
        (16, 186),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (200, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"live_throttle_byte: {live_throttle_byte:3d}  (0x{live_throttle_byte:02X})   [{drive_lbl}]",
        (16, 222),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (80, 240, 120) if live_throttle_byte != NEUTRAL_BYTE else (200, 200, 200),
        2,
        cv2.LINE_AA,
    )

    if estopped:
        cv2.rectangle(panel, (12, 238), (638, 276), (0, 0, 190), -1)
        cv2.putText(
            panel,
            f"ESTOPPED (sending {center_byte}/128) - Press E to re-arm",
            (28, 264),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        panel,
        "W/S fwd/rev | A/D steer | C center | SPACE stop | +/- (Up/Down) target_throttle",
        (14, 302),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (215, 215, 215),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "[ / ] steer_offset (40..127) | , / . center_byte (90..140) | X ESTOP | E re-arm | Q quit",
        (14, 326),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (215, 215, 215),
        1,
        cv2.LINE_AA,
    )
    return panel


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    transport = _DryRunTransport() if args.dry_run else None
    client = UdpCommandClient(config, transport=transport)

    throttle_target = THROTTLE_INIT
    steer_offset = STEER_OFFSET_INIT
    center_byte = _clamp(config.steering.center_byte, CENTER_TRIM_MIN, CENTER_TRIM_MAX)
    drive_mode = 0   # -1 rev, 0 stop, +1 fwd
    steer_dir = 0    # -1 left, 0 center, +1 right
    estopped = False
    heartbeat_s = max(0.02, float(config.safety.heartbeat_interval_s))
    last_send = 0.0
    last_printed: tuple[int, int, int, int, int, bool] | None = None

    win_name = "RC Raw Calibration - CLICK HERE"
    print(
        f"Calibration started -> {config.car.ip}:{config.car.control_port} "
        f"({'DRY-RUN' if args.dry_run else 'LIVE UDP'}). Click window (English layout)."
    )
    print(
        "Keys: W/S fwd/rev | A/D steer | C center | SPACE stop | +/- (Up/Down) target_throttle | "
        "[ / ] steer_offset | , / . center_byte trim | X ESTOP | E re-arm | Q/ESC quit"
    )

    try:
        while True:
            steer_byte, live_throttle_byte = (
                (center_byte, NEUTRAL_BYTE)
                if estopped
                else _compute_bytes(drive_mode, steer_dir, throttle_target, steer_offset, center_byte)
            )
            now = time.monotonic()
            if (now - last_send) >= heartbeat_s:
                client.send_raw(steer_byte, live_throttle_byte)
                last_send = now

            status_key = (center_byte, steer_byte, steer_offset, throttle_target, live_throttle_byte, estopped)
            if status_key != last_printed:
                tag = " ESTOP" if estopped else ""
                print(
                    f"\rcenter_byte={center_byte:3d}  steer_byte={steer_byte:3d}  "
                    f"steer_offset={steer_offset:3d}  target_throttle={throttle_target:3d}  "
                    f"live_throttle_byte={live_throttle_byte:3d}{tag}   ",
                    end="",
                    flush=True,
                )
                last_printed = status_key

            cv2.imshow(
                win_name,
                _render_panel(
                    center_byte=center_byte,
                    steer_byte=steer_byte,
                    live_throttle_byte=live_throttle_byte,
                    throttle_target=throttle_target,
                    steer_offset=steer_offset,
                    drive_mode=drive_mode,
                    steer_dir=steer_dir,
                    estopped=estopped,
                    dry_run=args.dry_run,
                ),
            )

            raw_key = cv2.waitKeyEx(25)
            if raw_key == -1:
                continue

            if raw_key in _UP_ARROW_CODES:
                throttle_target = _clamp(throttle_target + THROTTLE_STEP, THROTTLE_MIN, THROTTLE_MAX)
                last_send = 0.0
                continue
            if raw_key in _DOWN_ARROW_CODES:
                throttle_target = _clamp(throttle_target - THROTTLE_STEP, THROTTLE_MIN, THROTTLE_MAX)
                last_send = 0.0
                continue

            key = raw_key & 0xFF
            if key in {27, ord("q"), ord("Q")}:
                break
            if key in {ord("x"), ord("X")}:
                estopped = True
                drive_mode = 0
                steer_dir = 0
                client.send_stop_burst()
                last_send = time.monotonic()
            elif key in {ord("e"), ord("E")}:
                if estopped:
                    estopped = False
                    last_send = 0.0
            elif key in {ord("+"), ord("=")}:
                throttle_target = _clamp(throttle_target + THROTTLE_STEP, THROTTLE_MIN, THROTTLE_MAX)
                last_send = 0.0
            elif key in {ord("-"), ord("_")}:
                throttle_target = _clamp(throttle_target - THROTTLE_STEP, THROTTLE_MIN, THROTTLE_MAX)
                last_send = 0.0
            elif key == ord("["):
                steer_offset = _clamp(steer_offset - STEER_OFFSET_STEP, STEER_OFFSET_MIN, STEER_OFFSET_MAX)
                last_send = 0.0
            elif key == ord("]"):
                steer_offset = _clamp(steer_offset + STEER_OFFSET_STEP, STEER_OFFSET_MIN, STEER_OFFSET_MAX)
                last_send = 0.0
            elif key == ord(","):
                center_byte = _clamp(center_byte - CENTER_TRIM_STEP, CENTER_TRIM_MIN, CENTER_TRIM_MAX)
                last_send = 0.0
            elif key == ord("."):
                center_byte = _clamp(center_byte + CENTER_TRIM_STEP, CENTER_TRIM_MIN, CENTER_TRIM_MAX)
                last_send = 0.0
            elif not estopped:
                if key in {ord("w"), ord("W")}:
                    drive_mode = 1
                    last_send = 0.0
                elif key in {ord("s"), ord("S")}:
                    drive_mode = -1
                    last_send = 0.0
                elif key in {ord("a"), ord("A")}:
                    steer_dir = -1
                    last_send = 0.0
                elif key in {ord("d"), ord("D")}:
                    steer_dir = 1
                    last_send = 0.0
                elif key in {ord("c"), ord("C")}:
                    steer_dir = 0
                    last_send = 0.0
                elif key == ord(" "):
                    drive_mode = 0
                    last_send = 0.0
    except KeyboardInterrupt:
        print("\nInterrupted — sending safe neutral stop burst.")
    finally:
        print()
        try:
            client.send_stop_burst()
        finally:
            client.close()
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
