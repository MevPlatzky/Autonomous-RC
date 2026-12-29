"""Start the web cockpit: python scripts/run_web.py (then open the printed address)."""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import os
from pathlib import Path
import signal
import sys
import threading

import cv2

# Allow running directly as `python scripts/run_web.py` from any folder.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from autonomous_rc.config import load_config
from autonomous_rc.mapping import MAP_MODES
from autonomous_rc.web.server import WebServer, lan_addresses
from autonomous_rc.web.session import SessionManager

PORT_ATTEMPTS = 10


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Web cockpit for the simulator and the real car.")
    parser.add_argument("--port", type=int, default=8000, help="First port to try (default 8000).")
    parser.add_argument("--host", default="0.0.0.0", help="Listen address (127.0.0.1 = this PC only).")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Config YAML (default: config.live_v6.yaml, else live_v3, live_v2, live_v1, else config.tuned.yaml).",
    )
    parser.add_argument(
        "--map", choices=MAP_MODES, default=None, help="Track map: off, show (default: learn and draw only), assist."
    )
    parser.add_argument("--runs-dir", type=Path, default=None, help="Recordings folder (default: runs/).")
    parser.add_argument(
        "--dry-run", action="store_true", help="Real-car mode uses the camera but never sends a drive command."
    )
    return parser


def already_running(port: int) -> bool:
    """Whether another copy of this program answers on `port` of this computer."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
    try:
        conn.request("GET", "/api/state")
        reply = conn.getresponse()
        return (reply.getheader("Server") or "").startswith("ex4-web") and "phase" in json.loads(reply.read())
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def bind(host: str, port: int, manager: SessionManager) -> WebServer:
    """Bind the first free port, starting at `port`."""
    for candidate in range(port, port + PORT_ATTEMPTS):
        try:
            return WebServer((host, candidate), manager)
        except OSError as exc:
            if already_running(candidate):  # a second copy would leave the browser talking to the old one
                raise OSError(
                    f"the web app is already running at http://localhost:{candidate}\n"
                    "Use it there, or stop it with Ctrl+C in its window and start again. If you cannot find the window:\n"
                    f"  Stop-Process -Id (Get-NetTCPConnection -State Listen -LocalPort {candidate}).OwningProcess"
                ) from exc
            print(f"Port {candidate} is busy, trying the next one.")
    raise OSError(f"no free port in {port}..{port + PORT_ATTEMPTS - 1}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    config = args.config.resolve() if args.config is not None else None
    runs_dir = args.runs_dir.resolve() if args.runs_dir is not None else None
    # The control thread shares the CPU and the GIL with video decoding, recording and streaming. Its
    # pictures are too small for OpenCV worker threads, and it must get the GIL back quickly.
    cv2.setNumThreads(1)
    sys.setswitchinterval(0.0005)
    os.chdir(_REPO_ROOT)  # track images in sim_tracks.yaml are relative to the repo
    manager = SessionManager(config, runs_dir=runs_dir, dry_run=args.dry_run, map_mode=args.map)
    try:
        load_config(manager.config_path)
        server = bind(args.host, args.port, manager)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    port = server.server_port
    print(f"\n  PC:     http://localhost:{port}")
    if args.host == "0.0.0.0":
        for address in lan_addresses():
            print(f"  Phone:  http://{address}:{port}   (same Wi-Fi as this PC)")
    print(f"  Config: {manager.config_path.name}{'   [DRY-RUN]' if args.dry_run else ''}")
    print("  Ctrl+C stops the car and the server.\n", flush=True)

    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    thread = threading.Thread(target=server.serve_forever, name="web-server", daemon=True)
    thread.start()
    try:
        while thread.is_alive() and not stop.wait(0.25):
            pass
    finally:
        manager.shutdown()  # stop burst first, whatever ended the server
        server.shutdown()
        server.server_close()
        print("Stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
