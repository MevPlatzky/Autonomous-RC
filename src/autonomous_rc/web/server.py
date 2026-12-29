"""Threaded HTTP server: static UI, JSON API, MJPEG live view and server-sent telemetry.

No authentication by design (course scope). State-changing requests still need a custom header, a JSON
(or, for a film upload, binary) body and a same-origin Origin, so another web page open in the same
browser cannot drive the car.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import logging
from pathlib import Path
import re
import socket
import socketserver
import struct
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from autonomous_rc.web.gallery import MAX_UPLOAD_BYTES, UPLOAD_CHUNK, Gallery, GalleryBusy, UploadError
from autonomous_rc.web.publisher import marks
from autonomous_rc.web.session import REPO_ROOT, DriveSession, SessionError, SessionManager

LOG = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_FILES = {
    "index.html": "text/html; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "sound.js": "text/javascript; charset=utf-8",
    "view.js": "text/javascript; charset=utf-8",
}
HERO_NAMES = ("hero.webp", "hero.jpg", "hero.jpeg")  # an animated WebP wins over the still photo
CLIENT_HEADER = "X-RC-Client"
_CLIENT = re.compile(r"^[A-Za-z0-9\-]{4,64}$")
MAX_BODY = 16_384
MAX_STREAMS = 16
SOCKET_TIMEOUT_S = 15.0
UPLOAD_TIMEOUT_S = 60.0  # silence, not total duration: a slow phone may take minutes
REFUSED_DRAIN_S = 5.0
DRIVING_DRAIN_S = 0.3  # Wi-Fi belongs to the car: enough for a short body, then cut the sender off
EVENT_INTERVAL_S = 0.05


def lan_addresses() -> list[str]:
    """IPv4 addresses a phone on the same network could use."""
    found: list[str] = []
    try:  # the adapter with the default route comes first; connect() on UDP sends no packet
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            found.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        found += [str(i[4][0]) for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    return [a for a in dict.fromkeys(found) if not a.startswith(("127.", "169.254.", "0."))]


def host_allowed(host: str) -> bool:
    """Accept only IP literals and this machine's own names (blocks DNS-rebinding pages)."""
    name = urlsplit(f"//{host}").hostname or ""
    own = socket.gethostname().lower()
    if name in {"localhost", own, f"{own}.local"}:
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


class WebServer(ThreadingHTTPServer):
    """HTTP server with one thread per request; holds the drive session and the gallery."""

    daemon_threads = True
    request_queue_size = 32
    # On Windows SO_REUSEADDR would let two servers share one port silently.
    allow_reuse_address = sys.platform != "win32"

    def __init__(
        self,
        address: tuple[str, int],
        manager: SessionManager,
        *,
        assets_dir: Path | None = None,
    ) -> None:
        self.manager = manager
        self.gallery = Gallery(manager.runs_dir, manager.real_car_running)
        self.assets_dir = assets_dir if assets_dir is not None else REPO_ROOT / "assets"
        self.stream_slots = threading.BoundedSemaphore(MAX_STREAMS)
        super().__init__(address, Handler)

    def server_bind(self) -> None:
        # HTTPServer.server_bind() does a reverse DNS lookup, which can hang on the car's Wi-Fi.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            LOG.exception("request from %s failed", client_address)

    def hero(self) -> Path | None:
        """Picture of the home screen: an own one in assets/ wins over the one that comes with the program."""
        return next((p for folder in (self.assets_dir, STATIC_DIR) for n in HERO_NAMES if (p := folder / n).is_file()), None)


class Handler(BaseHTTPRequestHandler):
    """Routes of the page: files, state, commands and picture streams."""

    server: WebServer
    protocol_version = "HTTP/1.1"
    server_version = "ex4-web"
    timeout = SOCKET_TIMEOUT_S
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: Any) -> None:
        LOG.debug(format, *args)

    # --- replies
    def _send(self, status: int, content_type: str, data: bytes, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, value: Any, status: int = 200) -> None:
        self._send(status, "application/json; charset=utf-8", json.dumps(value, ensure_ascii=False).encode())

    def _error(self, status: int, code: str) -> None:
        self._json({"ok": False, "error": code}, status)

    def _start_stream(self, content_type: str) -> None:
        self.close_connection = True
        # A small send buffer means a slow phone skips frames instead of watching the past.
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 96 * 1024)
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    # --- GET: never changes state
    def do_GET(self) -> None:
        if not host_allowed(self.headers.get("Host", "")):
            return self._error(403, "bad_host")
        url = urlsplit(self.path)
        path = unquote(url.path)
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        server = self.server
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(path.removeprefix("/static/"))
        if path == "/hero":
            hero = server.hero()
            if hero is None:
                return self._error(404, "no_hero")
            kind = "image/webp" if hero.suffix == ".webp" else "image/jpeg"
            return self._send(200, kind, hero.read_bytes(), "max-age=3600")
        if path == "/api/info":
            return self._json(self._info())
        if path == "/api/state":
            return self._json(self._state())
        if path == "/api/events":
            return self._stream(lambda: self._events(query.get("client", "")))
        if path == "/stream/live":
            return self._stream(lambda: self._live(query))
        if path == "/stream/drive":
            return self._stream(lambda: self._drive(query))
        if path == "/api/runs":
            return self._json({"runs": server.gallery.list_runs()})
        match = re.fullmatch(r"/api/runs/([^/]+)/(telemetry|thumb|play|sync)", path)
        if match:
            try:
                return self._run(match[1], match[2], query)
            except GalleryBusy:
                return self._error(503, "car_is_driving")
        return self._error(404, "not_found")

    do_HEAD = do_GET

    def _static(self, name: str) -> None:
        if name not in STATIC_FILES:  # allow-list, so no path can escape the folder
            return self._error(404, "not_found")
        self._send(200, STATIC_FILES[name], (STATIC_DIR / name).read_bytes(), "no-cache")

    def _info(self) -> dict[str, Any]:
        manager = self.server.manager
        port = self.server.server_port
        return {
            "tracks": manager.tracks(),
            "config": manager.config_path.name,
            "configs": manager.configs(),
            "throttle": manager.throttle_ranges(),
            "dry_run": manager.dry_run,
            "hero": self.server.hero() is not None,
            "urls": [f"http://{a}:{port}" for a in lan_addresses()],
        }

    def _state(self) -> dict[str, Any]:
        session = self.server.manager.current
        return session.snapshot() if session is not None else {"phase": "none", "status": "disconnected"}

    def _run(self, name: str, what: str, query: dict[str, str]) -> None:
        gallery = self.server.gallery
        if what == "telemetry":
            data = gallery.telemetry(name)
            if data is None:
                return self._error(404, "no_run")
            return self._json({"run": gallery.summary(name), "telemetry": data})
        if what == "thumb":
            image = gallery.thumbnail(name)
            return self._error(404, "no_image") if image is None else self._send(200, "image/jpeg", image, "max-age=600")
        if what == "sync":
            offset = gallery.sync_offset(name)
            return self._error(404, "no_video") if offset is None else self._json(offset)
        try:
            overhead = max(-3600.0, min(3600.0, float(query["overhead"]))) if "overhead" in query else None
            start = max(0.0, min(86400.0, float(query.get("t", "0"))))
            speed = max(0.25, min(4.0, float(query.get("speed", "1"))))
        except ValueError:
            return self._error(400, "bad_number")
        frames = gallery.play(name, query.get("view", "overlay"), start, speed, query.get("still") == "1", overhead)
        if frames is None:
            return self._error(404, "no_video")

        def pump() -> None:
            self._start_stream("application/octet-stream")
            for chunk in frames:
                self.wfile.write(chunk)

        try:
            return self._stream(pump)
        finally:
            frames.close()  # type: ignore[attr-defined]

    def _stream(self, body: Any) -> None:
        if not self.server.stream_slots.acquire(blocking=False):
            return self._error(503, "too_many_viewers")
        try:
            body()
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        finally:
            self.server.stream_slots.release()

    def _events(self, client: str) -> None:
        self._start_stream("text/event-stream; charset=utf-8")
        with self.server.manager.page_open(client):
            self._send_events()

    def _send_events(self) -> None:
        last: Any = None
        sent_at = 0.0
        while True:
            state = self._state()
            key = (state.get("owner"), state["phase"], state.get("seq"), state["status"])
            now = time.monotonic()
            if key != last or now - sent_at > 1.0:
                self.wfile.write(b"data: " + json.dumps(state, ensure_ascii=False).encode() + b"\n\n")
                last, sent_at = key, now
            time.sleep(EVENT_INTERVAL_S)

    def _live(self, query: dict[str, str]) -> None:
        session = self.server.manager.current
        view = query.get("view", "overlay")
        if session is None or view not in ("overlay", "raw"):
            return self._error(404, "no_session")
        half_rate = query.get("half") == "1"
        self._start_stream("multipart/x-mixed-replace; boundary=frame")
        hub = session.publisher
        hub.add_viewer(view)
        try:
            seq, data = 0, b""
            while not hub.closed:
                item = hub.next_jpeg(view, seq + (1 if half_rate else 0), timeout=1.0)
                if item is None:
                    if self.server.manager.current is not session:
                        return
                    # No new picture (fault, pause): repeat the last one, or a harmless line break,
                    # because only a write reveals that the client is gone.
                    if not data:
                        self.wfile.write(b"\r\n")
                        continue
                else:
                    seq, data = item
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data) + data + b"\r\n"
                )
        finally:
            hub.remove_viewer(view)

    def _drive(self, query: dict[str, str]) -> None:
        """Plain pictures, each with the marks that belong to it: the browser draws those sharply itself.

        Per picture: length of the JSON, length of the JPEG (big-endian uint32 each), JSON, JPEG.
        """
        session = self.server.manager.current
        if session is None:
            return self._error(404, "no_session")
        skip = 1 if query.get("half") == "1" else 0
        self._start_stream("application/octet-stream")
        hub = session.publisher
        hub.add_viewer("raw")
        try:
            seq, known_map = 0, None
            while not hub.closed:
                item = hub.next_marked(seq + skip if seq else 0, timeout=1.0)
                if item is None:
                    if self.server.manager.current is not session:
                        return
                    self.wfile.write(struct.pack(">II", 0, 0))  # only a write reveals that the client is gone
                    continue
                seq, jpeg, frame = item
                text = json.dumps(marks(frame, known_map), separators=(",", ":")).encode()
                known_map = frame.track_map["rev"] if frame.track_map is not None else None
                self.wfile.write(struct.pack(">II", len(text), len(jpeg)) + text + jpeg)
        finally:
            hub.remove_viewer("raw")

    # --- POST: every state change
    def _refusal(self, content_type: str) -> str | None:
        """Error code for a request that did not come from this server's own page."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if not host_allowed(host) or (origin is not None and origin.lower() != f"http://{host}".lower()):
            return "bad_origin"
        if not _CLIENT.match(self.headers.get(CLIENT_HEADER, "")) or self.headers.get_content_type() != content_type:
            return "bad_client"
        return None

    def do_POST(self) -> None:
        upload = re.fullmatch(r"/api/runs/([^/]+)/overhead", unquote(urlsplit(self.path).path))
        if upload:
            return self._upload_overhead(upload[1])
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            self.close_connection = True
            return self._error(413, "bad_length")
        raw = self.rfile.read(length)
        refused = self._refusal("application/json")
        if refused is not None:
            return self._error(403, refused)
        client = self.headers[CLIENT_HEADER]
        path = urlsplit(self.path).path
        manager = self.server.manager
        session = manager.current
        try:
            if path == "/api/estop":  # first, and independent of the body
                if session is None:
                    return self._error(409, "no_session")
                if not session.estop():
                    return self._error(503, "stop_not_sent")
                return self._json({"ok": True})
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                body = None
            if not isinstance(body, dict):
                return self._error(400, "bad_json")
            if path == "/api/session":
                manager.create(body, client)
                return self._json({"ok": True, "state": self._state()}, 201)
            if path == "/api/session/close":
                manager.close()
                return self._json({"ok": True})
            if path in ("/api/action", "/api/heartbeat"):
                live = self._require(session)
                if path == "/api/heartbeat":
                    return self._json({"ok": True, "owner": live.beat(client)})
                epoch = body.get("epoch")
                live.submit(str(body.get("action")), client, epoch=epoch if type(epoch) is int else None)
                return self._json({"ok": True, "state": live.snapshot()})
            return self._error(404, "not_found")
        except SessionError as exc:
            return self._error(exc.status, exc.code)

    def _upload_overhead(self, name: str) -> None:
        """Raw file body. Everything is checked before the first byte is read."""
        self.close_connection = True
        left, drain_s = 0, REFUSED_DRAIN_S

        def read(size: int) -> bytes:
            nonlocal left
            data = self.rfile.read1(size)
            left -= len(data)
            return data

        try:
            length = self.headers.get("Content-Length", "")
            known = re.fullmatch(r"[0-9]{1,18}", length) is not None
            left = int(length) if known else 0
            refused = self._refusal("application/octet-stream")
            if refused is not None:
                raise UploadError(refused, 403)
            if not known:
                raise UploadError("length_required", 411)
            self.connection.settimeout(UPLOAD_TIMEOUT_S)
            ext = parse_qs(urlsplit(self.path).query).get("ext", [""])[-1]
            file = self.server.gallery.attach_overhead(name, ext, left, read)
            return self._json({"ok": True, "file": file}, 201)
        except UploadError as exc:
            self._error(exc.status, exc.code)
        except GalleryBusy:
            drain_s = DRIVING_DRAIN_S
            self._error(503, "car_is_driving")
        except (ConnectionError, TimeoutError):
            return  # the phone is gone; the temporary file already is, too
        except OSError as exc:
            LOG.warning("saving the overhead film failed: %s", exc)
            self._error(500, "upload_failed")
        # Closing with unread input resets the connection, and the browser would never see the reason.
        if 0 < left <= MAX_UPLOAD_BYTES:
            self.connection.settimeout(1.0)
            end = time.monotonic() + drain_s
            try:
                while left > 0 and time.monotonic() < end and read(min(left, UPLOAD_CHUNK)):
                    pass
            except OSError:
                pass

    @staticmethod
    def _require(session: DriveSession | None) -> DriveSession:
        if session is None:
            raise SessionError("no_session")
        return session
