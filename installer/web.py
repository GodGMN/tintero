"""One local, authenticated installer session. Only the main thread runs setup."""

import json
import secrets
import threading
import time
import webbrowser
from argparse import Namespace
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import planner, setup

STATIC = Path(__file__).with_name("web")
ASSETS = {
    "/": (STATIC / "index.html", "text/html"),
    "/installer.js": (STATIC / "installer.js", "text/javascript"),
    "/i18n.js": (STATIC / "i18n.js", "text/javascript"),
    "/installer.css": (STATIC / "installer.css", "text/css"),
    "/icon-192.png": (planner.ROOT / "serve/web/icon-192.png", "image/png"),
    "/app.css": (planner.ROOT / "serve/web/app.css", "text/css"),
}
IDLE_SECONDS = 15 * 60
RESULT_SECONDS = 60


def options(data):
    opts = Namespace(**data)
    if opts.model not in (None, "inkling", "qwen4") or opts.profile not in ("auto", *planner.PROFILES):
        raise ValueError("Unknown model or profile.")
    if opts.gpu is not None and (type(opts.gpu) is not int or opts.gpu < 0):
        raise ValueError("Invalid GPU index.")
    if type(opts.port) is not int or not 1 <= opts.port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    if not all(type(flag) is bool for flag in (opts.build, opts.no_model, opts.no_start)):
        raise ValueError("Invalid installation flags.")
    if not isinstance(opts.models_dir, str) or "\0" in opts.models_dir:
        raise ValueError("Invalid model directory.")
    opts.models_dir = Path(opts.models_dir).expanduser().resolve() if opts.models_dir else None
    return opts


class Session:
    def __init__(self, opts):
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.start = threading.Event()
        self.close = threading.Event()
        self.deadline = time.monotonic() + IDLE_SECONDS
        self.plan_id = None
        defaults = {k: vars(opts)[k] for k in ("model", "profile", "gpu", "build", "no_model", "no_start", "port")}
        defaults["models_dir"] = str(opts.models_dir or "")
        self.status = {
            "state": "idle",
            "options": defaults,
            "stage": "",
            "progress": None,
            "log": [],
            "error": "",
            "url": "",
        }

    def request(self, action, data):
        with self.lock:
            state = self.status["state"]
            if self.close.is_set():
                raise ValueError("Session closed.")
            if action == "/api/status":
                return self.status.copy()
            if action == "/api/ack" and state in ("success", "error"):
                self.close.set()
                return {}
            if state != "idle":
                raise ValueError("Installation already started.")
            if action == "/api/cancel":
                self.close.set()
                self.start.set()
                return {}
            if action == "/api/plan":
                self.plan_id = None
                if data.keys() != self.status["options"].keys():
                    raise ValueError("Invalid installation options.")
                opts = options(data)
                result = planner.plan(planner.inventory(), opts)
                self.deadline = time.monotonic() + IDLE_SECONDS
                if not result["errors"]:
                    self.plan_id = secrets.token_urlsafe(16)
                    self.plan, self.opts = result, opts
                    self.status["options"] = data
                return dict(result, plan_id=self.plan_id or "")
            if action == "/api/install":
                if not self.plan_id or data != {"plan_id": self.plan_id}:
                    raise ValueError("Review the current plan before installing.")
                self.status.update(state="running", stage="Starting installation")
                self.start.set()
                return self.status.copy()
            raise ValueError("Invalid request.")

    def report(self, stage, progress=None):
        with self.lock:
            if stage != self.status["stage"]:
                self.status["log"] = [*self.status["log"], stage]
                print(stage, flush=True)
                try:
                    with (planner.HOME / "install.log").open("a", encoding="utf-8") as log:
                        print(time.strftime("%Y-%m-%d %H:%M:%S"), stage, file=log)
                except OSError:
                    pass  # A log write must never invalidate a successful installation.
            self.status.update(stage=stage, progress=progress)

    def run(self):
        while not self.start.wait(max(0, self.deadline - time.monotonic())):
            with self.lock:
                if not self.start.is_set() and time.monotonic() >= self.deadline:
                    self.close.set()
                    return 0
        if self.close.is_set():
            return 0
        with ExitStack() as stack:
            url = error = ""
            try:
                # Keep the live process separate so the wizard can finish while it runs.
                setup.prepare(self.plan, self.opts, self.report)
                if not self.opts.no_model and not self.opts.no_start:
                    self.report("Starting Tintero")
                    proc, client = stack.enter_context(setup.ready_server(setup.CONFIG, self.opts.port))
                    url = client.base_url
                self.report("Installation complete")
            except Exception as exc:  # noqa: BLE001 - always show the final failure in the wizard
                error = str(exc) or type(exc).__name__
                self.report(f"Installation failed: {error}")
            with self.lock:
                self.status.update(state="error" if error else "success", error=error, url=url)
            self.close.wait(RESULT_SECONDS)
            self.close.set()
            if url:
                print(f"Tintero ready at {url}. Press Ctrl+C to stop.", flush=True)
                return proc.wait()
            return int(bool(error))


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass

    def reply(self, body, code=200, mime="application/json"):
        if mime == "application/json":
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + ("; charset=utf-8" if mime.startswith("text/") else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host or self.path not in ASSETS:
            return self.reply({}, 404)
        path, mime = ASSETS[self.path]
        self.reply(path.read_bytes(), mime=mime)

    def do_POST(self):
        session = self.server.session
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != "http://" + self.server.host
            or not secrets.compare_digest(self.headers.get("X-Installer-Token", "").encode(), session.token.encode())
        ):
            return self.reply({"error": "Invalid session."}, 403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a small JSON request.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                return self.reply({"error": "Expected a JSON object."}, 400)
            result = session.request(self.path, data)
        except (ValueError, OSError, RuntimeError, RecursionError) as exc:
            return self.reply({"error": str(exc)}, 400)
        self.reply(result)


def serve(opts):
    session = Session(opts)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.session = session
    server.host = f"127.0.0.1:{server.server_port}"
    url = f"http://{server.host}/#{session.token}"

    def listen():
        with server:
            server.timeout = 0.2
            while not session.close.is_set():
                server.handle_request()

    listener = threading.Thread(target=listen)
    listener.start()
    try:
        print(f"Open the installer at {url}", flush=True)
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        return session.run()
    finally:
        session.close.set()
        listener.join()
