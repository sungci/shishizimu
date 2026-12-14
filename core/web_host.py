"""Loopback Web UI for the packaged app. No ML packages are needed for setup."""
from __future__ import annotations

import http.client
import json
import secrets
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


class AppError(Exception):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


# Restrict forwarding to the exact REST methods used by the subtitle page.
# Audio and caption frames go directly to the ASR WebSocket, never through this server.
READ = {"/health", "/export/defaults"}
WRITE = {"/config", "/export", "/export/open-dir", "/export/pick-dir", "/journal/clear", "/journal/split"}


def local_request(port, method, path, body=None, *, cookie="", bearer="", timeout=8):
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
    headers = {"Content-Type": "application/json"}
    if cookie:
        headers["Cookie"] = cookie
    if bearer:
        headers["Authorization"] = "Bearer " + bearer
    try:
        conn.request(method, path, body=body, headers=headers)
        res = conn.getresponse()
        return res.status, res.read(), (res.getheader("Set-Cookie") or "").split(";", 1)[0]
    finally:
        conn.close()


class WebHost(ThreadingHTTPServer):
    # HTTPServer enables address reuse. On Windows this also lets a second
    # installer bind a live UI port and deliver requests to the wrong instance.
    allow_reuse_address = False
    allow_reuse_port = False
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, app, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.app = app
        self.address = f"127.0.0.1:{self.server_port}"
        self.origin = "http://" + self.address
        self.cookie_name = f"ssz_web_{self.server_port}"
        self.session = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.clients = 0
        self.deadline = time.monotonic() + 100
        self.ending = threading.Event()
        self.app.origin = self.origin
        self.app.session = self.session

    def handle_error(self, request, client_address):
        # Closing a browser mid-response is expected. Never dump request headers.
        pass

    def should_close(self):
        with self.lock:
            return (self.ending.is_set() or
                    (not self.clients and time.monotonic() > self.deadline and not self.app.installing))


class Handler(BaseHTTPRequestHandler):
    server: WebHost

    def log_message(self, *_):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def _reply(self, data, code=200, *, page=False):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if page else "application/json") + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if page:
            self.send_header("Set-Cookie", f"{self.server.cookie_name}={self.server.session}; Path=/; HttpOnly; SameSite=Strict")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; "
                             "connect-src 'self' ws://127.0.0.1:*; img-src 'self' data:; "
                             "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _authorize(self):
        jar = SimpleCookie()
        jar.load(self.headers.get("Cookie", ""))
        value = jar.get(self.server.cookie_name)
        if value is None or not secrets.compare_digest(value.value.encode(), self.server.session.encode()):
            raise AppError("会话已失效，请重新打开本地应用。", 403)
        if self.command == "POST" and self.headers.get("Origin") != self.server.origin:
            raise AppError("仅允许来自本地字幕窗口的操作。", 403)

    def _presence(self):
        # A persistent connection survives background-tab timer throttling.
        host = self.server
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with host.lock:
            host.clients += 1
        try:
            while not host.ending.is_set():
                self.wfile.write(b": alive\n\n")
                self.wfile.flush()
                if host.ending.wait(1.5):
                    break
        finally:
            with host.lock:
                host.clients -= 1
                host.deadline = time.monotonic() + 10

    def _route(self):
        server, method = self.server, self.command
        app = server.app
        path = urlsplit(self.path).path
        if (self.headers.get("Host") != server.address or
                self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none") or
                self.headers.get("Origin") not in (None, server.origin)):
            raise AppError("仅支持本机访问。", 403)
        if method == "GET" and path == "/app/id":
            return self._reply({"app": app.identity})
        if method == "GET" and path in ("/", "/subtitle"):
            return self._reply(app.page(), page=True)
        self._authorize()
        if method == "GET" and path == "/app/presence":
            return self._presence()
        if method == "GET" and path == "/app/state":
            # A verified page polling the controls is still open even if its
            # EventSource was interrupted. Never extend the lease on public GETs.
            with server.lock:
                server.deadline = time.monotonic() + 10
            return self._reply(app.state())
        body = None
        if method == "POST":
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 65536:
                # Closing with unread data can reset the socket before Windows
                # delivers the 413. Bound the drain even for a bogus Content-Length.
                self._reply({"error": "请求过大。"}, 413)
                if length > 0:
                    self.connection.settimeout(0.3)
                    try:
                        self.rfile.read(min(length, 131072))
                    except OSError:
                        pass  # The response is already complete.
                return
            body = self.rfile.read(length)
        if path in (READ if method == "GET" else WRITE):
            code, content = app.forward(method, path, body)
            return self._reply(content, code)
        if method != "POST" or not path.startswith("/app/"):
            raise AppError("无此操作。", 404)
        data = json.loads(body or b"{}")
        if not isinstance(data, dict):
            raise AppError("无效设置。", 400)
        value = app.command(path[5:], data)
        self._reply(value)
        if path == "/app/exit":
            server.ending.set()

    def do_GET(self):
        try:
            self._route()
        except AppError as exc:
            self._reply({"error": str(exc)}, exc.status)
        except (ValueError, TypeError, KeyError):
            self._reply({"error": "请检查设置值。"}, 400)
        except (ConnectionError, TimeoutError, http.client.HTTPException):
            self._reply({"error": "字幕服务暂未响应，请稍后重试。"}, 503)
        except Exception:
            self._reply({"error": "操作未完成，请检查本地环境和目录权限。"}, 500)

    do_POST = do_GET
