"""Serve the local Isaac Sim operator panel without touching Kit from HTTP threads."""

import json
import re
import secrets
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Full, Queue
from urllib.parse import urlsplit


PORT = 8765
SIM_PORT = 8766
OEM_PORT = 8767
ROOT = Path(__file__).parent


def local_request(method, path, body=None, headers=None, *, port=SIM_PORT, response_headers=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=.75)
    try:
        connection.request(method, path, body, headers or {})
        response = connection.getresponse()
        if response_headers is not None and response.getheader("ETag"):
            response_headers["ETag"] = response.getheader("ETag")
        return response.status, response.read(), response.getheader("Content-Type", "application/json")
    except OSError:
        return 503, b"{}", "application/json"
    finally:
        connection.close()


class WebOperator:
    def __init__(self, standalone=False, oem=False):
        self.commands = Queue(maxsize=32)
        self.state = b"{}"
        self.frame = self.map = None
        self.last_frame_request = self.last_map_request = 0.
        token = secrets.token_urlsafe(24)
        panel = self
        if standalone:
            static_map = (ROOT / "drivable.png").read_bytes()
            static_cloud = ROOT / "s20-browser-preview.bin"

        class Handler(BaseHTTPRequestHandler):
            def reply(self, data, content_type="application/json", status=200, headers=None):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                if status != 304:
                    self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == "/":
                    template = (ROOT / "web_operator.html").read_text(encoding="utf-8")
                    page = template.replace("__OPERATOR_TOKEN__", token).encode("utf-8")
                    self.reply(page, "text/html; charset=utf-8")
                elif path == "/offline-preview.js":
                    self.reply((ROOT / "offline_preview.js").read_bytes(), "text/javascript; charset=utf-8")
                elif standalone and path == "/preview.bin" and static_cloud.is_file():
                    self.reply(static_cloud.read_bytes(), "application/octet-stream")
                elif standalone and path == "/oem":
                    status, data, content_type = local_request("GET", "/state", port=OEM_PORT)
                    self.reply(data if status == 200 else b"{}", content_type)
                elif standalone and path in {"/state", "/frame", "/map"}:
                    response_headers = {}
                    frame_tag = self.headers.get("If-None-Match") if path == "/frame" else None
                    status, data, content_type = local_request(
                        "GET", path, headers={"If-None-Match": frame_tag} if frame_tag else None,
                        port=SIM_PORT, response_headers=response_headers,
                    )
                    if path == "/state" and (status != 200 or data == b"{}"):
                        data = json.dumps({"offline": True, "robot": "M20", "rows": [], "events": []}).encode()
                        status, content_type = 200, "application/json"
                    elif path == "/map" and status != 200:
                        data, status, content_type = static_map, 200, "image/png"
                    self.reply(data, content_type, status, response_headers)
                elif path == "/state":
                    self.reply(panel.state)
                elif path == "/frame":
                    panel.last_frame_request = time.monotonic()
                    frame = panel.frame
                    if frame is None:
                        self.reply(b"", "image/jpeg", 503)
                    else:
                        sequence, image = frame
                        tag = f'"{sequence}"'
                        if self.headers.get("If-None-Match") == tag:
                            self.reply(b"", "image/jpeg", 304, {"ETag": tag})
                        else:
                            self.reply(image, "image/jpeg", 200, {"ETag": tag})
                elif path == "/map":
                    panel.last_map_request = time.monotonic()
                    image = panel.map
                    self.reply(image or b"", "image/png", 200 if image else 503)
                else:
                    self.reply(b"{}", status=404)

            def do_POST(self):
                if self.path != "/command" or self.headers.get("X-Operator-Token") != token:
                    self.reply(b"{}", status=403)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 4096:
                        raise ValueError
                    body = self.rfile.read(size)
                    command = json.loads(body)
                    if not isinstance(command, dict) or not isinstance(command.get("action"), str):
                        raise ValueError
                except (ValueError, UnicodeError):
                    self.reply(b"{}", status=400)
                    return
                if standalone:
                    port = OEM_PORT if command["action"] == "oem" else SIM_PORT
                    status, html, _ = local_request("GET", "/", port=port)
                    upstream = re.search(rb'"X-Operator-Token":"([\w-]+)"', html)
                    if status != 200 or upstream is None:
                        self.reply(b"{}", status=503)
                        return
                    status, data, content_type = local_request(
                        "POST", "/command", body, {"X-Operator-Token": upstream[1].decode("ascii")},
                        port=port,
                    )
                    self.reply(data, content_type, status)
                    return
                try:
                    panel.commands.put_nowait(command)
                except Full:
                    self.reply(b"{}", status=429)
                    return
                self.reply(b"{}", status=202)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", OEM_PORT if oem else PORT if standalone else SIM_PORT), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


if __name__ == "__main__":
    operator = WebOperator(standalone=True)
    print(f"S20 web operator: http://127.0.0.1:{PORT}/", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        operator.close()
