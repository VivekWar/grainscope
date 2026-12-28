"""Loopback-only report server. Analyze one user-selected frame in memory."""

import base64
import csv
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from PIL import Image

from .analysis import REGION_FIELDS, analyze_frame, read_frame
from .evaluate import render_views
from .model import restore

MAX_BYTES = 8 * 1024 * 1024


def png_url(pixels):
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def preview(payload, net, state):
    try:
        image = read_frame(BytesIO(payload), max_pixels=2_000_000)
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("Choose a valid PNG, TIFF or JPEG micrograph.") from error
    mask, counted, metrics, _, rows = analyze_frame(image, net, state)
    images = render_views(image, mask, counted=counted)
    images["mask"] = mask.astype("uint8") * 255
    csv_text = StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=REGION_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return dict(
        metrics=metrics,
        images={k: png_url(v) for k, v in images.items()},
        regions=csv_text.getvalue(),
    )


class Handler(BaseHTTPRequestHandler):
    timeout = 20

    def local(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def reply(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, status=200):
        self.reply(json.dumps(data, allow_nan=False).encode(), "application/json", status)

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            return self.reply(self.server.page, "text/html; charset=utf-8")
        if re.fullmatch(r"/[A-Za-z0-9_-]+\.png", path):
            file = self.server.folder / path[1:]
            if file.is_file() and not file.is_symlink():
                return self.reply(file.read_bytes(), "image/png")
        self.send_error(404)

    def do_POST(self):
        if self.path != "/analyze":
            return self.send_error(404)
        if not self.local() or self.headers.get("Origin") != "http://" + self.headers["Host"]:
            return self.send_error(403)
        if self.headers.get_content_type() != "application/octet-stream":
            return self.send_json({"error": "Expected image bytes."}, 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES or "Transfer-Encoding" in self.headers:
            return self.send_json({"error": "Choose an image up to 8 MiB."}, 413)
        if not self.server.busy.acquire(blocking=False):
            return self.send_json(
                {"error": "A frame is already running. Retry in a moment."}, 429
            )
        try:
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("Image transfer incomplete.")
            result = preview(data, *self.server.model)
        except ValueError as error:
            return self.send_json({"error": str(error)}, 400)
        finally:
            self.server.busy.release()
        self.send_json(result)


def create_server(out, port=8093):
    folder = out / "review"
    page = (folder / "index.html").read_bytes()
    model = restore(out / "model.pt")
    if "count_rule" not in model[1]:
        raise ValueError("Run make demo to build a calibrated checkpoint.")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.model = model
    server.busy = Lock()
    server.folder = folder
    analyzer = Path(__file__).with_name("analyzer.html").read_bytes()
    server.page = page.replace(b"</body>", analyzer + b"</body>", 1)
    return server


def serve(out, port):
    with create_server(out, port) as server:
        print(f"GrainScope at http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
