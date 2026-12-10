#!/usr/bin/env python3
"""Локальный просмотр измеренного replay и приём RGB из ROS через loopback."""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import mimetypes
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

UI = Path(__file__).resolve().parent
ROOT = UI.parents[1]
DEMO = ROOT / "docs/lab_evidence/2026-12-11/small-house-replay.zip"


class Bundle:
    def __init__(self, path):
        self.path = path.resolve()

    def read(self, name):
        parts = PurePosixPath(name)
        if not name or parts.is_absolute() or ".." in parts.parts:
            raise FileNotFoundError(name)
        if self.path.is_dir():
            file = (self.path / name).resolve()
            if not file.is_relative_to(self.path) or not file.is_file():
                raise FileNotFoundError(name)
            return file.read_bytes()
        with zipfile.ZipFile(self.path) as archive:
            try:
                return archive.read(name)
            except KeyError as exc:
                raise FileNotFoundError(name) from exc


class LiveSession:
    """Обрабатывает только RGB и время. Один процесс сервера соответствует одному проходу."""
    def __init__(self, bundle):
        sys.path.insert(0, str(ROOT))
        from uirs.methods.vpr import ResNetGeMEncoder
        from uirs.workflows.replay_bundle import check_encoders, load_small_house

        self.engine = load_small_house(ROOT, goal=bundle["goal"])
        if [r["id"] for r in self.engine.reference_frames] != [r["id"] for r in bundle["references"]]:
            raise ValueError("Разные reference-банки live и replay")
        self.references = {r["id"]: r["rgb"] for r in bundle["references"]}
        hub = Path.home() / ".cache/torch/hub"
        self.encoder = ResNetGeMEncoder(hub / "checkpoints/ResNet18_512_eigenplaces.pth",
                                       hub / "gmberton_eigenplaces_main/eigenplaces_model")
        export = ROOT / ".lab/revision/house-features"
        reference_identity = json.loads((export / "model.json").read_text())
        check_encoders(reference_identity, {**self.encoder.metadata, "method": "eigenplaces"})
        self.processing = threading.Lock()
        self.condition = threading.Condition()
        self.count = 0
        self.payload = None
        self.first_stamp = None
        self.session = None

    def observe(self, data, stamp, session):
        from PIL import Image
        if not math.isfinite(stamp) or not session or len(session) > 64:
            raise ValueError("Invalid ROS timestamp or session")
        with self.processing:
            tick = time.perf_counter()
            with Image.open(io.BytesIO(data)) as img:
                if img.format != "JPEG" or max(img.size) > 4096:
                    raise ValueError("Ожидается JPEG до 4096 пикселей по стороне")
                vector = self.encoder.encode([img])[0]
            if session != self.session:
                self.engine.reset()
                self.first_stamp = None
                self.session = session
            frame = self.engine.step(vector, stamp)
            if self.first_stamp is None:
                self.first_stamp = stamp
            for candidate in frame["candidates"]:
                candidate["rgb"] = self.references[candidate["reference_id"]]
            frame.update(id=f"live-{self.count + 1}", t=stamp-self.first_stamp,
                         rgb="data:image/jpeg;base64," + base64.b64encode(data).decode(),
                         latency_ms=(time.perf_counter()-tick)*1000)
            with self.condition:
                self.count += 1
                self.payload = json.dumps({"source": "ROS RGB", "session": session, "frame": frame},
                                          separators=(",", ":"), allow_nan=False)
                self.condition.notify_all()


def make_handler(store, live):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path == "/api/live":
                if live is None:
                    self.send_error(503, "Start server with --live")
                    return
                self.serve_events()
                return
            try:
                if path.startswith("/data/"):
                    data = store.read(path[6:])
                else:
                    name = path.strip("/") or "index.html"
                    if "/" in name or Path(name).suffix not in {".html", ".js", ".mjs", ".css", ".svg"}:
                        raise FileNotFoundError(name)
                    data = (UI / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(path if path != "/" else "index.html")[0]
                                 or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except FileNotFoundError:
                self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_POST(self):
            if self.path != "/api/rgb" or live is None:
                self.send_error(404)
                return
            if self.headers.get("Origin") or self.headers.get_content_type() != "image/jpeg":
                self.send_error(415)
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 4_000_000:
                    raise ValueError("Размер JPEG превышает предел")
                live.observe(self.rfile.read(length), float(self.headers["X-ROS-Stamp"]),
                             self.headers.get("X-ROS-Session"))
            except (TypeError, ValueError, OSError) as exc:
                self.send_error(400, str(exc).encode("ascii", "replace").decode())
                return
            self.send_response(204)
            self.end_headers()

        def serve_events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = int(self.headers.get("Last-Event-ID", "0")) if self.headers.get("Last-Event-ID", "0").isdigit() else 0
            try:
                while True:
                    with live.condition:
                        ready = live.condition.wait_for(lambda: live.count > last, timeout=5)
                        last, packet = live.count, live.payload
                    self.wfile.write((f"id: {last}\ndata: {packet}\n\n" if ready else ": keep-alive\n\n").encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEMO, help="Каталог bundle.json или архив replay")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    store = Bundle(args.bundle)
    bundle = json.loads(store.read("bundle.json"))
    live = LiveSession(bundle) if args.live else None
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, live)) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
