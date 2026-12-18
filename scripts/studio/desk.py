"""Локальный редактор. Сохраняет только новые версии. Фон не участвует в расчёте."""

import argparse
import json
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qsl, urlsplit

import cv2
import numpy as np
from catalog import BUILDS, paths
from palette import BLUE, PALETTE, REASONS, RED, REGIONS
from profiles import CELL, PARAMS, read, restore
from room_data import source


@lru_cache(1)
def scene(key):
    p = paths(key)[0]
    with np.load(p / "bank.npz") as data:
        b = {k: data[k] for k in ("xyz", "view", "track", "uv", "cams", "ids", "rot")}
    return dict(np.load(p / "auto.npz")), b


@lru_cache(2)
def profile(key, name):
    folder, c, g = read(key, name)
    return (
        c,
        g,
        dict(np.load(folder / "automatic.npz")),
        json.loads((folder / "edits.json").read_text()),
    )


def overlay(key, name, layer):
    config, g, a, _ = profile(key, name)
    img = np.zeros((*g["mask"].shape, 4), "u1")
    if layer in ("parents", "labels"):
        ids = g[layer]
        mask = ids >= 0
        img[mask, :3] = REGIONS[ids[mask] % len(REGIONS)]
        img[mask, 3] = 240
        for axis in (0, 1):
            i, j = np.where(np.diff(ids, axis=axis) != 0)
            img[i, j] = [255, 255, 255, 240]
    elif layer == "control":
        from route_review import clearance

        cells = np.argwhere(g["mask"])
        valid = clearance(key, cells) >= 0.45
        img[tuple(cells[valid].T)] = [*PALETTE[0], 165]
        img[tuple(cells[~valid].T)] = [*RED, 245]
    elif layer == "support":
        grid, _ = scene(key)
        img[:] = [82, 96, 119, 164]
        img[a["known"]] = [255, 194, 74, 215]
        img[a["known"] & np.isfinite(grid["raw"])] = [45, 201, 158, 215]
    elif layer in ("slope", "residual", "margin"):
        if layer == "margin":
            mask, value, limit, end = g["mask"], g["margin"], 0.5, (73, 193, 255)
        else:
            field = "step" if layer == "residual" else "slope"
            limit = config["parameters"][field]
            mask, value, end = a["known"], a[layer], (255, 83, 100)
        t = np.clip(value[mask, None] / max(limit, 1e-6), 0, 1)
        img[mask, :3] = (1 - t) * (45, 201, 158) + t * end
        img[mask, 3] = 220
    elif layer == "reason":
        r = g.get("reason", a["reason"])
        img[:, :, :3] = PALETTE[r]
        img[:, :, 3] = np.where(r == 1, 88, 225)
    elif layer in ("obstacle", "original_obs"):
        img[a["obstacle"]] = [248, 66, 92, 255]
        if layer == "obstacle" and "obstacle_edits" in g:
            img[g["obstacle_edits"] == -1] = [255, 197, 72, 255]
            img[g["obstacle_edits"] == 1] = [*BLUE, 190]
    elif layer == "diff":
        base = profile(key, "base")[1]["mask"]
        img[base & ~g["mask"]] = [*RED, 255]
        img[~base & g["mask"]] = [*BLUE, 255]
    elif layer == "mask":
        img[g["mask"]] = [*PALETTE[0], 230]
        img[g["edits"] == 1] = [*BLUE, 255]
        img[g["edits"] == -1] = [*RED, 255]
    else:
        raise ValueError("Слой не найден")
    pixels = img.transpose(1, 0, 2)[::-1, :, :][:, :, [2, 1, 0, 3]]
    return cv2.imencode(".png", pixels)[1].tobytes()


def state(key, name):
    c, g, _, patch = profile(key, name)
    a, b = scene(key)
    versions = sorted(
        x.parent.name for x in (paths(key)[1] / "profiles").glob("*/config.json")
    )
    cams = (b["cams"][:, :2] - a["origin"]) / CELL
    return dict(
        config=c,
        patch=patch,
        params=PARAMS,
        legend=list(zip(REASONS, PALETTE.tolist(), strict=True)),
        versions=versions,
        builds=[
            k for k in BUILDS if (paths(k)[1] / "profiles/base/config.json").exists()
        ],
        base=profile(key, "base")[0]["stats"],
        shape=g["mask"].shape,
        origin=a["origin"].tolist(),
        cell=CELL,
        cams=cams.round(2).tolist(),
        axis=b["rot"][:, :2, 2].round(3).tolist(),
        **{k: g[k].tolist() for k in ("centers", "edges", "portals", "path", "names")},
    )


def review_path(key, name):
    """Только чтение результата. Контроль не меняет ни маску, ни маршрут."""
    from route_review import samples, clearance

    path = profile(key, name)[1]["path"]
    if not len(path):
        return {"n": 0, "bad": []}
    xy = samples(path)
    ok = clearance(key, xy) >= 0.45
    return {"n": len(ok), "bad": xy[~ok].tolist()}


def inspect(key, name, x, y, review="0"):
    c, g, a, _ = profile(key, name)
    grid, _ = scene(key)
    i, j = int(x), int(y)
    if i < 0 or j < 0 or i >= g["mask"].shape[0] or j >= g["mask"].shape[1]:
        raise ValueError("Вне карты")
    distance = None
    if review == "1":
        from route_review import clearance

        d = clearance(key, [[i, j]])[0]
        if np.isfinite(d):
            distance = round(float(d), 4)
    mid = int(g["labels"][i, j])
    links = []
    for (u, v), portal in zip(g["edges"], g["portals"], strict=True):
        if mid in (u, v):
            links.append([int(u + v - mid), round(float(portal[0]), 3)])
    k = int(a["k"])
    lo = np.maximum([i-k, j-k], 0)
    window = np.s_[lo[0]:i+k+1, lo[1]:j+k+1]
    obs = g.get("obstacle", a["obstacle"])
    hits = np.argwhere(obs[window]) + lo
    unknown = np.argwhere(~a["known"][window]) + lo
    params = c["parameters"]
    floor = float(grid["floor"][i, j])
    return {
        "reference_m": distance,
        "place": mid,
        "region": int(g["parents"][i, j]),
        "links": links,
        "reason": REASONS[g.get("reason", a["reason"])[i, j]],
        "hits": hits.tolist(),
        "unknown": unknown.tolist(),
        "outside": obs[window].size != (2*k+1)**2,
        "half": params["side"] / (2 * CELL),
        "k": k,
        "allowed": bool(g["mask"][i, j]),
        "edit": int(g["edits"][i, j]),
        "slope": round(float(a["slope"][i, j]), 2),
        "mm": round(float(a["residual"][i, j]) * 1000, 1),
        "margin": round(float(g["margin"][i, j]), 2),
        "floor": round(floor, 3) if np.isfinite(floor) else None,
    }


def observe(key, index, row=None):
    _, b = scene(key)
    i = int(index)
    if not 0 <= i < len(b["ids"]):
        raise ValueError("Камера")
    ids = np.flatnonzero(b["view"] == i)
    info = {
        "frame": int(b["ids"][i]),
        "xyz": b["cams"][i].round(3).tolist(),
        "rows": ids.tolist(),
        "uv": b["uv"][ids].tolist(),
    }
    if row is not None:
        r = int(row)
        if r not in ids:
            raise ValueError("Нет такого наблюдения")
        track = b["track"][r]
        other = np.flatnonzero(b["track"] == track)
        js = b["view"][other].astype(int)
        info.update(
            track=int(track),
            point=b["xyz"][r].tolist(),
            links=np.c_[js, b["ids"][js], other].tolist(),
        )
    return info


class Handler(BaseHTTPRequestHandler):
    writing = Lock()

    def send(self, value, kind="application/json", status=200):
        if not isinstance(value, bytes):
            value = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(value)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(value)

    def serve(self, post):
        origin = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != origin or (
            post and self.headers.get("Origin") != "http://" + origin
        ):
            return self.send("Откройте редактор на 127.0.0.1", status=403)
        url = urlsplit(self.path)
        q = dict(parse_qsl(url.query))
        try:
            if post:
                size = int(self.headers.get("Content-Length", 0))
                if url.path != "/build" or not 1 <= size <= 500000:
                    raise ValueError("Запрос отклонён")
                data = json.loads(self.rfile.read(size))
                with self.writing:
                    name = restore(data)
                return self.send({"name": name})
            files = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/desk.js": ("desk.js", "text/javascript; charset=utf-8"),
                "/desk.css": ("desk.css", "text/css"),
            }
            if url.path in files:
                f, kind = files[url.path]
                return self.send(Path(__file__).with_name(f).read_bytes(), kind)
            if url.path == "/favicon.ico":
                return self.send(b"", status=204)
            key = q.pop("key")
            _, out, _, site = paths(key)
            if url.path == "/state":
                return self.send(state(key, **q))
            if url.path == "/overlay":
                return self.send(overlay(key, **q), "image/png")
            if url.path == "/review":
                return self.send(review_path(key, **q))
            if url.path == "/inspect":
                return self.send(inspect(key, **q))
            if url.path == "/observe":
                return self.send(observe(key, **q))
            if url.path == "/photo":
                frame = observe(key, q["index"])["frame"]
                return self.send(
                    (source(site) / "rgb" / f"{frame:05}.png").read_bytes(), "image/png"
                )
            if url.path in ("/original.jpg", "/surface.jpg"):
                return self.send((out / url.path[1:]).read_bytes(), "image/jpeg")
            return self.send("Нет такого запроса", status=404)
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            FileNotFoundError,
            OverflowError,
        ) as e:
            return self.send(str(e), status=400)

    def do_GET(self):
        self.serve(False)

    def do_POST(self):
        self.serve(True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=BUILDS, nargs="?", default="replica")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--q0", action="store_true", help="Открыть контроль маршрута защиты")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    suffix = ""
    if args.q0:
        if args.key not in ("office", "replica"):
            parser.error("--q0 доступен только на стереокартах Office и Replica")
        from profiles import build

        evidence = Path("docs/lab_evidence/relay/route_review.json")
        example = json.loads(evidence.read_text())[args.key]
        name = build(args.key, ends=example["ends"])
        config, g, _, _ = profile(args.key, name)
        assert np.array_equal(g["mask"], profile(args.key, "base")[1]["mask"])
        assert config["parameters"]["side"] == example["body_m"]
        assert config["stats"]["length"] == example["meters"]
        assert len(review_path(args.key, name)["bad"]) == len(example["control_bad"])
        suffix = f"&name={name}&review=1"
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/?key={args.key}{suffix}"
        print(url, flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
