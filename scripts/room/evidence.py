"""Компактная выгрузка измерений без изображений, мешей, симулятора и весов внешних моделей."""

import json
import shutil
from pathlib import Path

import numpy as np
from room_data import MODES, ROOT, SITES, bundle

OUT = Path("docs/lab_evidence/room")


def read(path):
    return json.loads(path.read_text())


def save(name, data):
    (OUT / name).write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    src = ROOT / "eval"
    sensors = {}
    for folder in sorted(src.iterdir()):
        for site in SITES:
            f = folder / (site + ".json")
            if not f.exists():
                continue
            raw = read(f)
            sensors.setdefault(folder.name, {})[site] = {
                k: raw[k] for k in ("depth", "pitch", "step1") if k in raw
            }
    save("survey.json", sensors)
    local = {}
    geometry = {}
    blocks = {}
    for m in [*MODES, "sfm", "dust"]:
        p = src / "local" / m
        local[m] = {f.stem: read(f) for f in sorted(p.glob("*.json"))}
        z = np.load(p / "trace.npz")
        if m != "dust":
            blocks[m] = {
                k: np.sum(z[k][:, :6].reshape(25, 120, 6), axis=1).astype(int).tolist()
                for k in ("plain", "full", "frame", "global", "graph", "knn")
            }
        for site in ["court"] if m == "dust" else SITES:
            path = bundle(m, site)
            if not (path / "places.npz").exists():
                continue
            g = np.load(path / "places.npz")
            surface = np.load(path / "surface.npz")
            geometry[m + "/" + site] = {
                "roads": read(src / "roads" / m / site / "summary.json"),
                "novel": read(src / "novel" / m / site / "summary.json"),
                "area": float(surface["area"]),
                "triangles": len(surface["tri"]),
                "texture": float((np.load(path / "uv.npz")["view"] >= 0).mean()),
                "places": len(g["centers"]),
                "edges": len(g["edges"]),
            }
    save("local.json", local)
    save("surfaces.json", geometry)
    save("blocks.json", blocks)
    rng = np.random.default_rng(20261214)
    bootstrap = rng.integers(25, size=(20000, 25))
    result = {}
    for m, a, n, b in [
        ("sensor", "full", "stereo", "full"),
        ("stereo", "full", "stereo", "frame"),
        ("stereo", "graph", "stereo", "knn"),
        ("stereo", "full", "stereo", "plain"),
    ]:
        u, v = np.array(blocks[m][a]), np.array(blocks[n][b])
        diff = (u - v)[bootstrap].sum(1)
        den = u[bootstrap, 0].sum(1)
        result[f"{m}_{a}-{n}_{b}"] = np.percentile(
            100 * diff[:, 3] / den, [2.5, 50, 97.5]
        ).tolist()
    save("paired.json", result)
    shutil.copyfile(ROOT / "weights.npz", OUT / "weights.npz")
    print(result)
    if (ROOT / "live.jsonl").exists():
        rows = [json.loads(i) for i in (ROOT / "live.jsonl").read_text().splitlines()]
        save(
            "online.json",
            {
                "n": len(rows),
                "pose": sum(i["pose"] is not None for i in rows),
                "place": sum(i["place"] is not None for i in rows),
                "ms": np.percentile([i["ms"] for i in rows], [50, 90, 100]).tolist(),
            },
        )


if __name__ == "__main__":
    run()
