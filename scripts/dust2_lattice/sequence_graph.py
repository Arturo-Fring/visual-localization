"""Динамический граф соответствий. Кадр и банк известны, истинная поза не читается."""

import json
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
from geometry import MAPS, ROOT, Scene, Z

SOURCES = {
    "repeat": ["new2court", "new2vault", "new2mid"],
    "train": ["field/court", "field/vault"],
    "dev": ["field-second/court", "field-second/vault", "field/mid"],
    "test": ["newcourt", "newvault", "newmid"],
}
KINDS = ("global", "reserve", "cov", "spatial")


def schedule(split):
    tags = SOURCES[split]
    # Перестановка хвостов сохраняет каждый RGB ровно один раз. Фильтру не передаётся флаг.
    clips = []
    for j in range(8):
        for k, tag in enumerate(tags):
            other = tags[(k + 1) % len(tags)] if j < 4 else tag
            alt = 5 + 4 - j if j in (4, 5) else j
            cut = [51, 92, 77, 104, 53, 53, 150, 150][j]
            clips.append(
                [
                    (tag, 150 * j + i) if i < cut else (other, 150 * alt + i)
                    for i in range(150)
                ]
            )
    assert len({item for clip in clips for item in clip}) == 1200 * len(tags)
    return clips


def rgbfile(tag, i):
    if tag.startswith("new"):
        return Z / tag / "rgb" / f"{i:05}.png"
    return ROOT / tag / "probes" / f"{i + 1152:05}.png"


def enrich(h, scene, semantic, sim):
    ref = h["ref"]
    h["hist"] = float(np.sqrt(semantic * scene.hist[ref]).sum())
    h["salad"] = float(sim[ref])
    h["local"] = float(
        sim[np.linalg.norm(scene.refs - h["xy"], axis=1) < 2].max(initial=-1)
    )
    h["cell"] = int(
        scene.lab[
            tuple(
                np.rint((h["xy"] - scene.f["origin"]) / 0.1)
                .astype(int)
                .clip(0, np.array(scene.lab.shape) - 1)
            )
        ]
    )
    return h


def lk(last, image, pts):
    if len(pts) == 0:
        return pts, np.zeros(0, bool)
    f, a, _ = cv2.calcOpticalFlowPyrLK(last, image, pts, None)
    back, b, _ = cv2.calcOpticalFlowPyrLK(image, last, f, None)
    return f, a.ravel().astype(bool) & b.ravel().astype(bool) & (
        np.linalg.norm(pts - back, axis=1) < 1
    ) & (f >= 0).all(1) & (f < [480, 360]).all(1)


class Window:
    def __init__(self, scenes):
        self.maps = scenes
        self.last = None
        self.parents = []

    def extend(self, image, proposals, points, descriptions, sim):
        start = time.perf_counter()
        offset = 0
        visual = {}
        for s, m in self.maps.items():
            visual[s] = sim[offset : offset + len(m.refs)]
            offset += len(m.refs)
        direct = []
        for candidate in proposals:
            h = candidate.copy()
            h["uv"] = points[h.pop("q")].tolist()
            direct.append(h)
        # Каждой ветви соответствует собственное множество связей с 3D. Поток
        # проходит проверку туда и обратно, затем нужна новая геометрическая проверка.
        extra = []
        if self.parents:
            allpts = np.vstack([h["uv"] for h in self.parents]).astype("f")
            flow, valid = lk(self.last, image, allpts)
            offset = 0
            for j, h in enumerate(self.parents):
                part = slice(offset, offset + h["n"])
                offset += h["n"]
                good = valid[part]
                if good.sum() < 6:
                    continue
                ix = np.array(h["idx"])[good]
                uv = flow[part][good]
                scene = self.maps[h["site"]]
                node = scene.fit(
                    uv,
                    ix,
                    np.full(len(ix), h["ratio"]),
                    h["kind"],
                    np.arange(len(ix)),
                    h["seed"],
                )
                if node is None:
                    continue
                node.update(
                    parent=j,
                    age=h.get("age", 0) + 1,
                    root=h.get("root", j),
                    uv=uv[node.pop("q")].tolist(),
                )
                extra.append(node)
        self.last = image
        for j, h in enumerate(direct):
            h.update(root=j, age=0)
        # До трёх новых измерений на цепочку. Время входит в признаки модели.
        self.parents = direct + [h for h in extra if h["age"] < 3]
        rows = direct + extra
        for h in rows:
            enrich(h, self.maps[h["site"]], descriptions, visual[h["site"]])
        return {"h": rows, "ms": 1000 * (time.perf_counter() - start)}


def run_clip(clip):
    model = Window(scenes)
    out = []
    for tag, i in clip:
        image = cv2.imread(str(rgbfile(tag, i)), cv2.IMREAD_GRAYSCALE)
        with np.load(Z / tag / "matches" / f"{i:05}.npz") as f:
            points = f["p"]
        raw, app, dt = cache[tag]
        row = model.extend(
            image, raw[i]["h"], points, app["semantic"][i], app["sim"][i]
        )
        row["dt"] = float(dt[i])
        out.append(row)
    return out


if __name__ == "__main__":
    cv2.setNumThreads(1)
    scenes = {s: Scene(s) for s in MAPS}
    for split in sys.argv[1:]:
        cache = {
            tag: (
                json.loads((Z / tag / "geometry.json").read_text()),
                dict(np.load(Z / tag / "appearance.npz")),
                np.load(Z / tag / "dt.npy")
                if tag.startswith("new")
                else np.full(1200, 0.2),
            )
            for tag in SOURCES[split]
        }
        with Pool(6) as pool:
            for j, rows in enumerate(pool.imap(run_clip, schedule(split))):
                (Z / f"{split}{j:02}.json").write_text(
                    json.dumps(rows, allow_nan=False)
                )
                print(split, j, flush=True)
