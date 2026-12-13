"""Два банка рассматриваются на каждом такте. Нет чтения поз или разметки."""

import json
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
from geometry import Scene
from inference import decide, posterior
from pack import Links
from reliability import Risk, forest
from sequence_graph import Window
from workspace import KNOWN, MODES, ROOT, clips, sites

FROZEN = "docs/lab_evidence/dust2-lattice/online.npz"


class Tracker:
    def __init__(self, maps, model):
        self.window = Window(maps)
        self.links = Links(maps)
        self.model = model
        self.risk = Risk("soft")
        self.maps = maps

    def step(self, gray, dt, raw, hist, sim):
        start = time.perf_counter()
        p = raw["p"]
        proposals = []
        for i, m in enumerate(self.maps.values()):
            stride = len(raw["ix"]) // len(self.maps)
            ids = [stride * i, stride * i + 1]
            proposals.extend(m.propose(p, raw["ix"][ids], raw["ratio"][ids]))
        geom = time.perf_counter()
        nodes = self.window.extend(gray, proposals, p, hist, sim)["h"]
        x, m = self.links.step(nodes, dt)
        x = x.astype("f")
        w, null = posterior(x[None], m[None], "flow", self.model["flow"])
        j, pmax = decide(m[None], w)
        j = int(j[0])
        diagnostic = self.risk.step(x, m, w[0], j, dt)
        prob = forest(self.model, diagnostic) if m[j, 0] > 0 and m[j, 9] >= 0 else 0.0
        elapsed = time.perf_counter()
        return {
            "x": x,
            "m": m,
            "w": w[0],
            "null": null[0],
            "j": j,
            "mass": pmax[0],
            "confidence": prob,
            "diagnostic": diagnostic,
            "dt": dt,
            "ms": [(geom - start) * 1000, (elapsed - geom) * 1000],
        }, nodes


def row(clip):
    index, records = clip
    system = Tracker(maps, model)
    results = []
    log = []
    base = []
    for site, i in records:
        source = ROOT / split / site
        image = cv2.imread(str(source / "rgb" / f"{i:05}.png"), 0)
        hist, sim, dt = cache[site]
        with np.load(folder / site / f"{i:05}.npz") as raw:
            data = {k: raw[k] for k in ("ix", "ratio", "p", "ms")}
        v, nodes = system.step(image, float(dt[i]), data, hist[i], sim[i])
        v["match"] = data["ms"]
        j = v["j"]
        lead = nodes[j] if nodes else None
        log.append(
            {
                "ref": [h["ref"] for h in nodes],
                "parent": [h.get("parent", -1) for h in nodes],
                "lead": {
                    k: lead[k]
                    for k in (
                        "kind",
                        "idx",
                        "uv",
                        "yaw",
                        "err",
                        "prior",
                        "salad",
                        "hist",
                    )
                }
                if lead
                else None,
            }
        )
        results.append(v)
        # Контроли с тем же критерием strict меняют только резервную досъёмку.
        trials = []
        for a, s in enumerate(maps):
            initial = [
                h
                for h in nodes
                if h["site"] == s
                and h["age"] == 0
                and h["kind"] == "global"
                and h["safe"]
            ]
            options = []
            for b, key in enumerate(("base", *MODES)):
                h = initial[0] if initial else None
                if h is None and b:
                    ix = 4 * a + b
                    scene = others[s][key]
                    ratio = data["ratio"][ix]
                    h = scene.fit(
                        data["p"], data["ix"][ix], ratio, "reserve", np.argsort(ratio)
                    )
                if h and h["safe"]:
                    ij = np.rint((h["xy"] - maps[s].f["origin"]) / 0.1).astype(int)
                    valid = (
                        (ij >= 0).all()
                        and (ij < maps[s].lab.shape).all()
                        and maps[s].lab[tuple(ij)] >= 0
                    )
                    options.append([a, h["place"], *h["xy"], h["n"], float(valid)])
                else:
                    options.append([a, -1, 0.0, 0.0, 0.0, 0.0])
            trials.append(options)
        base.append(trials)
    out = {k: np.asarray([v[k] for v in results]) for k in results[0]}
    out["direct"] = np.array(base)
    np.savez(folder / f"clip{index:02}.npz", **out)
    (folder / f"clip{index:02}.json").write_text(json.dumps(log, allow_nan=False))
    return index


def prepare(root):
    import copy

    scenes = {s: Scene(s, root=root) for s in KNOWN}
    others = {}
    for s, scene in scenes.items():
        others[s] = {"rotate": scene}
        for key in MODES[1:]:
            alt = copy.copy(scene)
            alt.e = e = dict(np.load(root / "field" / s / f"new_{key}_1.npz"))
            e["track"] = np.arange(len(e["xyz"]))
            e["view"] = e["ids"]
            others[s][key] = alt
    return scenes, others


if __name__ == "__main__":
    cv2.setNumThreads(1)
    version = sys.argv[1]
    model = dict(np.load(FROZEN))
    root = ROOT / version
    maps, others = prepare(root)
    for split in sys.argv[2:]:
        folder = root / split
        cache = {
            s: (
                np.load(ROOT / split / s / "appearance.npz")["hist"],
                np.load(folder / s / "sim.npy"),
                np.load(ROOT / split / s / "dt.npy"),
            )
            for s in sites(split)
        }
        with Pool(6) as pool:
            for index in pool.imap_unordered(row, enumerate(clips(split))):
                print(split, index, flush=True)
