"""Отключение половины станций после обследования. Местоположение запросов не влияет на маску."""

import os
import sys

import cv2
import numpy as np
from visual import ROOT, read

TAG = os.environ.get("RELAY_HALF", "cut")
if TAG not in ("cut", "east"):
    raise ValueError(TAG)
MASK = "available.npy" if TAG == "cut" else "available_east.npy"


def plan():
    x = np.load(ROOT / "eval/world.npz")["poses"][::6, 0]
    # Заранее выбираем западную половину. При совпадении абсцисс порядок задаёт номер опоры.
    keep = np.zeros(len(x), bool)
    keep[np.argsort(x, kind="stable")[: len(x) // 2]] = True
    np.save(ROOT / MASK, keep if TAG == "cut" else ~keep)


def retrieve():
    import torch
    from pairs import Retrieval, run

    class Reduced(Retrieval):
        def match(self, vec, q, exclude=None, count=20):
            hits = super().match(vec, q, exclude, count)
            hits["view"] = self.ids[hits["view"].long()].int()
            return hits

    torch.set_num_threads(1)
    model = Reduced()
    model.ids = torch.tensor(
        np.flatnonzero(np.repeat(np.load(ROOT / MASK), 6)), device="cuda"
    )
    model.vec = model.vec[model.ids]
    model.desc = model.desc[model.ids]
    run(model, "blind", output=TAG)


def trim(g):
    keep = np.load(ROOT / MASK)
    return [
        {j: r for j, r in row.items() if j == i or (keep[i] and keep[j])}
        for i, row in enumerate(g)
    ]


def track_cut():
    import track
    from relations import build
    from solve import Mapper

    keep = np.load(ROOT / MASK)
    track.split = "blind"
    track.mapper = Mapper()
    track.mapper.graph = trim(track.mapper.graph)
    track.matches = dict(np.load(ROOT / f"matches/{TAG}.npz"))
    assert keep[track.matches["view"] // 6].all()
    track.features = read("blind", ["p", "counts"])
    track.off = np.r_[0, np.cumsum(track.features["counts"])]
    track.dt = np.load(ROOT / "blind/dt.npy")
    results = track.continuous(len(track.dt), 6)
    rows, ms = zip(*results, strict=True)
    h = np.vstack(rows)
    assert np.isfinite(h).all() and keep[h[:, 0].astype(int)].all()
    np.savez(
        ROOT / f"seq_{TAG}.npz", h=h, lengths=list(map(len, rows)), dt=track.dt, ms=ms
    )
    build(TAG, track.mapper.graph)


def transport():
    from atlas_links import atlas
    from links import graph
    from transport import Surface
    from transport_run import run

    data = [dict(np.load(ROOT / k)) for k in (f"seq_{TAG}.npz", "optical_blind.npz")]
    env = Surface(trim(atlas("closure"))), trim(graph())
    run(TAG, env, data, variant="fresh", mode="fresh")


def audit():
    import json
    from pathlib import Path

    from assess_relay import Audit
    from atlas_links import atlas
    from consensus import nearest
    from decide import methods
    from scipy.spatial import cKDTree

    keep = np.load(ROOT / MASK)
    g = trim(atlas("closure"))
    cams = np.load(ROOT / "eval/world.npz")["poses"][::6, :3]
    q = np.load(ROOT / "eval/blind.npz")["poses"][:, :3]
    dist, j = cKDTree(cams[keep]).query(q)
    label = np.flatnonzero(keep)[j]
    known = keep[cKDTree(cams).query(q)[1]]
    zones = {
        "retained": known,
        "boundary": ~known & (dist <= 4),
        "far": dist > 4,
        "remote": dist > 10,
    }
    out = {}

    def table(key, ok, err, address):
        assert keep[address[ok]].all()
        out[key] = {
            k: {
                "frames": int(m.sum()),
                "emitted": int(sum(ok & m)),
                "correct": int(sum(m & ok & (err <= 0.5))),
                "gross": int(sum(m & ok & (err > 2))),
                "nearest_retained": int(sum(m & ok & (label == address))),
            }
            for k, m in zones.items()
        }

    prop = np.load(ROOT / f"seq_{TAG}.npz")
    off = np.r_[0, np.cumsum(prop["lengths"])[:-1]]
    h = prop["h"]
    a = Audit("blind", h, prop["lengths"])
    addr = np.array([nearest(g, int(r[0]), r[3:6]) for r in h])
    for key, (idx, val) in methods(TAG).items():
        if key in ["time", "filter_union", "plain", "unary"]:
            ok = (idx >= 0) & (val >= 0)
            rows = off + idx
            table(key, ok, a.err[rows], addr[rows])
    fresh = np.load(ROOT / f"transport_{TAG}_fresh.npz")
    ok = fresh["address"] >= 0
    table(
        "fresh",
        ok,
        Audit("blind", fresh["h"], np.ones(len(q), int)).err,
        fresh["address"],
    )
    print(out["fresh"])
    path = Path("docs/lab_evidence/relay") / (
        "outage.json" if TAG == "cut" else "east.json"
    )
    if path.exists():
        assert out == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    {
        "plan": plan,
        "retrieve": retrieve,
        "track": track_cut,
        "transport": transport,
        "audit": audit,
    }[sys.argv[1]]()
