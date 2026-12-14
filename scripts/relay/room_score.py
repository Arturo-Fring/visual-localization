"""Контроль на уже открытых проездах. Модель и граф фиксированы до чтения ответа."""

import json
import sys

import numpy as np
from catalog import paths
from decide import methods
from scipy.spatial import cKDTree
from visual import ROOT


def run(tag, transport=False, variant="full"):
    name = "room-" + tag
    key = {"office": "office", "court": "dust", "apartment_0": "replica"}[tag]
    p, out, _, _ = paths(key)
    survey = np.load(ROOT / ("room_court.npz" if tag == "court" else "room_rooms.npz"))
    site = int(tag == "apartment_0")
    h = np.load(ROOT / ("seq_" + name + ".npz"))
    bank = h["h"]
    off = np.r_[0, np.cumsum(h["lengths"])[:-1]]
    data = out / "profiles/base"
    old = np.load(data / "audit.npz")
    ground = old["gt"][:, :2]
    base = np.load(data / "map.npz")
    xy = np.argwhere(base["mask"])
    labels = base["labels"][tuple(xy.T)]
    tree = cKDTree(xy * 0.05 + np.load(p / "auto.npz")["origin"])
    result = {}

    def metrics(accept, other, loc):
        err = np.linalg.norm(loc - ground, axis=1)
        gap, idx = tree.query(loc)
        pred = np.where((gap <= 0.426) & accept & ~other, labels[idx], -1)
        right = accept & ~other & (err <= 0.5)
        gross = accept & (other | (err > 2))
        return {
            "correct": int(right.sum()),
            "place": int(((pred == old["truth"]) & (pred >= 0)).sum()),
            "gross": int(gross.sum()),
            "reject": int((~accept).sum()),
            "other": int((other & accept).sum()),
            "utility": int(2 * right.sum() - accept.sum() - 9 * gross.sum()),
        }

    result["ROOM"] = metrics(old["ok"], old["other"], old["xy"])
    for title, (idx, value) in methods(name).items():
        ok = (idx >= 0) & (value >= 0)
        row = bank[np.clip(off + idx, 0, len(bank) - 1)]
        station = row[:, 0].astype(int)
        pos = survey["cams"][station, :2] + row[:, 3:5]
        result[title] = metrics(ok, survey["site"][station] != site, pos)
    from bridge import RoomMapper
    from compare import infer

    g = RoomMapper("court" if tag == "court" else "rooms").graph
    final = infer(name, temporal=False, g=g)
    station = final["h"][:, 0].astype(int)
    pos = survey["cams"][station, :2] + final["h"][:, 3:5]
    result["consensus"] = metrics(
        final["idx"] >= 0, survey["site"][station] != site, pos
    )
    if transport:
        obs = np.load(ROOT / f"transport_{name}_{variant}.npz")
        j = obs["h"][:, 0].astype(int)
        pos = survey["cams"][j, :2] + obs["h"][:, 3:5]
        result["transport"] = metrics(
            obs["address"] >= 0, survey["site"][j] != site, pos
        )
        return {
            key: result[key]
            for key in ["ROOM", "consensus", "filter_union", "transport"]
        }
    for title in (
        "ROOM",
        "count",
        "frame",
        "plain",
        "geometry",
        "unary",
        "filter_union",
        "time",
        "graph",
        "consensus",
    ):
        print(tag, title, *result[title].values())
    (ROOT / "eval" / (name + ".json")).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
