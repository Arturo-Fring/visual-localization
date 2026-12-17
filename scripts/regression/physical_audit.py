"""Факторное сравнение карт на одних концах. Никаких правок рабочих профилей."""

from itertools import combinations

import numpy as np
from catalog import BUILDS, paths
from control import align, survey_truth
from floorplan import compute
from profiles import CELL, auto, configured, inputs, read
from roads import control
from robot_profiles import height_status
from scipy import ndimage as nd
from score import write


def compare(key):
    p, _, mode, site = paths(key)
    a, data = inputs(key)
    r, t, _ = align(mode, site)
    x = survey_truth(site)
    end = x[np.linspace(0, len(x) // 2 - 1, 32).round().astype(int), :2]
    ij = np.rint(((end - t[:2]) @ r[:2, :2].T - a["origin"]) / CELL).astype(int)
    valid = control(site)(end)
    pairs = np.array(
        [
            (i, j)
            for i, j in combinations(range(len(end)), 2)
            if valid[i] and valid[j] and np.linalg.norm(end[i] - end[j]) > 1
        ]
    )

    check = control(site)

    # Общая эталонная маска прежнего профиля. Для узких машин это тест различия.
    def measure(mask):
        cc, n = nd.label(mask)
        hist = np.bincount(cc.ravel())[1:]
        hit = (ij >= 0).all(1) & (ij < mask.shape).all(1)
        ids = np.zeros(len(end), int)
        ids[hit] = cc[tuple(ij[hit].T)]
        i, j = ids[pairs].T
        return {
            "area": mask.sum() * CELL**2,
            "outside_reference": (
                ~check((np.argwhere(mask) * CELL + a["origin"]) @ r[:2, :2] + t[:2])
            ).sum()
            * CELL**2,
            "parts": n,
            "main": hist.max(initial=0) * CELL**2,
            "reachable": ((i == j) & (i > 0)).sum(),
        }

    out = {"requests": len(pairs), "stored": read(key, "base")[1]["parameters"]}
    for tag, cfg in [
        ("room", configured("room")),
        ("side", configured("room", side=0.45)),
        ("joint", configured("joint")),
        ("angle", configured("joint", slope=27)),
        ("wheel", configured("wheel")),
    ]:
        h = auto(a, data, cfg)
        if tag == "room":
            out["raw_delta"] = int((h["reason"] != a["reason"]).sum())
            # Исторический ROOM отбрасывал высокие точки до вычитания уровня пола.
            use = data["z"] < cfg["height"]
            raw = {
                k: (v[use] if k in ["rel", "i", "j"] else v) for k, v in data.items()
            }
            np.testing.assert_array_equal(auto(a, raw, cfg)["reason"], a["reason"])
            old = np.load(read(key, "base")[0] / "automatic.npz")
            np.testing.assert_array_equal(
                auto(a, data, out["stored"])["reason"], old["reason"]
            )
        out[tag] = dict(
            **measure(h["reason"] == 0),
            cells=np.bincount(h["reason"].ravel(), minlength=6),
        )
    if site == "court":
        compute(mode, site, relative=True)
        b = np.load(p / "relative.npz")
        out["relative"] = measure(b["reason"] == 0)
        frame = np.load(p / "frame.npz")["xyz"]
        stat = []
        for pos in frame:
            cell = tuple(np.rint((pos[:2] - a["origin"]) / CELL).astype(int))
            stat.append(
                [
                    height_status(pos[2], 0, True),
                    height_status(pos[2], b["floor"][cell], b["known"][cell]),
                ]
            )
        from collections import Counter

        out["camera"] = Counter("/".join(x) for x in stat)
    return out


if __name__ == "__main__":
    assert (
        height_status(1.05, 0.5, True) == "ok"
        and height_status(1.05, 0, True) == "height"
    )
    assert height_status(1.05, 0.5, False) == "unknown"
    write("physical", {key: compare(key) for key in BUILDS})
