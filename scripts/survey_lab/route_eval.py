"""Independent route audit and controlled replay of changes, in grid cells."""

import json
from collections import Counter

import numpy as np
from control import align
from inputs import ROOT
from route import CELL, DIR, Planner


def audit():
    p = Planner()
    r, t, _ = align("survey", "apartment_0")
    nav = np.load(".lab/transfer/apartment_0/nav.npz")

    def clearance(ij):
        xy = (np.array(ij) * CELL + p.origin) @ r[:2, :2] + t[:2]
        uv = np.rint((xy - nav["origin"]) / nav["step"]).astype(int)
        ok = (uv >= 0).all(1) & (uv < nav["d"].shape).all(1)
        d = np.zeros(len(ij))
        d[ok] = nav["d"][tuple(uv[ok].T)]
        return d

    out = {}
    for key, ij in [("route", p.g["path"]), ("map", np.argwhere(p.cc > 0))]:
        d = clearance(ij)
        out[key] = {
            "cells": len(d),
            "margin_25": int(sum(d >= 0.25)),
            "margin_45": int(sum(d >= 0.45)),
            "min_m": float(d.min()),
        }
    rows = json.loads((DIR / "base.scored.json").read_text())["rows"]
    # A distant endpoint in the principal connected region.
    goal = int(p.g["names"][-1])
    out["goal"] = goal
    valid = []
    status = Counter()
    for i, row in enumerate(rows):
        h = row["decisions"].get("stream")
        code, path = p.plan(h, goal)
        status[code] += 1
        if path:
            actual = p.cell((np.array(row["gt"])[:2, 3] - t[:2]) @ r[:2, :2].T)
            start = tuple(path[0])
            same = actual is not None and p.g["labels"][actual] == p.g["labels"][start]
            valid.append((len(path), i, bool(same), float(clearance(path).min()), path))
    out.update(
        status=status,
        same_place=sum(x[2] for x in valid),
        valid_25=sum(x[3] >= 0.25 for x in valid),
    )
    length, i, _, _, path = max(valid)
    out.update(frame=i, length=(length - 1) * CELL)
    h = rows[i]["decisions"]["stream"]
    # Geometric interventions: obstruct a narrow portal or place a movable object on the path.
    ij = np.array(path)
    mid = ij[length // 4 : -length // 4]
    door = mid[p.g["margin"][tuple(mid.T)].argmin()]
    table = mid[p.g["margin"][tuple(mid.T)].argmax()]
    for label, center, rad in [("door", door, 6), ("furniture", table, 3)]:
        occ = np.zeros_like(p.cc, bool)
        x, y = center
        occ[x - rad : x + rad + 1, y - rad : y + rad + 1] = True
        code, alt = Planner(blocked=occ).plan(h, goal)
        out[label] = {
            "cell": center.tolist(),
            "radius_cells": rad,
            "status": code,
            "alternative": (len(alt) - 1) * CELL if alt else None,
        }
    print(out)
    (ROOT / "route.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    audit()
