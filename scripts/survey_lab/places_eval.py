"""One fixed raster and set of labels for all place decisions in this experiment."""

import json

import numpy as np
from control import align
from evidence import write
from inputs import ROOT
from route import DIR, Planner


def place(plan, xy):
    cell = plan.cell(xy)
    return int(plan.g["labels"][cell]) if cell is not None else -1


def compare():
    plan = Planner()
    r, t, _ = align("survey", "apartment_0")
    output = {}
    rows = json.loads((DIR / "base.scored.json").read_text())["rows"]
    guided = json.loads((ROOT / "apartment_0-full-guided.json").read_text())
    actual = np.array(
        [place(plan, (np.array(x["gt"])[:2, 3] - t[:2]) @ r[:2, :2].T) for x in rows]
    )
    for key in [
        "retrieval",
        "isolated",
        "local",
        "global",
        "graph",
        "stream",
        "projection",
        "stream_xy",
        "fresh_xy",
    ]:
        pred = []
        for row, refined in zip(rows, guided, strict=True):
            method = {
                "projection": "isolated",
                "stream_xy": "stream",
                "fresh_xy": "stream",
            }.get(key, key)
            h = row["decisions"].get(method)
            if not h:
                pred.append(-1)
                continue
            if key == "fresh_xy":
                h = refined["neighbors"] or h
            xy = (
                plan.xy(h)
                if key in ("projection", "stream_xy", "fresh_xy")
                else plan.poses[h["address"], :2, 3]
            )
            pred.append(place(plan, xy))
        pred = np.array(pred)
        output[key] = {
            "known": int(sum(actual >= 0)),
            "correct": int(sum((actual == pred) & (actual >= 0))),
            "wrong": int(sum((pred >= 0) & (pred != actual) & (actual >= 0))),
            "outside": int(sum((pred >= 0) & (actual < 0))),
            "abstained": int(sum(pred < 0)),
        }
    write("places", output)
    print(output)


if __name__ == "__main__":
    compare()
