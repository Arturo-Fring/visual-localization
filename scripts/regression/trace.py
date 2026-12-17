"""Как менялись ответы на одних и тех же кадрах и где именно пропадал результат."""

import json
from collections import Counter

import numpy as np
from acquire import O
from score import OUT, pair, write


def trace(raw_rows):
    frames = [
        json.loads(line) for line in (OUT / "frames.jsonl").read_text().splitlines()
    ]
    stats = {}
    for tag in frames[0]["pred"]:
        groups = {}
        for f in frames:
            angle = (
                "same" if f["axis"] <= 45 else "opposite" if f["axis"] > 90 else "side"
            )
            groups.setdefault(angle, Counter())[f["pred"][tag][0]] += 1
        stats[tag] = groups
    runs = {}
    for name in ["studio", "office", "office2", "hold"]:
        z = np.load(O / (name + "-xy.npz"))
        methods = [k for k in z.files if k not in ["truth", "M"]]

        def ok(key, z=z):
            return np.linalg.norm(z[key] - z["truth"], axis=1) <= 0.5

        a = ok(methods[0])
        runs[name] = {}
        for key in methods:
            b = ok(key)
            runs[name][key] = {"gain": np.where(b & ~a)[0], "lost": np.where(a & ~b)[0]}
            if len(a) == 450:
                runs[name][key]["paired"] = pair(a, b)
    audits = {}
    for method in ["joint", "balanced", "root", "pano", "graph", "target"]:
        rows = raw_rows[method]
        audits[method] = {
            "max_pairs_p50": np.median([max(v["n"] for v in group) for group in rows]),
            "total_pairs": sum(v["n"] for g in rows for v in g),
            "inliers": sum(v["h"]["n"] for g in rows for v in g if v["h"]),
        }
    return {"by_direction": stats, "xy": runs, "matching": audits}


if __name__ == "__main__":
    rows = json.loads((O / "trials.json").read_text())["rows"]
    raw_rows = {k: [r["trials"][k] for r in rows] for k in rows[0]["trials"]}
    write("trace", trace(raw_rows))
