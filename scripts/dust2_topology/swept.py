"""Проверка всех весов рёбер на одинаковых парах после независимого прогона BVH."""

import itertools
import json

import numpy as np
from frame import H
from paths import route, routes
from sweep_check import checked_sweep


def evaluate():
    out = {}
    pairs = np.loadtxt(H / "eval/paths_graph.csv", delimiter=",", dtype=int)[:, :2]
    for tag in json.loads((H / "eval/graph_hashes.json").read_text()):
        status = checked_sweep(H, tag)
        data = routes(tag)
        counts = {e: 0 for e, v in status.items() if v != "clear"}
        lengths = []
        valid = 0
        for a, b in pairs:
            path = route(int(a), int(b), data)
            fail = False
            for edge in itertools.pairwise(path["parts"]):
                e = tuple(sorted(edge))
                if status[e] != "clear":
                    counts[e] += 1
                    fail = True
            valid += int(not fail)
            lengths.append(path["length"])
        out[tag] = {
            "valid": valid,
            "total": len(lengths),
            "mean": float(np.mean(lengths)),
            "failures": [[*k, v] for k, v in counts.items()],
        }
    print(
        H,
        [(t, row["valid"], round(row["mean"], 1)) for t, row in out.items()],
        out["graph"]["failures"],
    )
    (H / "eval/swept.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    evaluate()
