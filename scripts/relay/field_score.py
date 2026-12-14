"""Сверка клиентских JSON с внешней разметкой. Измеряем расхождение с пакетным стендом."""

import json
from pathlib import Path

import numpy as np
from report import lines
from scipy.spatial import cKDTree
from visual import ROOT, rotation


def check():
    data = lines("field_test.jsonl")
    assert len(data) == 544
    cams = np.load(ROOT / "eval/world.npz")["poses"][::6]
    tree = cKDTree(cams[:, :3])
    out = {}
    for tag in ("test", "repeat", "blind"):
        q = np.load(ROOT / f"eval/{tag}.npz")["poses"]
        final = np.load(ROOT / f"transport_{tag}_fresh.npz")
        baseline = final["address"]
        labels = tree.query(q[:, :3])[1]
        rows = [r for r in data if r["scene"] == tag]
        good = gross = places = refused = same = new = 0
        for r in rows:
            i = r["i"]
            a = r["answer"]
            if a is None:
                refused += 1
                same += int(baseline[i] < 0)
                continue
            assert a["map"] == "world"
            station = cams[a["station"]]
            est = station[:3] + rotation(station[3]) @ a["xyz"]
            err = np.linalg.norm(est - q[i, :3])
            good += int(err <= 0.5)
            gross += int(err > 2)
            places += int(a["place"] == labels[i])
            same += int(a["place"] == baseline[i])
            if a["source"] == "transport":
                assert a["confidence"] is None and a["inliers"] >= 6
                new += 1
        out[tag] = {
            "frames": len(rows),
            "correct": good,
            "gross": gross,
            "address": places,
            "refused": refused,
            "same_decision": same,
            "transport": new,
        }
    out["timing_ms"] = {
        "first": round(data[0]["ms"], 2),
        "p50_p90_p99": np.percentile([row["ms"] for row in data[1:]], [50, 90, 99])
        .round(2)
        .tolist(),
    }
    print(out)
    path = Path("docs/lab_evidence/relay/field.json")
    if path.exists():
        saved = json.loads(path.read_text())
        for s in ("test", "repeat", "blind"):
            assert saved[s] == out[s]
    else:
        path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    check()
