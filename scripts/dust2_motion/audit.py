"""Воспроизводимый аудит независимости данных, графа и потоковых предсказаний."""

import csv
import functools
import hashlib
import itertools
import json
import operator
from pathlib import Path

import cv2
import numpy as np
from evaluate import A, D, align, apply, inputs, node, truth
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sequence import Confirm

OUT = Path("docs/lab_evidence/dust2-motion")


def edges(ids):
    return {tuple(sorted(v)) for v in itertools.pairwise(ids)}


def hashes(folder):
    files = sorted(folder.glob("[0-9]*.png"))
    return [hashlib.sha256(cv2.imread(str(path))).hexdigest() for path in files]


def rows(stem):
    return [json.loads(r) for r in (D / f"{stem}.jsonl").read_text().splitlines()]


def report():
    cfg = json.loads((D / "topology.json").read_text())
    seeds = truth("loops")[cfg["seed_ids"], :2]
    graph = np.zeros((len(seeds),) * 2)
    for a, b, w in cfg["physical"]:
        assert all(j - i == 8 for i, j in w)
        graph[a, b] = graph[b, a] = 1
    visual = {(a, b) for a, b, _ in cfg["visual"]}
    physical = {(a, b) for a, b, _ in cfg["physical"]}
    counts = {
        "places": len(seeds),
        "physical": len(physical),
        "visual": len(visual),
        "both": len(physical & visual),
        "components": connected_components(graph)[0],
        "candidates": len(cfg["candidates"]),
    }
    data = np.load(D / "loops/sparse.npz")
    tr, _ = align("loops")
    unit = np.linalg.norm(np.ptp(data["T"][data["valid"], :, 3], axis=0))
    stream = truth("loops")
    path = np.load(D / "eval/path.npy")
    tree = cKDTree(stream[:, :2])
    fresh, y, _sel = inputs("fresh")
    dist = tree.query(fresh[:, :2])[0]
    assert dist.min() >= 0.45
    test, yt, st = inputs("test")
    used = edges(path)
    split = {
        "frames": len(stream),
        "edges": len(used),
        "fresh_labels": len(set(y)),
        "fresh_distance_m": np.percentile(dist, [0, 50, 100]).tolist(),
        "test_median_m": float(np.median(tree.query(test[st, :2])[0])),
        "test_labels": len(set(yt[st])),
    }
    records = []
    results = {}
    for run in ["live"] + [f"pass{k}" for k in range(4)]:
        live = rows(run)
        if run == "live":
            gt = fresh
        else:
            p = np.load(D / "eval" / f"{run}.npz")
            assert not used & edges(p["route"])
            gt = p["poses"]
        assert len(live) == len(gt)
        distance, nearest = cKDTree(seeds).query(gt[:, :2], k=2)
        target = nearest[:, 0]
        anchor = node(gt)
        pred = apply(np.array([r.get("center", [0.0, 0.0, 0.0]) for r in live]), tr)
        out = node(pred)
        place = np.array([r["place"] for r in live])
        err = np.linalg.norm(pred[:, :2] - gt[:, :2], axis=1)
        valid = place >= 0
        gate = Confirm(unit)
        keep = np.array([gate.accept(r) for r in live]) if run != "live" else valid

        def score(sel, place=place, target=target, out=out, anchor=anchor, err=err):
            return {
                "accepted": int(sel.sum()),
                "native": int(((place == target) & sel).sum()),
                "anchor": int(((out == anchor) & sel).sum()),
                "within25": int(((err < 0.25) & sel).sum()),
                "gross": int(((err > 2) & sel).sum()),
                "p95": float(np.percentile(err[sel], 95)) if sel.any() else None,
            }

        wrong = valid & (place != target)
        gap = distance[wrong, 1] - distance[wrong, 0]
        results[run] = {
            "wrong_second_nearest": int((place[wrong] == nearest[wrong, 1]).sum()),
            "max_wrong_gap": float(gap.max(initial=0)),
            "n": len(live),
            "places": len(set(target)),
            "raw": score(valid),
            "confirmed": score(keep),
            "ms": np.percentile([r["ms"] for r in live], [50, 95]).tolist(),
        }
        if run == "live":
            batch = np.load(D / "eval/loops_safe_fresh.npz")
            assert np.array_equal(valid, batch["valid"])
            assert np.array_equal(out[valid], batch["out"][valid])
        for i, r in enumerate(live):
            records.append(
                [
                    run,
                    i,
                    int(target[i]),
                    int(place[i]),
                    anchor[i],
                    out[i] if valid[i] else -1,
                    round(err[i], 5) if valid[i] else "",
                    r["n"],
                    int(keep[i]),
                ]
            )
    print(counts, split, results, flush=True)
    survey = hashes(D / "rgb")
    queries = hashes(D / "queries")
    passes = functools.reduce(
        operator.iadd, [hashes(D / f"pass{k}") for k in range(4)], []
    )
    archive = functools.reduce(
        operator.iadd, [hashes(A / s) for s in ["dev", "test", "survey"]], []
    )
    assert len(queries) == len(fresh) and len(survey) == len(stream)
    assert len(passes) == len(records) - len(queries)
    assert len(set(queries + passes)) == len(queries + passes)
    assert not set(queries + passes) & set(survey + archive)
    assert not set(survey) & set(archive)
    split["decoded_sha256"] = {
        name: hashlib.sha256("".join(val).encode()).hexdigest()
        for name, val in [("stream", survey), ("fresh", queries), ("drive", passes)]
    }
    scores = {
        f.stem: json.loads(f.read_text())
        for f in sorted((D / "eval").glob("*.json"))
        if f.stem != "anchor_pose"
    }
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "summary.json").write_text(
        json.dumps(
            {"split": split, "graph": counts, "live": results, "metrics": scores},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    (OUT / "topology.json").write_text(json.dumps(cfg, indent=1) + "\n")
    with (OUT / "queries.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "run",
                "frame",
                "place_gt",
                "place",
                "anchor_gt",
                "anchor",
                "xy_m",
                "inliers",
                "kept",
            ]
        )
        writer.writerows(records)
    np.savetxt(
        OUT / "cameras.csv",
        np.c_[data["ids"], data["valid"], data["T"].reshape(-1, 12)],
        delimiter=",",
        fmt="%.9g",
        header="frame,valid,"
        + ",".join(f"t{i}{j}" for i in range(3) for j in range(4)),
        comments="",
    )


if __name__ == "__main__":
    report()
