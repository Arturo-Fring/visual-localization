"""Refine the same accepted RGB hypotheses with fresh guided associations."""

import json
import sys
import time

import numpy as np
from bank import load
from infer import Policy, infer
from inputs import ROOT, Frames
from scipy.spatial import cKDTree
from vision import angle, features, move, solve


def guided(h, bank, policy, p, d, K, neighbors):
    j = h["j"]
    T = np.asarray(h["T"])
    near = policy.neighbors(j)
    ids = [j]
    if neighbors:
        ids += sorted(policy.links[j], key=lambda i: policy.links[j][i]["cost"])[:4]
    tree = cKDTree(p)
    proposals = []
    for i in ids:
        if i not in near:
            continue
        _, _, _, desc, local = bank[i]
        xyz = move(local, near[i])
        q = move(xyz, np.linalg.inv(T)) @ K.T
        uv = q[:, :2] / q[:, 2:].clip(0.01)
        dist, idx = tree.query(uv, k=min(4, len(d)))
        u, v = np.where((dist <= 10) & (q[:, 2:] > 0.2))
        if not len(u):
            continue
        k = idx[u, v]
        similarity = (desc[u] * d[k]).sum(1)
        for a, b, s in zip(u, k, similarity):
            if s > 0.68:
                proposals.append((float(s), int(b), i, int(a), xyz[a]))
    used = set()
    pairs = {}
    for s, k, i, a, x in sorted(proposals, key=lambda item: -item[0]):
        if k not in pairs and (i, a) not in used:
            used.add((i, a))
            pairs[k] = (i, a, x)
    if len(pairs) < 12:
        return
    qidx = np.array(list(pairs))
    result = solve(np.vstack([v[2] for v in pairs.values()]), p[qidx], K)
    if not result:
        return
    refined, keep, err = result
    delta = np.linalg.inv(T) @ refined
    if (
        np.linalg.norm(delta[:3, 3]) > 0.15
        or angle(delta) > 6
        or len(keep) < h["n"] * 0.8
    ):
        return
    active = qidx[keep]
    witnesses = [[int(k), *pairs[k][:2]] for k in active]
    return {
        "j": j,
        "T": refined.tolist(),
        "pairs": witnesses,
        "error": err,
        "fresh": len(set(active) - set(np.asarray(h["matches"])[:, 1])),
        "address": min(
            near, key=lambda l: np.linalg.norm(near[l][:3, 3] - refined[:3, 3])
        ),
    }


def process(site, variant):
    folder = ROOT / site / variant
    report = infer(folder / "base.json")
    policy = Policy(folder)
    _, _, bank, _ = load(site, variant, "base")
    q = Frames(site, True)
    result = []
    for row in report["rows"]:
        rec = {}
        result.append(rec)
        decision = row["decisions"].get("stream")
        if not decision:
            continue
        p, d, _ = features(q, row["i"], "xfeat")
        h = next(h for h in row["h"] if h["ref"] == decision["ref"])
        for method in ["single", "neighbors"]:
            start = time.perf_counter()
            rec[method] = guided(h, bank, policy, p, d, q.K, method == "neighbors")
            rec[method + "_seconds"] = time.perf_counter() - start
    (ROOT / f"{site}-{variant}-guided.json").write_text(json.dumps(result))
    print(site, len(result), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        process(*job.split("/"))
