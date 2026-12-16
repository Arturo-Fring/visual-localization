"""Dense cross-view depth contradiction. Reject inconsistent edges, never add one."""

import json
import sys

import numpy as np
from evaluate import truth
from evidence import write
from infer import Policy
from inputs import ROOT, Frames
from vision import angle, lift, move


def cross(i, j, T, depth, K):
    y, x = np.mgrid[4:358:8, 4:478:8]
    p = np.c_[x.ravel(), y.ravel()]
    xyz = lift(p, depth[j], K)
    q = move(xyz, T) @ K.T
    x, y = np.rint(q[:, :2] / q[:, 2:].clip(0.001)).astype(int).T
    z = depth[i][y.clip(0, 359), x.clip(0, 479)]
    ok = (
        (x >= 0)
        & (x < 480)
        & (y >= 0)
        & (y < 360)
        & (q[:, 2] > 0.25)
        & (q[:, 2] < 6)
        & (xyz[:, 2] > 0.25)
        & (xyz[:, 2] < 6)
        & (z > 0.25)
        & (z < 6)
    )
    # A mapped sample in front of a measured surface contradicts free space.
    return int(np.sum(ok & (q[:, 2] < z - 0.12))), int(ok.sum())


def inspect(name):
    folder = ROOT / name
    policy = Policy(folder)
    frames = Frames(name.split("/")[0])
    ids = policy.map["ids"]
    z = [frames.depth(i) for i in ids]
    records = []
    for i, j, e in policy.links.edges(data=True):
        T = policy.transform[i, j]
        mismatch, n = np.sum(
            [
                cross(i, j, T, z, frames.K),
                cross(j, i, policy.transform[j, i], z, frames.K),
            ],
            axis=0,
        )
        # Compare with an independent, short-baseline path through a third view.
        cycles = []
        for k in set(policy.links[i]) & set(policy.links[j]):
            if policy.links[i][k]["loop"] or policy.links[j][k]["loop"]:
                continue
            delta = np.linalg.inv(T) @ policy.transform[i, k] @ policy.transform[k, j]
            cycles.append(np.linalg.norm(delta[:3, 3]) < 0.15 and angle(delta) < 6)
        records.append(
            {
                "i": i,
                "j": j,
                "loop": e["loop"],
                "n": int(n),
                "ratio": float(mismatch / max(1, n)),
                "cycles": len(cycles),
                "agree": int(sum(cycles)),
            }
        )
    (ROOT / (name.replace("/", "-") + "-conflicts.json")).write_text(
        json.dumps(records)
    )
    actual = truth(frames, ids)
    stats = {}
    for r in records:
        i, j = r["i"], r["j"]
        delta = np.linalg.inv(actual[j]) @ actual[i] @ policy.transform[i, j]
        wrong = np.linalg.norm(delta[:3, 3]) > 0.5 or angle(delta) > 20
        kind = "loop" if r["loop"] else "near"
        for k, reject in [
            ("none", False),
            ("depth", r["ratio"] > 0.05 or r["n"] < 200),
            ("cycle", r["cycles"] >= 2 and not r["agree"]),
            (
                "combined",
                r["ratio"] > 0.05
                or r["n"] < 200
                or (r["cycles"] >= 2 and not r["agree"]),
            ),
        ]:
            counts = stats.setdefault(kind + "_" + k, [0, 0])
            if not reject:
                counts[int(wrong)] += 1
    print(name, stats, flush=True)
    return stats


if __name__ == "__main__":
    write("conflicts", {key: inspect(key) for key in sys.argv[1:]})
