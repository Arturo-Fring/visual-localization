"""Paired graph contrasts, loop failure audit and transfer of a six-DoF verifier."""

import json

import numpy as np
from evaluate import truth
from evidence import write
from infer import Policy
from inputs import ROOT, Frames
from scipy.special import expit
from train import fit
from vision import angle


def contrast(rows, left, right):
    def correct(r, key):
        h = r["decisions"].get(key)
        return int(r["known"] == 1 and h is not None and h["address"] == r["truth"])

    delta = np.array([correct(r, right) - correct(r, left) for r in rows])
    blocks = np.array([sum(delta[i : i + 30]) for i in range(0, len(delta), 30)])
    draws = np.random.default_rng(42).choice(blocks, (5000, len(blocks))).sum(1)
    return {
        "blocks": blocks.tolist(),
        "delta": int(delta.sum()),
        "gains": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "interval": np.percentile(draws, [2.5, 97.5]).tolist(),
    }


def error(h, r, poses):
    T = np.linalg.inv(r["gt"]) @ poses[h["j"]] @ h["T"]
    return np.linalg.norm(T[:3, 3]), angle(T)


def vector(h):
    return [
        np.log(h["n"]),
        h["err"],
        np.sqrt(h["area"]),
        h["n"] / h["total"],
        h["sim"],
        np.log1p(len(h["support"])),
    ]


def examples(folder, mode="base"):
    rows = json.loads((folder / (mode + ".scored.json")).read_text())["rows"]
    poses = truth(Frames(folder.parent.name), np.load(folder / "map.npz")["ids"])
    return rows, poses


def training():
    X, Y = [], []
    for name in ("full", "partial"):
        rows, poses = examples(ROOT / "apartment_0" / name)
        for r in rows:
            if r["known"] == 0:
                continue
            for h in r["h"]:
                d, a = error(h, r, poses)
                X.append(vector(h))
                Y.append(float(r["known"] == 1 and d <= 0.5 and a <= 20))
    return fit(np.array(X), np.array(Y)), len(X), int(sum(Y))


def verify(rows, poses, w):
    results = {}
    for mode in ("rule", "trained", "support", "persistent", "guard"):
        accepted = []
        for i, r in enumerate(rows):
            if not r["h"]:
                continue
            if mode == "trained":
                probs = expit(w[0] + np.array([vector(h) for h in r["h"]]) @ w[1:])
                if max(probs) < 0.90:
                    continue
                h = r["h"][int(probs.argmax())]
            else:
                d = r["decisions"].get("isolated" if mode == "rule" else "stream")
                if not d:
                    continue
                h = next(h for h in r["h"] if h["ref"] == d["ref"])
                if mode == "support" and not h["support"]:
                    continue
                if mode == "persistent" and h["time"] <= h["graph"]:
                    continue
                if mode == "guard" and not h["support"] and h["time"] <= h["graph"]:
                    continue
            d, a = error(h, r, poses)
            accepted.append((r["known"], d, a, i))
        results[mode] = {
            "accepted": len(accepted),
            "correct": sum(
                int(k == 1 and d <= 0.5 and a <= 20) for k, d, a, _ in accepted
            ),
            "gross": [i for k, d, a, i in accepted if k == 1 and (d > 2 or a > 60)],
            "unknown": [i for k, d, a, i in accepted if k == -1],
        }
    return results


def audit(folder, w):
    rows, poses = examples(folder)
    policy = Policy(folder)
    # Keep exactly the same accepted frames and pose. Only change the address.
    for row in rows:
        if "isolated" not in row["decisions"]:
            continue
        eligible = [
            h
            for h in row["h"]
            if h["score"] >= 9 and h["n"] >= 9 and h["area"] >= 0.025
        ]
        nearest = min(eligible, key=lambda h: np.linalg.norm(np.array(h["T"])[:3, 3]))
        row["decisions"]["nearest"] = {"address": nearest["j"]}
    tag = folder.parent.name + "-" + folder.name
    result = {
        "paired": {
            b + "-" + a: contrast(rows, a, b)
            for a, b in [
                ("isolated", "local"),
                ("nearest", "local"),
                ("local", "global"),
                ("local", "graph"),
                ("graph", "stream"),
            ]
        }
    }
    links = {}
    for i, j, e in policy.links.edges(data=True):
        delta = np.linalg.inv(poses[j]) @ poses[i] @ policy.transform[i, j]
        links.setdefault("loop" if e["loop"] else "near", []).append(
            (np.linalg.norm(delta[:3, 3]), angle(delta), i, j)
        )
    result["edges"] = {
        kind: {
            "n": len(edges),
            "median": np.median(np.array(edges)[:, :2], axis=0).tolist(),
            "bad": [
                (i, j, round(float(d), 3), round(float(a), 1))
                for d, a, i, j in edges
                if d > 0.5 or a > 20
            ],
        }
        for kind, edges in links.items()
    }
    for mode in ("base", "stress"):
        if (folder / (mode + ".scored.json")).exists():
            result[mode] = verify(examples(folder, mode)[0], poses, w)
    guided = ROOT / (tag + "-guided.json")
    if guided.exists():
        rec = json.loads(guided.read_text())
        for method in ["stream", "single", "neighbors"]:
            err = []
            additional = []
            times = []
            addr = 0
            for r, x in zip(rows, rec, strict=True):
                if r["known"] != 1 or "stream" not in r["decisions"]:
                    continue
                d = x.get(method) or r["decisions"]["stream"]
                if "fresh" in d:
                    additional.append(d["fresh"])
                times.append(x.get(method + "_seconds", 0) * 1000)
                err.append(error(d, r, poses))
                addr += int(d["address"] == r["truth"])
            result[method] = {
                "median": np.median(err, axis=0).tolist(),
                "p90": np.percentile(err, 90, axis=0).tolist(),
                "addresses": addr,
                "tight": sum(int(d <= 0.05 and a <= 5) for d, a in err),
                "correct": sum(int(d <= 0.5 and a <= 20) for d, a in err),
                "updated": len(additional),
                "fresh": float(np.median(additional)) if additional else 0,
                "ms": float(np.median(times)),
            }
    for mode in ("black", "jump"):
        if not (folder / (mode + ".scored.json")).exists():
            continue
        cur, _ = examples(folder, mode)
        delays = []
        for i in range(0, len(cur) - 13, 30):
            delay = None
            for j, r in enumerate(cur[i + 13 : i + 30]):
                d = r["decisions"].get("stream")
                if d and d["local"][0] <= 0.5 and d["local"][1] <= 20:
                    delay = j
                    break
            delays.append(delay)
        result[mode] = {
            "delays": delays,
            "during": sum(
                int("stream" in r["decisions"] and 8 <= i % 30 < 13)
                for i, r in enumerate(cur)
            ),
        }
    return result


if __name__ == "__main__":
    w, n, pos = training()
    output = {"fit": {"w": w.tolist(), "n": n, "positive": pos}}
    for name in (
        "apartment_0/full",
        "apartment_0/partial",
        "office/submaps",
        "chess/submaps",
        "1_room/submaps",
        "1_desk/full",
        "1_desk2/submaps",
        "3_walking_xyz/submaps",
        "3_sitting_xyz/submaps",
    ):
        folder = ROOT / name
        if not (folder / "base.scored.json").exists():
            continue
        a = audit(folder, w)
        print(
            name,
            [(k, len(v["bad"]), v["n"]) for k, v in a["edges"].items()],
            [
                (k, v["correct"], len(v["gross"]), len(v["unknown"]))
                for k, v in a["base"].items()
            ],
            [a[k]["tight"] for k in ("stream", "single", "neighbors") if k in a],
        )
        output[name] = a
    write("audit", output)
