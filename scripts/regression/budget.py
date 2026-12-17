"""Досъёмка при фиксированных станциях и связях. Тестируется бюджет визуального банка."""

import json
from functools import lru_cache

import cv2
import numpy as np
from decisions import choose
from localize import verify, vlad
from passive import Geometry, agreement, compact, patch, rank, select
from sequence import WEIGHTS
from vision import features
from wheel_map import ROOT, Wheel, cameras, geometry, records


def subsets(stable):
    n = len(stable) // 6
    row = stable.reshape(n, 6)[:, ::2]
    strength = row + np.roll(row, -1, axis=1)
    rng = np.random.default_rng(42)
    key = rng.random(strength.shape)
    base = np.arange(0, n * 6, 2)
    result = {"three": base, "six": np.arange(n * 6)}
    for name, value in [("weak", strength), ("strong", -strength), ("uniform", 0)]:
        pick = np.argmin(value + key, axis=1)
        result[name] = np.sort(np.r_[base, 6 * np.arange(n) + pick * 2 + 1])
    return result


def decide(graph, hs, w):
    order = rank(hs, w)
    single = select(graph, order)[0]
    # Голос от другой станции. Оба решения измерены независимо на текущем RGB.
    candidates = [h for h in order if h["logit"] >= 0]
    paired = [
        h
        for h in candidates
        if any(t["j"] // 6 != h["j"] // 6 and graph.close(t, h) for t in candidates)
    ]
    return {
        "pnp": compact(choose(hs)),
        "single": compact(single),
        "pair": compact(paired[0] if paired else None),
        "add": compact(single or (paired[0] if paired else None)),
    }


def predict():
    cv2.setNumThreads(1)
    f, q = Wheel(), Wheel(True)
    w = json.loads(WEIGHTS.read_text())["all"]
    banks = subsets(np.load(ROOT / "stable.npy"))
    enc = np.load(ROOT / "index.npz")
    code, index = enc["code"], enc["index"]
    m = geometry("checked")
    graph = Geometry(*cameras(f, m))
    refs = list(records(f, range(len(index))))

    @lru_cache(1024)
    def template(j):
        return patch(f.rgb(j), f.depth(j), f.K)

    groups = np.load(ROOT / "sensor.npz")["group"]
    rows = []
    for i in np.flatnonzero(groups < 2):
        gray = cv2.cvtColor(q.rgb(i), cv2.COLOR_BGR2GRAY)
        p, d, _ = features(q, i, "xfeat")
        sim = index @ vlad(d, code)
        choices = {
            tag: ids[np.argsort(-sim[ids])[:8]].tolist() for tag, ids in banks.items()
        }
        pool = {}
        for j in sorted(set().union(*choices.values())):
            h = verify(refs[j], p, d, q.K, 0, sim[j])
            if h:
                h["tiles"], h["photo"] = agreement(template(j), gray, q.K, h["T"])
                pool[j] = h
        rows.append(
            {
                tag: decide(graph, [pool[j] for j in ids if j in pool], w)
                for tag, ids in choices.items()
            }
        )
        if i % 250 == 0:
            print(i, flush=True)
    (ROOT / "budget.json").write_text(json.dumps(rows, allow_nan=False))


def measure():
    from score import label, write
    from wheel_map import rig

    rows = json.loads((ROOT / "budget.json").read_text())
    data = np.load(ROOT / "eval/input.npz")
    ref, q = data["ref"], data["q"]
    assert len(rows) == (q[:, 5] < 2).sum()

    def evaluate(h, r):
        if not h:
            return False, False, True
        j = h["j"]
        D = np.eye(4)
        R = rig(*r[3:5])
        D[:3, :3] = R @ rig(j % 6 * np.pi / 3, 0.27).T
        D[:3, 3] = R @ (ref[j // 6] - r[:3])
        return *label(D @ h["T"]), False

    out = {}
    for tag in rows[0]:
        out[tag] = {}
        for mode in rows[0][tag]:
            a = np.array(
                [
                    evaluate(row[tag][mode], r)
                    for row, r in zip(rows, q[: len(rows)], strict=True)
                ]
            )
            out[tag][mode] = [a[q[: len(rows), 5] == k].sum(0) for k in (0, 1)]
    print(out)
    write("budget", out)


if __name__ == "__main__":
    predict()
    measure()
