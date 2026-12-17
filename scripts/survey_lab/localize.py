"""RGB only after initialization. Save all candidate and inlier witnesses."""

import json
import sys
import time

import cv2
import numpy as np
from bank import load, persons
from inputs import ROOT, Frames
from vision import extract, features, match, solve


def vlad(d, centers):
    if not len(d):
        return np.zeros(centers.size, "f")
    index = (d @ centers.T).argmax(1)
    sums = np.zeros_like(centers)
    np.add.at(sums, index, d - centers[index])
    sums /= np.linalg.norm(sums, axis=1, keepdims=True).clip(0.0001)
    return sums.ravel() / max(np.linalg.norm(sums), 0.001)


def dictionary(refs, words=48):
    rng = np.random.default_rng(42)
    pool = np.vstack([d[::4] for _, _, _, d, _ in refs])
    pool = pool[rng.choice(len(pool), min(12000, len(pool)), replace=False)]
    c = pool[:words].copy()
    for _ in range(6):
        label = (pool @ c.T).argmax(1)
        means = np.zeros_like(c)
        np.add.at(means, label, pool)
        c = means / np.linalg.norm(means, axis=1, keepdims=True).clip(0.001)
    return c


def verify(ref, p, d, K, rank, similarity):
    _j, _virtual, _pixels, desc, _xyz = ref
    i, k = match(desc, d).T
    return fit_pairs(ref, p, i, k, K, rank, similarity)


def fit_pairs(ref, p, i, k, K, rank, similarity):
    j, virtual, _, _, xyz = ref
    solution = solve(xyz[i], p[k], K)
    if solution is None:
        return None
    pose, ok, err = solution
    area = np.prod(np.ptp(p[k[ok]], axis=0)) / (480 * 360)
    n = len(ok)
    score = n * np.sqrt(n / len(i)) * min(1, area / 0.08) / (1 + err / 3)
    return {
        "j": j,
        "v": virtual,
        "T": pose.tolist(),
        "n": n,
        "total": len(i),
        "err": err,
        "area": float(area),
        "rank": rank,
        "sim": float(similarity),
        "score": float(score),
        "matches": np.c_[i[ok], k[ok]].tolist(),
    }


def propagate(prev, image, refs, K):
    gray, h, p = prev
    a, b = np.array(h["matches"]).T
    uv = np.ascontiguousarray(p[b], dtype="f")
    flow = cv2.calcOpticalFlowPyrLK
    y, ok, err = flow(gray, image, uv, None)
    x, back, _ = flow(image, gray, y, None)
    valid = (
        (ok[:, 0] > 0)
        & (back[:, 0] > 0)
        & (err[:, 0] < 18)
        & (np.linalg.norm(x - uv, axis=1) < 1)
    )
    ids = np.flatnonzero(valid)
    result = fit_pairs(refs[h["ref"]], y, a[ids], ids, K, 0, -2.0)
    if result and result["score"] >= 12 and result["area"] >= 0.04:
        result.update(ref=h["ref"], flow=True)
        return image, result, y
    return None


def perturb(image, mode, i):
    if mode == "stress":
        rng = np.random.default_rng(i)
        small = cv2.resize(image, (240, 180), interpolation=cv2.INTER_AREA)
        return np.clip(
            0.55 * cv2.resize(small, (480, 360)) + rng.normal(0, 8, image.shape), 0, 255
        ).astype("uint8")
    if mode == "outage" and 8 <= i % 30 < 13:
        return np.zeros_like(image)
    return image


def run(site, variant, mode):
    start = time.perf_counter()
    cv2.setRNGSeed(42)
    _f, m, refs, kind = load(site, variant, mode)
    centers = dictionary(refs)
    index = np.array([vlad(r[3], centers) for r in refs])
    nbytes = (
        sum(p.nbytes + d.nbytes + x.nbytes for _, _, p, d, x in refs)
        + index.nbytes
        + centers.nbytes
    )
    out = ROOT / site / variant
    poses = m["poses"]
    groups = m.get("component", np.zeros(len(poses), int))
    q = Frames(
        "apartment_1" if mode == "foreign" else site,
        True,
        mode if mode in ("new", "door", "chair") else None,
    )
    setup = time.perf_counter() - start
    rows = []
    previous = None
    state = None
    prev_station = None
    for t, i in enumerate(q.queries()):
        if t % 30 == 0:
            previous = None
        live = mode in ("flow", "black", "live", "jump")
        if live:
            tick = time.perf_counter()
            if mode == "jump" and t % 30 >= 13:
                i = q.queries()[(t + len(q.queries()) // 2) % len(q.queries())]
            image = perturb(q.rgb(i), "outage" if mode == "black" else mode, t)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if mode != "live" and t % 5 and state is not None:
                state = propagate(state, gray, refs, q.K)
                if state:
                    h = state[1]
                    rows.append(
                        {
                            "i": i,
                            "clip": t // 30,
                            "features": 0.0,
                            "search": time.perf_counter() - tick,
                            "attempts": [h["ref"]],
                            "global_search": False,
                            "h": [h],
                        }
                    )
                    continue
            p, d = extract(image, kind)
            d = d.astype("e").astype("f")
            cost = time.perf_counter() - tick
        elif mode in ("stress", "outage"):
            image = perturb(q.rgb(i), mode, t)
            tick = time.perf_counter()
            p, d = extract(image, kind)
            cost = time.perf_counter() - tick
        else:
            p, d, cost = features(q, i, kind)
        tick = time.perf_counter()
        if mode == "semantic":
            keep = ~persons(q.rgb(i), p)
            p, d = p[keep], d[keep]
        if mode == "compact":
            p, d = p[:256], d[:256]
        local = mode == "fast" and previous is not None and t % 5 != 0
        attempts = []
        hypotheses = []
        if local:
            same = np.flatnonzero(groups == groups[prev_station])
            ids = same[
                np.argsort(np.linalg.norm(poses[same, :3, 3] - previous, axis=1))[:3]
            ]
        else:
            ids = []
        for stage in range(2):
            if stage == 0 and not local:
                continue
            if stage:
                sim = index @ vlad(d, centers)
                ids = np.argsort(-sim)[:8]
            for rank, k in enumerate(ids):
                if int(k) in attempts:
                    continue
                attempts.append(int(k))
                h = verify(refs[k], p, d, q.K, rank, sim[k] if stage else -1.0)
                if h:
                    h["ref"] = int(k)
                    hypotheses.append(h)
            if any(h["score"] >= 10 for h in hypotheses):
                break
        best = max(hypotheses, key=lambda h: h["score"], default=None)
        previous = (
            (poses[best["j"]] @ best["T"])[:3, 3]
            if best and best["score"] >= 10
            else None
        )
        prev_station = best["j"] if best else None
        if live:
            state = (gray, best, p) if previous is not None else None
        rows.append(
            {
                "i": i,
                "clip": t // 30,
                "features": cost,
                "search": time.perf_counter() - tick,
                "attempts": attempts,
                "global_search": bool(stage),
                "h": hypotheses,
            }
        )
    report = {
        "site": site,
        "variant": variant,
        "mode": mode,
        "bank_bytes": nbytes,
        "setup": setup,
        "refs": [(j, v) for j, v, *_ in refs],
        "rows": rows,
    }
    (out / (mode + ".json")).write_text(json.dumps(report, allow_nan=False))
    print(
        site,
        variant,
        mode,
        len(refs),
        len(rows),
        sum(bool(r["h"]) for r in rows),
        round(time.perf_counter() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        site, variant, *modes = job.split("/")
        for mode in modes:
            run(site, variant, mode)
