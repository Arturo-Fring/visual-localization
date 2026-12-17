"""Дополнительная одномерная проверка сдвига вдоль плохо наблюдаемой оси."""

import json
import sys
import time
from functools import lru_cache

import numpy as np
from chain import photometric
from rigid import check, image, refine, sample
from sensors import B, Sensor, reference
from vision import match, move


def slide(r, a, b, x, y, K):
    if "T" not in r:
        return r
    _, n = sample(x[0], K)
    eig, V = np.linalg.eigh(n.T @ n / len(n))
    if r["ok"] and (eig[0] > 0.025 or (r["score"] < 1 and r["n"] > 50)):
        return r
    T = np.array(r["T"])

    def cost(t):
        return photometric(t, x, y, K) + photometric(np.linalg.inv(t), y, x, K)

    best = r["score"]
    original = best
    for axis in range(1 if r["ok"] else 2):

        def attempt(dt, T=T, axis=axis):
            t = T.copy()
            t[:3, 3] += V[:, axis] * dt
            return cost(t), t

        c, t = min((attempt(k * 0.015) for k in range(-50, 51)), key=lambda a: a[0])
        if c < best * 0.97:
            best, T = c, t
            h = refine(t, x, y, K)
            if h is not None and cost(h) < best:
                best, T = cost(h), h
    if best >= original * 0.97:
        return r
    c = check(T, x, y, K)
    i, j = match(a[1], b[1]).T
    good = np.linalg.norm(a[0][i] - move(b[0][j], T), axis=1) < 0.09
    n = int(good.sum())
    if n < 6:
        # Малое общее окно может дать почти нулевую среднюю ошибку.
        def support(t):
            d = check(t, x, y, K)
            return d["rays"] * (d["photo"] - 3 * d["conflict"])

        for axis in V.T[:2]:
            offsets = np.arange(-50, 51) * 0.015
            starts = np.tile(T, (len(offsets), 1, 1))
            starts[:, :3, 3] += offsets[:, None] * axis
            t = refine(max(starts, key=support), x, y, K)
            if t is not None and support(t) > support(T):
                T = t
        c = check(T, x, y, K)
        n = int((np.linalg.norm(a[0][i] - move(b[0][j], T), axis=1) < 0.09).sum())
        best = cost(T)
    # При малом числе точек требуется согласие почти всей видимой поверхности.
    ok = (
        c["rays"] >= 450
        and c["conflict"] < 0.05
        and c["hit"] > 0.65
        and c["photo"] > 0.5
        and (
            n >= 6 or (c["rays"] > 3000 and c["photo"] > 0.85 and c["conflict"] < 0.01)
        )
    )
    return {
        **r,
        **c,
        "n": n,
        "ok": ok,
        "T": T.tolist(),
        "score": best,
        "before": original,
        "lambda_min": eig[0],
    }


def run(site):
    f = Sensor(site)
    start = time.perf_counter()

    @lru_cache(2)
    def frame(i):
        return reference(f, i), image(f, i)

    rows = [
        json.loads(line)
        for line in (B / (site + "-dense.jsonl")).read_text().splitlines()
    ]
    assert len(rows) == len(f.survey()) - 1
    out = []
    for r in rows:
        a, x = frame(r["i"])
        b, y = frame(r["j"])
        out.append(slide(r, a, b, x, y, f.K))
    (B / (site + "-slide.json")).write_text(json.dumps(out))
    print(
        site,
        len(out),
        sum("before" in r for r in out),
        round(time.perf_counter() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
