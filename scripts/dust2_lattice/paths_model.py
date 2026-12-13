"""Передача массы вдоль рёбер во времени. Ни одна старая поза не может сама стать ответом."""

import json
import sys
import time

import numpy as np
from inference import Z, assess, data, decide, fit, posterior, target


def messages(m, dt, weights, hard=False, unit=False):
    # Свёртка дискретной меры кандидатов с изотропным ядром достижимости.
    # За масштаб берём номинальные 0,1 м за 0,2 с исходных проходов.
    if unit:
        dt = np.full_like(dt, 0.2)
    if hard:
        best = weights.argmax(1)
        w = np.zeros_like(weights)
        idx = np.arange(len(m))
        w[idx, best] = weights.sum(1)
        weights = w
    features = []
    elapsed = np.zeros(len(m))
    for delay in (1, 2, 3):
        elapsed += np.roll(dt, delay - 1)
        sigma = 0.5 * elapsed
        old = np.roll(m, delay, axis=0)
        prev = np.roll(weights, delay, axis=0)
        msg = np.zeros(weights.shape)
        for t in range(len(m)):
            if t % 150 < delay:
                continue
            u = int((m[t, :, 0] > 0).sum())
            v = int((old[t, :, 0] > 0).sum())
            if not u or not v:
                continue
            delta = m[t, :u, None, 2:4] - old[t, None, :v, 2:4]
            prob = np.exp(-0.5 * np.square(delta).sum(2) / sigma[t] ** 2)
            prob *= m[t, :u, None, 1] == old[t, None, :v, 1]
            msg[t, :u] = prob @ prev[t, :v]
        features.append(msg)
    return np.stack(features, axis=2)


def run(split):
    x, m, dt = data(split)
    y, d = target(split, m) if split == "train" else (None, None)
    if split == "train":
        models = {mode: fit(x, m, y, d, mode, True) for mode in ("flow", "flat", "one")}
    else:
        models = dict(np.load(Z / "paths.npz"))
    v = posterior(x, m, "flow", models["flow"])[0]
    result = {}
    costs = {}
    for mode in ("flat", "one", "flow", "path_hard", "path", "path_fixed"):
        t = time.perf_counter()
        xx = x
        if mode.startswith("path"):
            extra = messages(
                m, dt, v, hard=mode == "path_hard", unit=mode == "path_fixed"
            )
            xx = np.concatenate([x, extra], axis=2)
            if split == "train":
                models[mode] = fit(xx, m, y, d, mode, True)
        a, b = posterior(xx, m, mode, models[mode])
        j, p = decide(m, a)
        costs[mode] = 1000 * (time.perf_counter() - t) / len(x)
        result[mode] = np.c_[j, p]
        result[mode + "_weights"] = a
        result[mode + "_null"] = b
    if split == "train":
        np.savez(Z / "paths.npz", **models)
        return
    np.savez(Z / split / "paths_output.npz", **result)
    y, d = target(split, m)
    report = {}
    for mode, cost in costs.items():
        j, p = result[mode].T
        r = assess(y, d, m, j.astype(int), p)
        r["ms"] = cost
        report[mode] = r
        print(mode, round(r["brier"], 4), end=" ")
        for cut in (0.5, 0.8, 0.9):
            b = assess(y, d, m, j.astype(int), np.where(p >= cut, p, 0))
            print([b[k] for k in ("correct", "gross", "off", "false_map")], end=" ")
        print()
    (Z / split / "paths_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
