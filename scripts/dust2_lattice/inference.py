"""Условная модель выбора адреса. Нулевая гипотеза всегда участвует в нормировке."""

import json
import sys
import time

import numpy as np
from pack import BLOCKS, NAMES, Z
from scipy.optimize import minimize


def data(split):
    files = sorted((Z / split).glob("??.npz"))
    rows = [dict(np.load(f)) for f in files]
    return [np.concatenate([v[k] for v in rows]) for k in ("x", "m", "dt")]


def target(split, m):
    y = np.load(Z / split / "truth.npy")
    d = np.linalg.norm(m[:, :, 2:4] - y[:, None, 1:3], axis=2) * y[:, 4, None]
    d[m[:, :, 1] != y[:, 0, None]] = np.inf
    return y, d


def select(m, mode):
    direct = m[:, :, 6] == 0
    valid = m[:, :, 0] > 0
    if mode == "one":
        # Единственный предшественник с максимальным числом инлайеров.
        winner = (m[:, :, 0] * direct).argmax(1)
        ix = (np.arange(len(m))[:, None] - m[:, :, 6].astype(int)).clip(0)
        return valid & (direct | (m[:, :, 8] == winner[ix]))
    if mode == "flat":
        return valid & direct
    if mode == "pair":
        return valid & direct & (m[:, :, 5] < 2)
    if mode == "cov":
        return valid & direct & (m[:, :, 5] != 3)
    if mode == "dist":
        return valid & direct & (m[:, :, 5] != 2)
    return valid


def columns(mode):
    groups = ["basic", "mask"]
    if mode != "nofield":
        groups += ["field"]
    if mode not in ("novisual", "lite"):
        groups += ["visual"]
    if mode not in ("nosem", "lite"):
        groups += ["semantic"]
    if mode not in ("flat", "pair", "cov", "dist"):
        groups += ["time"]
        if mode not in ("flow", "one"):
            groups += ["metric"]
            if mode != "motion":
                groups += ["edge", "competition"]
    if mode.startswith("path"):
        groups = ["basic", "mask", "field", "visual", "semantic", "time"]
    base = [NAMES.index(k) for g in groups for k in BLOCKS[g].split()]
    if mode.startswith("path"):
        base.extend(range(len(NAMES), len(NAMES) + 3))
    return base


def design(x, m, mode, model=None):
    valid = select(m, mode)
    a = x[valid][:, columns(mode)].astype(float)
    if model is None:
        mu = a.mean(0)
        mu[0] = 0
        sd = a.std(0).clip(1e-5)
        sd[0] = 1
    else:
        mu, sd = model[:2]
    return valid, (a - mu) / sd, mu, sd


def fit(x, m, y, d, mode, negative=False):
    v, a, mu, sd = design(x, m, mode)
    # Правильны все способы получить тот же адрес. Максимизируем их суммарную массу.
    good = v & (m[:, :, 4] == y[:, 3, None]) & (d <= 0.25)
    pos = good[v].astype(float)
    null = (~good.any(1)).astype(float)
    row = np.nonzero(v)[0]
    wrong = (m[:, :, 1] != y[:, 0, None])[v]

    def objective(w):
        logits = a @ w
        z = np.exp(np.clip(logits, -100, 100))
        den = 1 + np.bincount(row, z, minlength=len(x))
        num = null + np.bincount(row, z * pos, minlength=len(x))
        loss = np.log(den / num).sum() + 0.5 * w @ w
        grad = z / den[row] - z * pos / num[row]
        if negative:
            # При исключении верной карты все оставшиеся кандидаты конкурируют с отказом.
            rest = 1 + np.bincount(row, z * wrong, minlength=len(x))
            loss += np.log(rest).sum()
            grad += z * wrong / rest[row]
        return loss, a.T @ grad + w

    opt = minimize(
        objective,
        np.zeros(a.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 300},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return np.array([mu, sd, opt.x])


def posterior(x, m, mode, model):
    valid, a, _, _ = design(x, m, mode, model)
    weights = np.zeros(valid.shape)
    weights[valid] = np.exp(np.clip(a @ model[2], -100, 100))
    den = 1 + weights.sum(1)
    return weights / den[:, None], 1 / den


def decide(m, weights):
    # Объединяем конкурирующие ветви, которые голосуют за одно физическое место.
    count = int(m[:, :, 4].max()) + 1
    addr = m[:, :, 1].astype(int) * count + m[:, :, 4].astype(int)
    probs = np.zeros((len(m), 2 * count))
    np.add.at(probs, (np.arange(len(m))[:, None], addr), weights)
    place = probs.argmax(1)
    j = (weights * (addr == place[:, None])).argmax(1)
    return j, probs.max(1)


def baseline(m, strict):
    v = (m[:, :, 6] == 0) & (m[:, :, 7] > 0)
    # В каждой карте исходный PnP имеет приоритет, далее побеждает карта с большим числом инлайеров.
    for site in [0, 1]:
        same = m[:, :, 1] == site
        has = (v & same & (m[:, :, 5] == 0)).any(1)
        v &= ~(has[:, None] & same & (m[:, :, 5] == 1))
    v &= m[:, :, 5] < 2
    j = (v * m[:, :, 0]).argmax(1)
    take = m[np.arange(len(m)), j]
    ok = take[:, 9] >= 0 if strict else take[:, 10] <= 0.25
    return j, (v.any(1) & ok).astype(float)


def assess(y, d, m, j, p):
    k = np.arange(len(y))
    sel = m[k, j]
    known = y[:, 3] >= 0
    take = (p >= 0.5) & (sel[:, 0] > 0)
    same = sel[:, 1] == y[:, 0]
    hit = same & (sel[:, 4] == y[:, 3])
    correct = hit & take
    gross = take & (d[k, j] > 2)
    target = hit & (d[k, j] <= 0.25) & (sel[:, 0] > 0)
    unknown = y[:, 0] < 0
    losses = np.c_[
        correct,
        gross,
        take & ~known,
        take & ~same,
        take & ~hit,
        known & ~take,
        take & target,
    ]
    bins = []
    for b in range(10):
        use = np.minimum((p * 10).astype(int), 9) == b
        if use.any():
            bins.append(
                [int(use.sum()), float(p[use].mean()), float(target[use].mean())]
            )
    return {
        "correct": int(correct.sum()),
        "known": int(known.sum()),
        "gross": int(gross.sum()),
        "gross_known": int((gross & known).sum()),
        "off": int((~known & take).sum()),
        "false_map": int((~same & take).sum()),
        "unseen": int((unknown & take).sum()),
        "accepted": int(take.sum()),
        "miss": int((known & ~take).sum()),
        "joint": int((target & take).sum()),
        "high_bad": int(((p >= 0.95) & ~target).sum()),
        "high": int((p >= 0.95).sum()),
        "brier": float(((p - target) ** 2).mean()),
        "ece": float(sum(a * abs(b - c) for a, b, c in bins) / len(p)),
        "bins": bins,
        "blocks": losses.reshape(-1, 150, 7).sum(1).tolist(),
    }


MODES = [
    "pair",
    "cov",
    "dist",
    "flat",
    "one",
    "flow",
    "motion",
    "graph",
    "nofield",
    "nosem",
    "novisual",
    "lite",
]


def run(split):
    if split == "train":
        x, m, _ = data(split)
        y, d = target(split, m)
        params = {mode: fit(x, m, y, d, mode) for mode in MODES}
        np.savez(Z / "params.npz", **params)
        return
    params = dict(np.load(Z / "params.npz"))
    x, m, _ = data(split)
    results = {}
    timing = {}
    for mode in ["safe", "strict", *MODES]:
        t = time.perf_counter()
        if mode in ("safe", "strict"):
            j, p = baseline(m, mode == "strict")
        else:
            weights, null = posterior(x, m, mode, params[mode])
            j, p = decide(m, weights)
            if mode in ("graph", "lite", "flat"):
                results[mode + "_weights"] = weights
                results[mode + "_null"] = null
        timing[mode] = 1000 * (time.perf_counter() - t) / len(m)
        results[mode] = np.c_[j, p]
    np.savez(Z / split / "output.npz", **results)
    # Только после записи результатов открываем ответы.
    y, d = target(split, m)
    report = {}
    for mode, ms in timing.items():
        j, p = results[mode].T
        r = assess(y, d, m, j.astype(int), p)
        r["ms"] = ms
        report[mode] = r
        print(
            mode,
            *[
                r[k]
                for k in ("correct", "joint", "gross", "off", "false_map", "high_bad")
            ],
            round(r["brier"], 4),
        )
    (Z / split / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
