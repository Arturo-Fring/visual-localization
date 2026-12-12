"""Парные интервалы по опытам, анализ области применимости и цены досъёмки."""

import json

import numpy as np
from field_data import BASE, DIVISORS, METHODS, N_DIR, REPEAT, RINGS, ROOT, ROUND, N
from learn import lookup
from scipy import ndimage as nd
from sklearn.metrics import roc_auc_score

SITES = ("court", "vault")
LIMIT = RINGS * N_DIR


def load(p):
    return json.loads(p.read_text())


def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def blocks(x):
    return np.r_[
        x[:LIMIT].reshape(RINGS, N_DIR).sum(1), x[LIMIT:].reshape(-1, 150).sum(1)
    ]


def paired(values, den=None):
    """Пересэмплируем независимо в каждой зоне и типе записи, парность методов сохраняется."""
    rng = np.random.default_rng(591177)
    draws = np.zeros((10000, 2))
    total = np.zeros(2)
    for i, x in enumerate(values):
        x = np.asarray(x, float)
        w = np.ones_like(x) if den is None else den[i]
        rows = (
            np.column_stack([blocks(x), blocks(w)])
            if len(x) == N
            else np.column_stack([x, w])
        )
        total += rows.sum(0)
        for part in (rows[:RINGS], rows[RINGS:]):
            if len(part):
                draws += part[
                    rng.integers(len(part), size=(len(draws), len(part)))
                ].sum(1)
    good = draws[:, 1] > 0
    q = np.quantile(draws[good, 0] / draws[good, 1], [0.025, 0.975])
    return [float(total[0] / total[1]), *q.tolist()]


def table_metrics(p):
    q = np.load(p / "eval/probes.npz")
    t = dict(np.load(BASE / p.name / "features.npz"))
    i, j = lookup(t, q["xy"], q["yaw"])
    dist = np.linalg.norm(t["centers"][i, :2] - q["xy"], axis=1)
    y = np.load(p / "eval/errors.npz")
    base = y["pnp"]
    ok = base <= 0.25
    f = np.load(BASE / p.name / "forecast2.npz")
    pred = {
        k: f[k][i, j]
        for k in (
            "full_trees",
            "weighted",
            "coverage",
            "no_dino_trees",
            "fisher",
            "constant",
        )
    }
    if ROUND == 3:
        ext = dict(np.load(p / "features.npz"))
        ix = lookup(ext, q["xy"], q["yaw"])
        for name, path in [("halo", "halo"), ("refit", "forecast3")]:
            pred[name] = np.load(p / (path + ".npz"))["full_trees"][ix]
    old = BASE.parent / "topology" / p.name
    origin = np.load(old / "frame.npz")["origin"]
    cells = tuple(np.rint((q["xy"] - origin) / 0.1).astype(int).T)
    inside = np.load(old / "regions.npz")["labels"][cells] >= 0
    comp, _ = nd.label(np.load(old / "eval/physical.npz")["code"] == 4)
    connected = comp[cells] == (np.argmax(np.bincount(comp.ravel())[1:]) + 1)
    far = np.load(p / "eval/separation.npy") >= 0.3
    x = t["x"][i, j]
    details = {}

    def stats(sel):
        if not sel.any():
            return {}
        counts = {
            k: [int((v[sel] <= 0.25).sum()), int((v[sel] > 2).sum())]
            for k, v in y.items()
            if k.startswith("pnp") and (k == "pnp" or k.endswith("_1"))
        }
        return {
            "n": int(sel.sum()),
            "ok_gross": counts,
            "miss": int(np.isnan(base[sel]).sum()),
            "max_snap": float(dist[sel].max()),
            "observed": float(ok[sel].mean()),
            "forecast": {
                k: [float(v[sel].mean()), float(((ok[sel] - v[sel]) ** 2).mean())]
                for k, v in pred.items()
            },
        }

    for name, sel in [
        ("all", np.ones(N, bool)),
        ("inside", inside),
        ("outside", ~inside),
        ("remote", far),
        ("connected", connected),
        ("isolated", ~connected),
        ("connected_remote", connected & far),
        ("long_snap", dist > 0.4),
    ]:
        details[name] = stats(sel)
    details["passes"] = [stats((np.arange(N) - LIMIT) // 150 == k) for k in range(8)]
    details["risk_bins"] = [
        stats(np.minimum((pred["full_trees"] * 5).astype(int), 4) == k)
        for k in range(5)
    ]
    # Признаки в истинной позиции нужны только для ретроспективной диагностики.
    for title, v in [
        ("confusion", x[:, 5]),
        ("support", -x[:, 8]),
        ("risk", 1 - pred["full_trees"]),
    ]:
        details[title] = {}
        for name, sel, loss in [
            ("failure", np.ones(N, bool), ~ok),
            ("false", np.isfinite(base), base > 2),
            ("salad_false", np.ones(N, bool), y["salad"] > 2),
        ]:
            if len(np.unique(loss[sel])) == 2:
                details[title][name] = float(roc_auc_score(loss[sel], v[sel]))
    details["budgets"] = {}
    for mode in METHODS:
        jobs = np.load(p / "actions.npz")[mode]
        ids = np.load(p / f"poses_{mode}.npz")["order"]
        details["budgets"][mode] = [
            [
                len(jobs) // d,
                int((ids < len(jobs) // d).sum() // 2),
                len(np.load(p / f"new_{mode}_{d}.npz")["xyz"]),
                int((y[f"pnp_{mode}_{d}"] <= 0.25).sum() - ok.sum()),
                int((y[f"pnp_{mode}_{d}"] > 2).sum() - (base > 2).sum()),
            ]
            for d in reversed(DIVISORS)
        ]
    save(p / "eval/diagnostics.json", details)
    print(
        p.name,
        "inside/outside",
        inside.sum(),
        (~inside).sum(),
        "direction",
        [
            (
                k,
                int(
                    ok[:LIMIT]
                    .reshape(-1, N_DIR)[
                        np.arange(RINGS), v[:LIMIT].reshape(-1, N_DIR).argmax(1)
                    ]
                    .sum()
                ),
            )
            for k, v in pred.items()
            if k in ("full_trees", "refit")
        ],
    )
    return {
        "y": dict(y),
        "inside": inside,
        "connected": connected,
        "obs": ok,
        "pred": pred,
        "seq": load(p / "eval/sequence.json")["methods"],
    }


def stopping(source, target):
    # Переносится доля бюджета, не абсолютное число снимков. При равенстве берём меньшую.
    def utility(p):
        a = load(p / "eval/diagnostics.json")["budgets"]["rotate"]
        return np.array([[0, 0]] + [[row[0], row[3]] for row in a])

    train = utility(BASE / source)
    test = utility(REPEAT / target)
    out = {}
    for cost in [0, 0.5, 1, 2]:
        score = np.array([-cost, 1])
        k = int((train @ score).argmax())
        held = test @ score
        out[str(cost)] = {
            "stations": int(test[k, 0]),
            "gain": int(test[k, 1]),
            "utility": float(held[k]),
            "oracle_stations": int(test[held.argmax(), 0]),
            "regret": float(held.max() - held[k]),
        }
    return out


def analyse():
    data = [table_metrics(ROOT / site) for site in SITES]
    if ROUND == 1:
        table_metrics(ROOT / "mid")
    out = {}
    for key in (
        "weighted",
        "coverage",
        "fisher",
        "constant",
        "no_dino_trees",
        "halo",
        "refit",
    ):
        if key not in data[0]["pred"]:
            continue
        for group in ("all", "outside", "inside"):
            denom = [
                np.ones(N, bool)
                if group == "all"
                else d["inside"] == (group == "inside")
                for d in data
            ]
            diff = [
                (
                    (d["pred"][key] - d["obs"]) ** 2
                    - (d["pred"]["full_trees"] - d["obs"]) ** 2
                )
                * mask
                for d, mask in zip(data, denom, strict=True)
            ]
            out["brier_" + key + "_" + group] = paired(diff, denom)
    for k in ("full_trees", "refit"):
        if k not in data[0]["pred"]:
            continue
        high = []
        low = []
        avg = []
        for d in data:
            f = d["pred"][k][:LIMIT].reshape(-1, N_DIR)
            ok = d["obs"][:LIMIT].reshape(-1, N_DIR).astype(float)
            high.append(ok[np.arange(RINGS), f.argmax(1)])
            low.append(ok[np.arange(RINGS), f.argmin(1)])
            avg.append(ok.mean(1))
        out["direction_" + k] = {
            "best": int(np.sum(high)),
            "worst": int(np.sum(low)),
            "mean": float(np.mean(avg)),
            "gain": paired(np.subtract(high, avg)),
        }
    for a, b in [
        ("rotate", "base"),
        ("risk", "base"),
        ("rotate", "risk"),
        ("risk", "cover"),
        ("risk", "random"),
        ("rotate", "turn_random"),
        ("rotate", "turn_cover"),
        ("guard", "risk"),
        ("rim", "rotate"),
        ("rim_move", "guard"),
    ]:
        if a not in METHODS or b != "base" and b not in METHODS:
            continue

        def value(d, k):
            return d["y"]["pnp" if k == "base" else f"pnp_{k}_1"]

        for name, fn in [("correct", lambda x: x <= 0.25), ("gross", lambda x: x > 2)]:
            diff = [fn(value(d, a)).astype(float) - fn(value(d, b)) for d in data]
            out[f"{a}-{b}_{name}"] = paired(diff)
            masks = [d["connected"] for d in data]
            out[f"{a}-{b}_{name}_connected"] = paired(
                [v * w for v, w in zip(diff, masks, strict=True)], masks
            )
    for a, b in [
        ("fine", "xy"),
        ("gsvp_adj", "xy"),
        ("gsvp_stay", "g_stay"),
        ("base_graph", "base_speed"),
        ("rotate_graph", "rotate_speed"),
        ("rotate_graph", "base_graph"),
        ("rotate_graph", "base_single"),
    ]:
        for tag in ("pass", "far_pass"):
            out[f"{a}-{b}_{tag}"] = paired(
                [(np.array(d["seq"][a][tag]) - d["seq"][b][tag]) / 150 for d in data]
            )
    if ROUND == 2:
        out["stop"] = {
            site: stopping(SITES[1 - j], site) for j, site in enumerate(SITES)
        }
    save(ROOT / "paired.json", out)


if __name__ == "__main__":
    analyse()
