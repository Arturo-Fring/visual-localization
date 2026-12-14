"""Итоговые счётчики, доверительные интервалы по компонентам и локальная воспроизводимость."""

import json
import sys

import numpy as np
from atlas_links import atlas
from consensus import nearest
from metrics import Audit, evaluate
from visual import ROOT, rotation


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def counts(data, dt, group, name, address):
    got = data["accepted"]
    err = data["err"]
    good = got & (err <= 0.5)
    bad = got & (err > 2)
    gap = runs(~got)
    # От начала нового эпизода до первой текущей, подтверждённой эталоном позы.
    starts = np.arange(0, len(dt), 80)
    if name in ("stress", "repeat"):
        starts = starts[1:]

    def recovery(start):
        hit = np.flatnonzero(good[start : start + 80 - start % 80])
        if not len(hit):
            return np.inf
        return float(dt[start + 1 : start + hit[0] + 1].sum())

    after = [recovery(i) for i in starts]
    rejected = np.array([dt[l:r].sum() for l, r in gap])
    stats = {
        "accepted": int(got.sum()),
        "correct": int(good.sum()),
        "address": int(address.sum()),
        "gross": int(bad.sum()),
        "wrong": int((got & ~good).sum()),
        "refused": int((~got).sum()),
        "utility": int(data["reward"].sum()),
        "p90_m": round(float(np.percentile(err[got], 90)), 4) if got.any() else None,
        "longest_s": round(float(rejected.max(initial=0)), 3),
        "first": int(good[starts].sum()),
        "starts": len(starts),
        "not_recovered": int(np.isinf(after).sum()),
        "cost": [
            int(data["reward"].sum() + (10 - k) * bad.sum()) for k in (1, 5, 10, 20)
        ],
    }
    stats["recovery_s"] = (
        np.percentile(np.array(after)[np.isfinite(after)], [50, 90, 100])
        .round(3)
        .tolist()
        if np.isfinite(after).any()
        else []
    )
    if name in ("repeat", "stress"):
        left, right = (27, 31) if name == "repeat" else (36, 42)
        loc = np.arange(len(dt)) % 80
        stats["covered_emissions"] = int(got[(loc >= left) & (loc < right)].sum())
        a = np.array([recovery(i) for i in range(right, len(dt), 80)])
        stats["after_cover_s"] = (
            np.percentile(a[np.isfinite(a)], [50, 90, 100]).round(3).tolist()
        )
        stats["lost_after_cover"] = int(np.isinf(a).sum())
    return stats


def interval(a, b, groups):
    delta = np.c_[
        a["reward"] - b["reward"],
        a["correct"].astype(int) - b["correct"],
        a["address"].astype(int) - b["address"],
        a["gross"].astype(int) - b["gross"],
    ]
    rows = np.stack([delta[groups == k].sum(0) for k in np.unique(groups)])
    rng = np.random.default_rng(216141)
    stat = rows[rng.integers(len(rows), size=(10000, len(rows)))].sum(1)
    return {
        "observed": rows.sum(0).tolist(),
        "ci": np.percentile(stat, [2.5, 97.5], axis=0).round(2).tolist(),
    }


def report(name, g):
    group = np.load(
        ROOT / "eval" / ("test.npz" if name == "stress" else name + ".npz")
    )["group"]
    allstats = {}
    records = {}
    for suffix in ("", "_12"):
        tag = name + suffix
        seq = np.load(ROOT / ("seq_" + tag + ".npz"))
        raw = seq["h"]
        dt = seq["dt"]
        audit = Audit(tag, raw, seq["lengths"])
        _, info = evaluate(tag, verbose=False)
        addr = np.array([nearest(g, int(h[0]), h[3:6]) for h in raw])
        for method in (
            ("unary", "time", "filter")
            if suffix
            else (
                "count",
                "corr",
                "frame",
                "plain",
                "geometry",
                "unary",
                "blind",
                "space",
                "time",
                "graph",
                "filter_union",
            )
        ):
            data = info[method]
            accepted = data["accepted"]
            exact = np.zeros(len(dt), bool)
            exact[accepted] = addr[data["ids"][accepted]] == audit.label[accepted]
            data.update(address=exact, gross=accepted & (data["err"] > 2))
            allstats[method + suffix] = counts(data, dt, group, name, exact)
            records[method + suffix] = data
    for kind in ("consensus", "path"):
        chosen = np.load(ROOT / f"{kind}_{name}.npz")
        accepted = chosen["idx"] >= 0
        h = chosen["h"][accepted]
        audit = Audit(name, h, accepted.astype(int))
        addr = np.full(len(dt), -1)
        addr[accepted] = [nearest(g, int(x[0]), x[3:6]) for x in h]
        np.save(ROOT / f"address_{kind}_{name}.npy", addr)
        err = np.full(len(dt), np.inf)
        err[accepted] = audit.err
        reward = np.zeros(len(dt), int)
        reward[accepted] = audit.y
        exact = accepted & (addr == audit.label)
        data = {
            "accepted": accepted,
            "err": err,
            "correct": err <= 0.5,
            "reward": reward,
            "address": exact,
            "gross": accepted & (err > 2),
        }
        allstats[kind] = counts(data, dt, group, name, exact)
        allstats[kind]["base_address"] = int((chosen["address"] == audit.label).sum())
        records[kind] = data
        if kind == "consensus":
            previous = dict(data, address=chosen["address"] == audit.label)
            records["old_links"] = previous
    pairs = {
        k: interval(records["consensus"], records[k], group)
        for k in ("unary_12", "plain", "filter_union", "unary", "old_links", "path")
    }
    print(
        name,
        [
            (
                k,
                *[
                    allstats[k][i]
                    for i in ("correct", "address", "gross", "refused", "utility")
                ],
            )
            for k in ("unary_12", "plain", "filter_union", "time", "consensus", "path")
        ],
        flush=True,
    )
    return {"metrics": allstats, "paired": pairs}


def live():
    rows = [json.loads(line) for line in (ROOT / "live.jsonl").read_text().splitlines()]
    assert len(rows) == 160
    d = np.load(ROOT / "eval/world.npz")["poses"][::6]
    truth = np.load(ROOT / "eval/test.npz")["poses"][: len(rows)]
    errors = []
    for i, r in enumerate(rows):
        if r["answer"] is not None:
            v = r["answer"]
            ref = d[v["station"]]
            est = ref[:3] + rotation(ref[3]) @ v["xyz"]
            errors.append(np.linalg.norm(est - truth[i, :3]))
    return {
        "frames": len(rows),
        "correct": int((np.array(errors) <= 0.5).sum()),
        "refused": len(rows) - len(errors),
        "gross": int((np.array(errors) > 2).sum()),
        "first_ms": round(rows[0]["ms"], 2),
        "ms": np.percentile([r["ms"] for r in rows[1:]], [50, 90, 99])
        .round(2)
        .tolist(),
    }


if __name__ == "__main__":
    g = atlas("closure")
    out = {"live": live()}
    print(out, flush=True)
    for s in sys.argv[1:]:
        out[s] = report(s, g)
    (ROOT / "eval/summary.json").write_text(json.dumps(out, indent=2))
