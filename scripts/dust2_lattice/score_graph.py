"""Оценка готовых решений. Отдельно измеряем пропуски, подмену карты и восстановление."""

import json
import sys

import numpy as np
from inference import MODES, Z, assess, data, target
from reliability import VARIANTS
from sequence_graph import schedule


def variants(split):
    for file, prefix, keys in [
        ("output", "", ["safe", "strict", *MODES]),
        (
            "paths_output",
            "neg_",
            ("flat", "one", "flow", "path_hard", "path", "path_fixed"),
        ),
        ("trees", "tree_", ("frame", "one", "chains", "all")),
        ("reliability", "risk_", VARIANTS),
        (
            "extra",
            "post_",
            [
                s + "_" + k
                for s in ("pair", "cov", "dist")
                for k in ("none", "hard", "soft")
            ],
        ),
    ]:
        path = Z / split / (file + ".npz")
        if not path.exists():
            continue
        f = np.load(path)
        for k in keys:
            j, p = f[k].T
            yield prefix + k, j.astype(int), p


def events(split, y):
    # Смена сегмента вычисляется для метрик и недоступна решающему правилу.
    result = []
    for a, clip in enumerate(schedule(split)):
        for t, (tag, i) in enumerate(clip):
            at = 150 * a + t
            if t == 0:
                if y[at, 0] >= 0:
                    result.append(("cold", at))
            elif clip[t - 1] != (tag, i - 1):
                if y[at, 0] >= 0:
                    result.append(
                        (
                            "reentry"
                            if y[at - 1, 0] < 0
                            else "switch"
                            if y[at, 0] != y[at - 1, 0]
                            else "jump",
                            at,
                        )
                    )
            elif i // 150 in (1, 4, 7) and i % 150 == 75 and y[at, 0] >= 0:
                result.append(("occlusion", at))
    return result


def summarize(split):
    _, m, dt = data(split)
    y, d = target(split, m)
    n = len(m)
    ids = np.arange(n)
    obscured = np.array(
        [
            i // 150 in (1, 4, 7) and 60 <= i % 150 < 75
            for c in schedule(split)
            for _, i in c
        ]
    )
    known = y[:, 3] >= 0
    off = (y[:, 0] >= 0) & ~known
    mixed = ((m[:, :, 1] == 0) & (m[:, :, 0] > 0)).any(1) & (
        (m[:, :, 1] == 1) & (m[:, :, 0] > 0)
    ).any(1)
    # Две допустимые позы, разделённые более чем на два метра или на разных картах.
    broad = np.zeros(n, bool)
    for i, arr in enumerate(m):
        loc = arr[arr[:, 7] > 0]
        if len(loc) > 1:
            broad[i] = (
                np.ptp(loc[:, 1]) > 0
                or np.linalg.norm(loc[:, None, 2:4] - loc[None, :, 2:4], axis=2).max()
                > 2
            )
    meta = {
        "frames": n,
        "known": int(known.sum()),
        "outside": int(off.sum()),
        "unseen": int((y[:, 0] < 0).sum()),
        "both": int(mixed.sum()),
        "ambiguous": int(broad.sum()),
        "black": int(obscured.sum()),
        "seconds": float(dt.sum()),
    }
    print(split, meta)
    methods = {}
    e = events(split, y)
    for name, j, p in variants(split):
        sel = m[ids, j]
        if name not in ("safe", "strict"):
            p = np.where((sel[:, 9] >= 0) & (sel[:, 0] > 0), p, 0)
        row = assess(y, d, m, j, p)
        out = {k: row[k] for k in ("ece", "brier", "high_bad", "high", "bins")}
        joint = (sel[:, 1] == y[:, 0]) & (sel[:, 4] == y[:, 3]) & (d[ids, j] <= 0.25)
        for cut in (0.5, 0.8, 0.9, "top30"):
            if cut == "top30":
                if name in ("safe", "strict"):
                    continue
                use = np.zeros(n, bool)
                use[np.argsort(-p, kind="stable")[: int(0.3 * n)]] = True
                use &= p > 0
            else:
                use = p >= cut
            r = assess(y, d, m, j, use.astype(float))
            for k in ("ece", "bins", "brier", "high_bad", "high"):
                r.pop(k)
            ok = joint & use
            gross = use & (d[ids, j] > 2)
            r.update(
                ambiguous_accept=int((broad & use).sum()),
                ambiguous_joint=int((broad & ok).sum()),
                ambiguous_gross=int((broad & gross).sum()),
                black_accept=int((obscured & use).sum()),
                outside=int((off & use).sum()),
            )
            if cut == 0.8:
                # Интервал до первого успеха, время отсчитывается от предъявления первого кадра события.
                ev = []
                for kind, i in e:
                    stop = min(
                        (i // 150 + 1) * 150, next((t for _, t in e if t > i), n)
                    )
                    times = np.cumsum(dt[i:stop]) - dt[i]
                    at = np.flatnonzero(ok[i:stop])
                    ev.append(
                        [
                            kind,
                            i,
                            round(float(times[at[0]]), 4) if len(at) else None,
                            int(gross[i:stop][times < 1].sum()),
                            bool(known[i]),
                        ]
                    )
                r["events"] = ev
                r["blocks"] = np.array(r["blocks"]).reshape(8, 3, -1).sum(1).tolist()
                print(
                    name,
                    *[
                        r[k]
                        for k in (
                            "correct",
                            "joint",
                            "gross",
                            "off",
                            "false_map",
                            "unseen",
                            "miss",
                        )
                    ],
                    round(row["brier"], 4),
                )
            else:
                r.pop("blocks")
            out[str(cut)] = r
        methods[name] = out
    # Две дорожки с обменом хвостами 4 и 5 также остаются единым блоком.
    rng = np.random.default_rng(99822)
    report = {}
    for left, right in [
        ("neg_flow", "strict"),
        ("neg_flow", "neg_flat"),
        ("neg_flow", "neg_one"),
        ("cov", "dist"),
        ("neg_path", "neg_path_hard"),
        ("neg_path", "neg_path_fixed"),
        ("risk_soft", "risk_single"),
        ("risk_soft", "risk_one"),
        ("risk_soft", "risk_hard"),
        ("risk_soft", "strict"),
        ("risk_soft", "risk_sequential"),
        ("risk_soft", "risk_current"),
        ("risk_soft", "post_pair_none"),
        ("risk_soft", "post_pair_hard"),
        ("post_cov_none", "post_dist_none"),
    ]:
        if left not in methods or right not in methods:
            continue
        diff = np.subtract(
            methods[left]["0.8"]["blocks"], methods[right]["0.8"]["blocks"]
        )
        grouped = np.vstack([diff[:4], diff[4] + diff[5], diff[6:]])
        sums = grouped[rng.integers(7, size=(10000, 7))].sum(1)
        report[left + "-" + right] = np.vstack(
            [diff.sum(0), np.quantile(sums, [0.025, 0.975], axis=0)]
        ).tolist()
    (Z / split / "summary.json").write_text(
        json.dumps(
            {"meta": meta, "methods": methods, "paired": report},
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    summarize(sys.argv[1])
