"""Парная проверка каждого решения. Отказ никогда не заменяется предыдущим адресом."""

import json
import sys

import numpy as np
from decision import VARIANTS, matrix, rank, records
from labels import Labels
from room_data import ROOT, SITES, bundle


def stats(rows):
    a = np.asarray(rows)
    known, take, hit, place, far, bad, err, other, wrong = a.T
    valid = take.astype(bool)
    local = valid & (known > 0) & np.isfinite(err)
    q = np.percentile(err[local], [50, 90, 99]).tolist() if local.any() else []
    return {
        "total": len(a),
        "known": int(known.sum()),
        "accepted": int(take.sum()),
        "hit": int(hit.sum()),
        "place": int(place.sum()),
        "gross": int(far.sum()),
        "false_accept": int(bad.sum()),
        "unknown_map": int(other.sum()),
        "wrong_map": int(wrong.sum()),
        "reject": int(len(a) - take.sum()),
        "xy": q,
    }


def score(mode):
    test = Labels(mode, "test")
    dust = mode == "dust"
    sites = ["court"] if dust else list(SITES)
    model = dict(np.load(ROOT / "weights.npz"))
    variants = ["inliers"] if dust else ["vpr", "inliers", *VARIANTS, "loose", "strict"]
    result = {k: [] for k in variants}
    keys = {s: np.load(bundle(mode, s) / "bank.npz")["cams"] for s in sites}
    by = []
    times = []
    trace = []
    for block, order in zip(records(mode, "test"), test.clips, strict=True):
        for frame, x, (s, i) in zip(block, matrix(block), order, strict=True):
            target = test.target(s, i)
            known = target >= 0
            by.append(s)
            times.append(frame["ms"])
            rows = frame["h"]
            err = np.array([test.error(s, i, h) for h in rows]).reshape(-1, 2)
            for name in variants:
                if name == "vpr":
                    j = np.argmax([v[1] for v in frame["vpr"]])
                    selected = {
                        "site": sites[j],
                        "xy": keys[sites[j]][frame["vpr"][j][0], :2],
                    }
                    distance, place = test.error(s, i, selected)
                    accept = True
                else:
                    if name == "inliers":
                        weights = np.array(
                            [
                                h["n"] if h["kind"] == "global" and not h["age"] else 0
                                for h in rows
                            ]
                        )
                        threshold = 10
                    else:
                        weights = rank(
                            rows,
                            x,
                            model,
                            "full" if name in ("loose", "strict") else name,
                        )
                        threshold = {"loose": 0.5, "strict": 0.99}.get(name, 0.9)
                    j = int(weights.argmax()) if len(weights) else -1
                    accept = j >= 0 and weights[j] >= threshold
                    selected = rows[j] if j >= 0 else None
                    distance, place = err[j] if j >= 0 else (np.inf, -1)
                    if name == "full":
                        trace.append(
                            [
                                j,
                                float(weights.max(initial=0)),
                                float(distance),
                                target,
                                place,
                            ]
                        )
                ok = known and accept
                result[name].append(
                    [
                        known,
                        accept,
                        ok and distance <= 0.5,
                        ok and place == target,
                        ok and distance > 2,
                        accept and not known,
                        distance,
                        accept and s not in sites,
                        ok and selected["site"] != s,
                    ]
                )
    by = np.array(by)
    dest = ROOT / "eval/local" / mode
    dest.mkdir(exist_ok=True, parents=True)
    records_out = {
        v: {tag: stats(np.array(rows)[by == tag]) for tag in np.unique(by)}
        | {"all": stats(rows)}
        for v, rows in result.items()
    }
    records_out["ate"] = {s: test.map[s][-1] for s in sites}
    records_out["ms"] = np.percentile(times, [50, 90, 99]).tolist()
    np.savez(dest / "trace.npz", **result, trace=trace, site=by)
    (dest / "summary.json").write_text(
        json.dumps(records_out, indent=2, allow_nan=False) + "\n"
    )
    print(mode, records_out["inliers" if dust else "full"]["all"], flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        score(m)
