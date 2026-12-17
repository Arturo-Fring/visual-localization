"""Перенос доверия, следы потерь, верхняя граница выбора и проверка BA."""

import json
from collections import Counter

import numpy as np
from acquire import O
from decisions import choose, trained
from measure import actual, error
from paired import banks, winner
from score import OUT, align, label, metrics, pair, truth, write
from sensors import B, Sensor


def secondary():
    t, q = truth()
    raw = json.loads((O / "trials.json").read_text())["rows"]
    bank = banks()["joint"]
    answers = json.loads((O / "full-search.json").read_text())

    def evaluate(rows):
        flags = []
        errors = []
        detail = Counter()
        for k, r in enumerate(rows):
            h = winner(r)
            inv = np.linalg.inv(q[k])
            x = error(inv @ t[h["j"]] @ h["T"]) if h else [np.inf] * 2
            errors.append(x)
            flags.append(x[0] <= 0.5 and x[1] <= 20)
            loc = t[[e["id"] for e in r]]
            dist = np.linalg.norm(q[k, :3, 3] - loc[:, :3, 3], axis=1)
            near = (dist <= 2) & ((loc[:, :3, 2] @ q[k, :3, 2]) >= 2**-0.5)
            good = [
                e["h"] for e in r if e["h"] and label(inv @ t[e["id"]] @ e["h"]["T"])[0]
            ]
            detail.update(
                retrieved=int(near.any()), oracle=int(bool(good)), attempts=len(r)
            )
        return flags, dict(**metrics(np.array(errors)), **detail)

    flags, base = evaluate([x["trials"]["joint"] for x in raw])
    result = {"base": base}
    for name in answers[0]:
        ok, value = evaluate([r[name] for r in answers])
        result[name] = dict(**value, delta=pair(flags, ok))
    live = json.loads((O / "live.json").read_text())
    rows = live.pop("rows")
    stat = {}
    for tag in ("all", "start", "global", "flow", "local"):
        ms = [r["ms"] for r in rows if tag == "all" or r["route"] == tag]
        if ms:
            stat[tag] = [len(ms), np.mean(ms), *np.percentile(ms, [50, 90, 99])]
    errors = []
    seq = []
    failed = []
    continuation = []
    for k, r in enumerate(rows):
        h = r["h"]
        e = error(np.linalg.inv(q[k]) @ t[bank[h["j"]]] @ h["T"]) if h else [np.inf] * 2
        errors.append(e)
        ok = e[0] <= 0.5 and e[1] <= 20
        if k % 30 and r["route"] == "flow" and not ok and not seq[-1]:
            continuation.append(k)
        if not ok and flags[k]:
            failed.append(k)
        seq.append(ok)
    delays = []
    for k in range(len(rows)):
        if not seq[k] and (k % 30 == 0 or seq[k - 1]):
            delays.append(
                next((i - k for i in range(k, (k // 30 + 1) * 30) if seq[i]), None)
            )
    result["live"] = dict(
        **metrics(np.array(errors)),
        **live,
        latency=stat,
        first_ms=rows[0]["ms"],
        loss=failed,
        continuation=continuation,
        delays=delays,
        delta=pair(flags, seq),
    )
    return result


def historical(site):
    name = "office" if site == "office2" else site
    base = json.loads((B / (site + "-decisions.json")).read_text())
    refs = actual(Sensor(name), base["ids"])
    query = Sensor(site, True)
    y = actual(query, query.queries())
    weights = np.array(
        json.loads((OUT.parent / "survey_lab/audit.json").read_text())["fit"]["w"]
    )
    m = np.load(B / name / "map.npz")
    reject = set(
        json.loads((OUT.parent / "joint/stress.json").read_text())["dust"]["excluded"]
        if site == "dust"
        else []
    )
    keep = np.array([i for i in range(len(y)) if i not in reject])
    vis = []
    out = {}
    p = []
    labels = []
    for tag in list(base["rows"][0]["choices"]) + [
        "eligible_graph",
        "eligible_time",
        "oracle",
    ]:
        if tag in ["soft", "hard"] and name not in ("office", "apartment_0"):
            continue
        errs = []
        for i in keep:
            r = base["rows"][i]

            def diff(h, i=i):
                return np.linalg.inv(y[i]) @ refs[h["j"]] @ h["T"]

            if tag.startswith("eligible_"):
                h = choose(r["h"], tag.split("_")[1])
            elif tag == "oracle":
                h = next((v for v in r["h"] if label(diff(v))[0]), None)
            else:
                h = r["choices"][tag]
            errs.append(error(diff(h)) if h else [np.inf] * 2)
            if tag == "pnp" and r["h"]:
                best = max(r["h"], key=lambda v: trained(v, weights))
                p.append(trained(best, weights))
                labels.append(label(diff(best))[0])
        a = np.array(errs)
        ok = (a[:, 0] <= 0.5) & (a[:, 1] <= 20)
        if tag == "pnp":
            vis = ok
        out[tag] = dict(**metrics(a), ids=keep[ok])
    for key, v in out.items():
        ids = v.pop("ids")
        v["rescued"] = np.setdiff1d(ids, keep[vis])
        v["lost"] = np.setdiff1d(keep[vis], ids)
    p = np.asarray(p)
    labels = np.asarray(labels).astype(float)
    cal = []
    for k in range(10):
        b = np.minimum((p * 10).astype(int), 9) == k
        if b.any():
            cal.append([b.sum(), p[b].mean(), labels[b].mean()])
    adj = {}
    if (O / (name + "-ba.npz")).exists():
        data = np.load(O / (name + "-ba.npz"))
        for key in ["repeat", "long", "weak", "edge"]:
            tr = data[key + "_trace"]
            mask = m["component"] == 0
            e = align(data[key][mask], refs[mask]) - refs[mask]
            adj[key] = {
                "ate": np.percentile(np.linalg.norm(e[:, :3, 3], axis=1), [50, 90]),
                "iterations": len(tr),
                "seconds": data[key + "_sec"],
                "loss": tr[[0, -1]],
                "increases": (np.diff(tr[:, 2]) > 0).sum(),
            }
    return {
        "n": len(keep),
        "excluded": sorted(reject),
        "methods": out,
        "ba": adj,
        "calibration": {
            "n": len(p),
            "brier": np.mean((p - labels) ** 2),
            "ece": sum(n * abs(x - y) for n, x, y in cal) / len(p),
            "bins": cal,
        },
    }


if __name__ == "__main__":
    write(
        "history",
        {
            s: historical(s)
            for s in [
                "office",
                "office2",
                "apartment_0",
                "chess",
                "1_xyz",
                "1_room",
                "3_walking_xyz",
                "dust",
            ]
        },
    )
    write("followup", secondary())
