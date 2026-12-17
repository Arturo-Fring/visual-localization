"""Вскрытие независимого Office. Все решения получены до чтения eval."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from acquire import O
from evaluate import align
from measure import actual, error
from paired import B, attempt, banks, features, ref, sensors, winner
from places_eval import place
from route import Planner
from scores import choose, label, regional

OUT = Path("docs/lab_evidence/regression")


def write(key, value):
    raw = json.dumps(
        value,
        default=lambda v: v.tolist(),
        ensure_ascii=False,
        allow_nan=False,
        indent=1,
    )
    (OUT / (key + ".json")).write_text(raw + "\n")


def pair(a, b):
    d = np.array(b, int) - np.array(a, int)
    block = d.reshape(-1, 30).sum(1)
    samples = np.random.default_rng(42).choice(block, (2000, 15)).sum(1)
    return [
        int((d > 0).sum()),
        int((d < 0).sum()),
        *np.percentile(samples, [2.5, 97.5]),
    ]


def truth():
    f, extra, q = sensors()
    q.site = "office2"
    t = actual(f, np.arange(3034))
    # Одинаковая конвенция optical для дополнительных опор.
    from evaluate import truth as convert

    extra.base = O
    e = convert(extra, np.arange(len(extra.files)))
    return np.concatenate([t, e]), actual(q, np.arange(450))


def metrics(a):
    mask = np.isfinite(a[:, 0])
    d, r = a.T
    ok = (d <= 0.5) & (r <= 20)
    bad = mask & ((d > 2) | (r > 60))
    return {
        "ok": ok.sum(),
        "gross": bad.sum(),
        "reject": (~mask).sum(),
        "tight": ((d <= 0.1) & (r <= 5)).sum(),
        "loose": ((d <= 1) & (r <= 30)).sum(),
        "median": np.median(a[mask], axis=0),
        "precision": ok.sum() / max(1, mask.sum()),
        "all": ok.mean(),
        "position": (d <= 0.5).sum(),
        "angle": (r <= 20).sum(),
    }


def evaluate():
    data = json.loads((O / "trials.json").read_text())
    rows = data["rows"]
    assert [r["i"] for r in rows] == list(range(450))
    t, q = truth()
    f, ex, rgb = sensors()
    group = banks()
    node = {i: j for j, i in enumerate(group["joint"])}

    # Сравниваем декодированные пиксели, даже при разных параметрах сжатия.
    def pixels(stream):
        return {
            hashlib.sha256(stream.rgb(i).tobytes()).digest()
            for i in range(len(stream.files))
        }

    overlap = len(pixels(rgb) & (pixels(f) | pixels(ex)))
    assert not overlap
    gt = t[group["joint"]]
    planner = Planner(key="joint-office")
    M = regional(planner, "office", q)
    pgo = np.load(B / "office/map.npz")
    rec = {k: align(pgo[k], gt) for k in ["raw", "poses", "plain", "ba"]}
    ba = np.load(O / "office-ba.npz")
    rec.update({k: align(ba[k], gt) for k in ["long", "weak", "edge"]})
    d = np.linalg.norm(q[:, None, :3, 3] - t[:, :3, 3], axis=2)
    a = np.degrees(np.arccos(np.clip(q[:, :3, 2] @ t[:, :3, 2].T, -1, 1)))
    inv = np.linalg.inv(q)
    near = (d <= 2) & (a <= 45)
    direction = a[np.arange(450), group["joint"][d[:, group["joint"]].argmin(1)]]
    g = np.load(O / "groups.npz")
    costs = {k: float(g[k]) for k in ["first_sec", "both_sec", "reverse_sec"]}
    outputs = {}
    cases = [
        {"i": k, "angle": direction[k], "M": M[k], "world": q[k, :3, 3], "methods": {}}
        for k in range(450)
    ]
    signals = {}
    for row in rows:
        x = row["trials"]
        x.update(
            top1=x["joint"][:1],
            top4=x["joint"][:4],
            union=x["joint"] + x["root"],
            reserve=x["joint"] if winner(x["joint"]) else x["joint"] + x["root"],
            heavy=x["common"] if winner(x["common"]) else x["common"] + x["salad"],
        )
    for name in rows[0]["trials"]:
        ids = group.get(
            name, group["common" if name in ("heavy", "salad") else "joint"]
        )
        survey = np.arange(1517)
        if name in ("both", "balanced"):
            survey = np.arange(3034)
        if name == "prefix":
            survey = np.arange(int(g["prefix"]))
        if name in ("pano", "target", "uniform"):
            survey = np.union1d(survey, ids)
        cnt = Counter()
        errors = []
        costs_ms = []
        confidence = []
        flags = []
        for k, row in enumerate(rows):
            batch = row["trials"][name]
            indices = [e["id"] for e in batch]
            hs = [e["h"] for e in batch if e["h"]]
            h = winner(batch)

            def delta(h, k=k):
                return inv[k] @ t[h["j"]] @ h["T"]

            good = [h for h in hs if label(delta(h))[0]]
            ok = bool(h and label(delta(h))[0])
            flags.append(ok)
            err = error(delta(h)) if h else [np.inf, np.inf]
            errors.append(err)
            confidence.append(h["score"] if h else 0)
            costs_ms.append(sum(e["ms"] for e in batch))
            bank = near[k, ids].any()
            found = near[k, indices].any()
            matches = max(e["n"] for e in batch)
            cnt.update(
                bank=int(bank),
                retrieved=int(found),
                top1=int(near[k, indices[0]]),
                has7=int(matches >= 7),
                pnp=int(bool(hs)),
                ideal_rank=int(bool(good)),
                used=len(batch),
                space=int(d[k, ids].min() <= 2),
            )
            if ok:
                why = "ok"
            elif good:
                why = "ranking" if choose(good) else "gate"
            elif d[k, survey].min() > 2:
                why = "unseen"
            elif not near[k, survey].any():
                why = "direction"
            elif not bank:
                why = "bank"
            elif not found:
                why = "retrieval"
            elif matches < 7:
                why = "matches"
            elif not hs:
                why = "fit"
            else:
                why = "wrong_pose"
            cnt["stage_" + why] += 1
            if h:
                T = t[h["j"]] @ h["T"]
                hit = (
                    np.linalg.norm(gt[:, :3, 3] - T[:3, 3], axis=1).argmin()
                    == d[k, group["joint"]].argmin()
                )
                square = np.array_equal(
                    np.floor(T[:2, 3] / 3), np.floor(q[k, :2, 3] / 3)
                )
                cnt.update(
                    S=int(hit),
                    zone=int(square),
                    ok_wrong_S=int(ok and not hit),
                    ok_wrong_zone=int(ok and not square),
                )
            entry = {
                "ok": ok,
                "reason": why,
                "id": h["j"] if h else None,
                "error": err if h else None,
                "correct": [v["j"] for v in good],
                "top": indices,
                "matches": matches,
                "ms": costs_ms[-1],
            }
            if name == "joint" and h:
                j = node[h["j"]]
                entry["predM"] = place(planner, planner.xy({"j": j, "T": h["T"]}))
                cnt["M"] += int(M[k] >= 0 and entry["predM"] == M[k])
                cnt["ok_wrong_M"] += int(ok and M[k] >= 0 and entry["predM"] != M[k])
            cases[k]["methods"][name] = entry
        signals[name] = flags
        a1 = np.array(errors)
        risk = {}
        for cut in [9, 12, 16, 24, 40, 80]:
            keep = np.asarray(confidence) >= cut
            risk[cut] = [
                keep.sum(),
                sum(keep & np.array(flags)),
                sum(keep & ((a1[:, 0] > 2) | (a1[:, 1] > 60))),
            ]
        outputs[name] = dict(
            **cnt,
            **metrics(a1),
            opposite=sum((direction > 90) & flags),
            same=sum((direction <= 45) & flags),
            verify_ms=[np.mean(costs_ms), *np.percentile(costs_ms, [50, 90, 99])],
            risk=risk,
            views=len(ids),
        )
    world = {}
    for tag, T in rec.items():
        e = []
        states = []
        for k, row in enumerate(rows):
            h = winner(row["trials"]["joint"])
            if h:
                j = node[h["j"]]
                predicted = T[j] @ h["T"]
                diff = inv[k] @ predicted
                states.append(label(diff)[0])
                e.append(error(diff))
                cases[k].setdefault("world_errors", {})[tag] = e[-1]
            else:
                e.append([np.inf, np.inf])
                states.append(False)
        world[tag] = dict(
            **metrics(np.array(e)),
            delta=pair(signals["joint"], states),
            ate=np.percentile(
                np.linalg.norm(T[:, :3, 3] - gt[:, :3, 3], axis=1), [50, 90]
            ),
        )
    # Oracle: дополнительная попытка по одному геометрически близкому ракурсу.
    oracle = Counter()
    for k, c in enumerate(cases):
        j = group["joint"][np.argmin((d[k] + a[k] / 45)[group["joint"]])]
        p, desc, _ = features(rgb, k, "xfeat")
        e = attempt(ref(f, ex, j), p, desc, rgb.K, "xfeat")
        h = winner([e])
        good = bool(h and label(inv[k] @ t[j] @ h["T"])[0])
        c["oracle"] = [int(j), good]
        if good:
            oracle[c["methods"]["joint"]["reason"]] += 1
    delta = {
        a + "-" + b: pair(signals[a], signals[b])
        for a, b in [("joint", k) for k in outputs]
        + [
            ("common", "salad"),
            ("common", "heavy"),
            ("thin", "balanced"),
            ("uniform", "target"),
            ("prefix", "target"),
        ]
    }
    (O / "cases.json").write_text(
        json.dumps(cases, default=lambda v: v.tolist(), allow_nan=False)
    )
    sal = np.load(O / "salad.npz")
    write(
        "office",
        {
            "overlap": overlap,
            "n": len(rows),
            "same": sum(direction <= 45),
            "opposite": sum(direction > 90),
            "M": sum(v >= 0 for v in M),
            "costs": costs,
            "info": data["info"],
            "gpu_ms": np.percentile(sal["seconds"] * 1000, [50, 90, 99]),
            "gpu_bytes": sal["vram"],
            "oracle": oracle,
            "metrics": outputs,
            "world": world,
            "delta": delta,
        },
    )


if __name__ == "__main__":
    evaluate()
