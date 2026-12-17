"""Единый оценщик. Решения должны быть записаны до чтения эталонов."""

import hashlib
import json
import sys
from collections import Counter

import numpy as np
from control import align as planar
from decisions import choose
from evaluate import align
from measure import actual, error, quant
from places_eval import place
from profiles import read
from route import Planner
from scipy.spatial.distance import cdist
from sensors import B, Sensor, write


def label(T):
    d, a = error(T)
    return d <= 0.5 and a <= 20, d > 2 or a > 60


def regional(plan, site, truth):
    r, t, _ = planar("joint", site)
    return [place(plan, (q[:2, 3] - t[:2]) @ r[:2, :2].T) for q in truth]


def pairs(x, y):
    a = np.asarray(x, dtype=int)
    b = np.asarray(y, dtype=int)
    d = b - a
    blocks = [d[i : i + 30].sum() for i in range(0, len(d), 30)]
    draws = np.random.default_rng(42).choice(blocks, (5000, len(blocks))).sum(1)
    return {
        "gain": sum(d > 0),
        "lost": sum(d < 0),
        "interval": np.percentile(draws, [2.5, 97.5]).tolist(),
    }


def evaluate(test):
    site = "office" if test == "office2" else test
    f = Sensor(site)
    q = Sensor(test, True)
    base = json.loads((B / (test + "-decisions.json")).read_text())
    rows = base["rows"]
    assert [r["i"] for r in rows] == q.queries()

    def hashes(x, ids):
        return {hashlib.sha256(x.rgb(i).tobytes()).digest() for i in ids}

    overlap = hashes(f, f.survey()) & hashes(q, q.queries())
    poses = actual(f, f.survey())
    t = actual(f, base["ids"])
    query = actual(q, q.queries())
    dist = cdist(query[:, :3, 3], poses[:, :3, 3])
    nearest = cdist(query[:, :3, 3], t[:, :3, 3]).argmin(1)
    known = dist.min(1) <= 1
    unknown = dist.min(1) > 1.5
    info = {
        "n": len(rows),
        "known": known.sum(),
        "unknown": unknown.sum(),
        "duplicates": len(overlap),
    }
    matrix = {}
    for path in sorted(B.glob(test + "-search-*.json")):
        data = json.loads(path.read_text())
        ref = actual(f, data["ids"])
        dv = cdist(query[:, :3, 3], ref[:, :3, 3])
        scope = dist[:, : len(poses) // 2].min(1) <= 1
        rec = Counter()
        for i, r in enumerate(data["rows"]):
            if known[i]:
                rec["recall_1m"] += int(dv[i, r["attempts"]].min() <= 1)
                rec["nearest"] += int(dv[i].argmin() in r["attempts"])
            h = choose(r["h"])
            if not h:
                continue
            correct, bad = label(np.linalg.inv(query[i]) @ ref[h["j"]] @ h["T"])
            rec["all_ok"] += int(correct)
            rec["answered"] += 1
            if known[i]:
                rec["ok"] += int(correct)
                rec["bad"] += int(bad)
                rec["answered_known"] += 1
            if scope[i]:
                rec["prefix_ok"] += int(correct)
            if unknown[i]:
                rec["unknown"] += 1
        matrix[path.stem.split("-search-")[1]] = dict(
            stations=len(ref),
            coverage=[data["covered"], data["seen"]],
            reasons=data["reasons"],
            mb=round(data["mb"], 3),
            setup=round(data["setup"], 3),
            ms=quant([1000 * x["search"] for x in data["rows"]]),
            retrieve_ms=quant([1000 * x["retrieval"] for x in data["rows"]]),
            **rec,
        )
    info.update(prefix_known=scope.sum(), search=matrix)
    write("budget-" + test, info)
    m = np.load(B / site / "map.npz")
    gt = np.linalg.inv(query)
    world = {
        k: align(m[k], t) for k in ("raw", "poses", "ba") if m["component"].max() == 0
    }
    plan = None
    if site in ("apartment_0", "office"):
        key = "joint-office" if site == "office" else "joint"
        plan = Planner(key=key)
        regions = regional(plan, site, query)
    records = {}
    signals = {}
    cases = []
    for name in rows[0]["choices"]:
        if plan is None and name in ("hard", "soft"):
            continue
        counts = Counter(
            ok=0, gross=0, all_ok=0, answered=0, known_answers=0, unknown=0
        )
        flags = []
        errors = []
        for i, row in enumerate(rows):
            h = row["choices"][name]
            if not h:
                flags.append(0)
                continue
            counts["answered"] += 1
            if unknown[i]:
                counts["unknown"] += 1
            j = h["j"]
            E = gt[i] @ t[j] @ h["T"]
            correct, bad = label(E)
            counts["all_ok"] += int(correct)
            flags.append(int(correct and known[i]))
            if name == "pnp":
                cases.append(
                    {
                        "index": i,
                        "anchor": j,
                        "error": error(E),
                        "gross": bad,
                        "known": bool(known[i]),
                    }
                )
            if not known[i]:
                continue
            counts["known_answers"] += 1
            counts["ok"] += int(correct)
            counts["gross"] += int(bad)
            errors.append(error(E))
            for k, x in world.items():
                ok, far = label(gt[i] @ x[j] @ h["T"])
                counts[k] += int(ok)
                counts[k + "_gross"] += int(far)
        records[name] = dict(**counts, errors=quant(errors))
        signals[name] = flags
    address = {}
    hits = {}
    for name in ("anchor", "nearest", "local", "global_map", "projection"):
        good = []
        p = Counter()
        for i, row in enumerate(rows):
            j = row.get("address", {}).get(name, -1)
            good.append(int(j == nearest[i] and known[i]))
            if not plan:
                continue
            h = row["choices"]["pnp"]
            a = -1
            if name == "projection" and h:
                a = place(plan, plan.xy(h))
            elif j >= 0:
                a = place(plan, plan.poses[j, :2, 3])
            if regions[i] >= 0:
                p["eligible"] += 1
                p["correct"] += int(a == regions[i])
                p["wrong"] += int(a >= 0 and a != regions[i])
            elif a >= 0:
                p["outside"] += 1
        if name != "projection":
            address[name] = sum(good)
            hits[name] = good
        if plan:
            address[name + "_M"] = dict(p)
    result = {k: v for k, v in info.items() if k != "search"}
    result.update(
        scores=records,
        addresses=address,
        paired={k: pairs(signals["pnp"], v) for k, v in signals.items() if k != "pnp"},
        address_delta=pairs(hits["nearest"], hits["local"]),
        challenge_ms=quant([r["challenge_s"] * 1000 for r in rows if r.get("address")]),
    )
    result["surface_ms"] = quant(
        [r["surface_s"] * 1000 for r in rows if r.get("address") and "surface_s" in r]
    )
    trials = [h for r in rows for h in r["h"] if "expected" in h]
    result["evidence"] = {
        "trials": len(trials),
        "new": sum(len(h["additional"]) for h in trials),
        "refined": sum(h["refined"] is not None for h in trials),
        "physical": Counter(h["physical"] for h in trials),
    }
    if plan:
        result["physical"] = {k: read(key, k)[1]["stats"] for k in ("base", "wide")}
        valid = np.array(
            [
                i
                for i in range(len(plan.g["centers"]))
                if plan.cc[tuple(plan.g["centers"][i])]
            ]
        )
        result["route"] = None
        for i, r in enumerate(rows):
            h = r["choices"]["pnp"]
            if not h:
                continue
            xy = plan.xy(h)
            cell = plan.cell(xy)
            if cell is None or not plan.cc[cell]:
                continue
            opts = [
                j
                for j in valid
                if plan.cc[tuple(plan.g["centers"][j])] == plan.cc[cell]
            ]
            if not opts:
                continue
            goal = int(
                max(opts, key=lambda j: np.linalg.norm(plan.g["centers"][j] - cell))
            )
            status, path = plan.plan(h, goal)
            if status == "ok":
                assert all(plan.g["mask"][tuple(x)] for x in path)
                result["route"] = {
                    "query": i,
                    "start": place(plan, xy),
                    "truth": regions[i],
                    "target": goal,
                    "meters": 0.05 * (len(path) - 1),
                }
                break
    (B / (test + "-cases.json")).write_text(json.dumps(cases))
    write("scores-" + test, result)
    print(
        test, result["known"], address, records["pnp"], result.get("route"), flush=True
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        evaluate(s)
