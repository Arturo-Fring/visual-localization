"""Оценщик и отдельная калибровка только по открытым проездам."""

import json
import sys
from collections import Counter

import numpy as np
from evaluate import truth
from measure import actual, error
from passive import Geometry, evidence, select
from places_eval import place
from route import Planner
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import expit
from score import label, pair, write
from sequence import WEIGHTS, read, stream
from transfer_score import world


def targets(name, data, meta):
    ids = np.array([r["i"] for r in data["rows"]])
    q = stream(name.split("-")[-1])
    if data["site"] == "office":
        from score import truth as all_poses

        T = all_poses()[0][np.r_[meta["ids"], np.array(meta["extra"]) + 3034]]
        if name in ("new", "hold"):
            ids *= 4
        Q = actual(q, ids)
    elif data["site"] == "global_ref":

        def poses(f):
            return np.array(
                [
                    json.loads(
                        (
                            f.base.parents[1]
                            / "simulation/evaluation"
                            / (p.parent.name + ".json")
                        ).read_text()
                    )["T_world_optical"]
                    for p in f.files
                ]
            )

        T, Q = poses(stream("global_ref")), poses(q)
    elif "sessions" in meta:
        sources = {s: stream(s) for s in set(meta["sessions"])}
        T = np.stack(
            [
                truth(sources[s], [i])[0]
                for s, i in zip(meta["sessions"], meta["ids"], strict=True)
            ]
        )
        Q = truth(q, ids)
    else:
        T, Q = truth(stream("stairs02"), meta["ids"]), truth(q, ids)
    assert np.isfinite(Q).all() and np.isfinite(T).all()
    return T, Q


def fit():
    X, y = [], []
    for name in ("office", "office2"):
        data = read(name)
        T, Q = targets(name, data, read("office-bank"))
        for r, q in zip(data["rows"], Q, strict=True):
            for h in r["h"]:
                X.append(evidence(h))
                y.append(label(np.linalg.inv(q) @ T[h["j"]] @ h["T"])[0])
    out = {}
    for key, n in [("sparse", 5), ("all", 7)]:
        x = np.array(X)[:, :n]
        m, s = x.mean(0), x.std(0)
        A = np.c_[np.ones(len(x)), (x - m) / s]

        def fun(w, A=A):
            z = A @ w
            loss = np.logaddexp(0, z).sum() - z @ y + 0.5 * w[1:] @ w[1:]
            return loss, A.T @ (expit(z) - y) + np.r_[0, w[1:]]

        res = minimize(fun, np.zeros(n + 1), jac=True, method="BFGS")
        assert np.linalg.norm(res.jac) < 1e-4
        w = res.x[1:] / s
        out[key] = np.r_[res.x[0] - m @ w, w, np.zeros(7 - n)].tolist()
    out.update(samples=len(y), positive=int(sum(y)))
    WEIGHTS.write_text(json.dumps(out, indent=2) + "\n")
    print(out)


def summarize(name):
    data = read(name)
    site = data["site"]
    meta = read(site + "-bank")
    T, Q = targets(name, data, meta)
    ref = set(meta["hashes"])
    keep = [
        i
        for i, r in enumerate(data["rows"])
        if r["sha"] not in ref and (name != "studio" or i % 4 == 0)
    ]
    rows = [data["rows"][i] for i in keep]
    P = np.asarray(meta["P"])
    Q = Q[keep]
    inv = np.linalg.inv(Q)
    plan = None
    if site == "office":
        H = world("joint-office")[0]
        plan = Planner(key="joint-office")
        M = np.array([place(plan, q[:2, 3]) for q in np.linalg.inv(H) @ Q])
        W = H @ P
    dist = np.linalg.norm(Q[:, None, :3, 3] - T[:, :3, 3], axis=2)
    near = (dist <= 2) & (Q[:, :3, 2] @ T[:, :3, 2].T >= 2**-0.5)
    stats = {
        "n": len(rows),
        "duplicate": sum(r["sha"] in ref for r in data["rows"]),
        "unique": len({r["sha"] for r in rows}),
        "references": len(T),
        "components": len(set(meta["components"])),
        "bytes": meta["bytes"],
        "build_s": meta["seconds"],
        "direction": near.any(1).sum(),
        "found": sum(near[i, r["top"]].any() for i, r in enumerate(rows)),
        "rss_kib": data["rss"],
    }
    if "sessions" in meta:
        # Время полного повторного запуска включает контроль без связей.
        stats["elapsed_s"] = stats.pop("build_s")
        from evaluate import align

        components = np.asarray(meta["components"])
        use = components == np.argmax(np.bincount(components))
        base = P[use]
        stats["bridges"] = meta.get("bridges", [])
        stats["largest"] = int(use.sum())
        stats["cm"] = np.percentile(
            np.linalg.norm((align(base, T[use]) - T[use])[:, :3, 3], axis=1) * 100,
            [50, 90],
        )
    methods = {}
    ok = {}
    given = {}
    nees = []
    calibration = []
    oracle = []
    for r, A in zip(rows, inv, strict=True):
        good = False
        for h in r["h"]:
            good |= label(A @ T[h["j"]] @ h["T"])[0]
        oracle.append(good)
        if r["h"]:
            h = max(r["h"], key=lambda a: a["logit"])
            E = A @ T[h["j"]] @ h["T"]
            calibration.append([expit(h["logit"]), label(E)[0]])
            D = np.linalg.inv(E)
            delta = np.r_[D[:3, 3], Rotation.from_matrix(D[:3, :3]).as_rotvec()]
            F = np.zeros((6, 6))
            F[np.triu_indices(6)] = h["F"]
            F = F + np.triu(F, 1).T
            nees.append(delta @ F @ delta)
    stats["available"] = sum(oracle)
    if nees:
        prob, truths = np.array(calibration).T
        bins = np.minimum(9, (10 * prob).astype(int))
        stats.update(
            leaders=len(nees),
            brier=np.mean((prob - truths) ** 2),
            ece=sum(abs((prob - truths)[bins == i].sum()) for i in range(10))
            / len(prob),
            inside95=sum(v <= 12.592 for v in nees),
            nees=np.percentile(nees, [50, 90]),
        )
    geometry = Geometry(P, meta["components"])
    for r in rows:
        ordered = sorted(r["h"], key=lambda h: -h["logit"])
        for tag, odds in [("half", 1), ("strict", 9)]:
            r["answers"][tag] = select(geometry, ordered, np.log(odds))[0]
    for key in rows[0]["answers"]:
        hs = [r["answers"][key] for r in rows]
        given[key] = valid = np.array([h is not None for h in hs])

        def errors(cams, hs=hs):
            return np.array(
                [
                    error(a @ cams[h["j"]] @ h["T"]) if h else [np.inf] * 2
                    for h, a in zip(hs, inv, strict=True)
                ]
            )

        local = errors(T)

        def right(e):
            return (e[:, 0] <= 0.5) & (e[:, 1] <= 20)

        E = errors(W) if plan else local
        ok[key] = good = right(E)
        gross = valid & ((E[:, 0] > 2) | (E[:, 1] > 60))
        result = {
            "local": right(local).sum(),
            "ok": good.sum(),
            "gross": gross.sum(),
            "reject": (~valid).sum(),
            "center05": (E[:, 0] <= 0.5).sum(),
            "tight": ((E[:, 0] <= 0.1) & (E[:, 1] <= 5)).sum(),
            "absent": (~np.array(oracle)).sum(),
            "rejected_available": (~valid & oracle).sum(),
            "wrong_available": (valid & ~right(local) & oracle).sum(),
            "gross_frames": np.flatnonzero(gross),
        }
        if key == "original":
            for field in ("absent", "rejected_available", "wrong_available"):
                del result[field]
        if plan:
            pred = np.full(len(hs), -1)
            can = np.zeros(len(hs), bool)
            goal = plan.cc[tuple(plan.g["centers"][170])]
            for i, h in enumerate(hs):
                if h:
                    xy = (P[h["j"]] @ h["T"])[:2, 3]
                    pred[i] = place(plan, xy)
                    ij = plan.cell(xy)
                    can[i] = ij is not None and goal != 0 and plan.cc[ij] == goal
            xy = np.array(
                [(W[h["j"]] @ h["T"])[:2, 3] if h else [np.nan] * 2 for h in hs]
            )
            distance = np.linalg.norm(xy - Q[:, :2, 3], axis=1)
            result.update(
                xy05=(distance <= 0.5).sum(),
                xy2=(distance > 2).sum(),
                eligible=(M >= 0).sum(),
                M=((M >= 0) & (M == pred)).sum(),
                wrong_M=((M >= 0) & (pred >= 0) & (M != pred)).sum(),
                outside=((M < 0) & (pred >= 0)).sum(),
                reachable=can.sum(),
                correct_start=(can & (M >= 0) & (M == pred)).sum(),
                lost_global=(right(local) & ~good).sum(),
            )
        if key == "fresh" and site != "global_ref":
            starts = np.flatnonzero(~good & np.r_[True, good[:-1]])
            wait = [
                np.flatnonzero(good[i:])[0] * (0.5 if name == "studio" else data["dt"])
                for i in starts
                if good[i:].any()
            ]
            result["delays_s"] = wait
            result["censored"] = len(starts) - len(wait)
        methods[key] = result
    pairs = {}
    for left, right in [
        ("pnp", "fresh"),
        ("all", "graph"),
        ("half", "graph"),
        ("graph", "fresh"),
        ("sparse", "all"),
        ("original", "pnp"),
        ("slow", "fresh"),
    ]:
        if left not in ok:
            continue
        a, b = ok[left], ok[right]
        both = given[left] & given[right]
        pairs[left + "_" + right] = {
            "gain": (b & ~a).sum(),
            "loss": (a & ~b).sum(),
            "fixed": (both & b & ~a).sum(),
            "spoiled": (both & a & ~b).sum(),
            "veto": (given[left] & ~given[right]).sum(),
            "interval": pair(a, b)[2:] if len(a) == 450 else None,
        }
    stats.update(
        methods=methods,
        pairs=pairs,
        reasons=Counter(r["trace"]["reason"] for r in rows),
    )
    print(
        name,
        stats["available"],
        stats["direction"],
        [(k, v["ok"], v["gross"], v["reject"], v.get("M")) for k, v in methods.items()],
    )
    return stats


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    elif sys.argv[1] == "score":
        write("sequence", {s: summarize(s) for s in sys.argv[2:]})
