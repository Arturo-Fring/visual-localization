"""Конкуренция RGB-гипотез. Нет истинных поз, времён или измерений глубины запроса."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from infer import Policy
from localize import verify
from route import Planner
from scipy.spatial import cKDTree
from scipy.special import expit
from sensors import B, Sensor, bank, folder
from vision import angle, features, match, move, solve


def eligible(h):
    return h["n"] >= 9 and h["area"] >= 0.025 and h["score"] >= 9


def choose(hs, key="score"):
    return max((h for h in hs if eligible(h)), key=lambda h: h[key], default=None)


def trained(h, w):
    x = [
        1,
        np.log(h["n"]),
        h["err"],
        np.sqrt(h["area"]),
        h["n"] / h["total"],
        h["sim"],
        np.log1p(len(h["support"])),
    ]
    return float(expit(np.dot(x, w)))


def projection(planner, h, *, surface=None):
    T = planner.poses[h["j"]] @ h["T"]
    ij = planner.cell(T[:2, 3])
    if ij is None:
        return "unknown"
    from robot_profiles import height_status

    if surface is None:
        status = height_status(T[2, 3], 0, True)  # Контроль 096f1e0.
    else:
        status = height_status(T[2, 3], surface["floor"][ij], surface["known"][ij])
    if status != "ok":
        return status
    if planner.cc[ij]:
        return "free"
    code = planner.reasons[ij]
    return "obstacle" if code == 4 else ("unknown" if code == 1 else "clearance")


def neighborhood(graph, j):
    return sorted(graph.links[j], key=lambda k: -graph.links[j][k]["inliers"])


def challenge(h, graph, refs, p, d, K):
    # Запрашиваем ожидаемые ориентиры за пределами исходного PnP.
    j = h["j"]
    T = np.asarray(h["T"])
    base = refs[j][4]
    a, b = np.array(h["matches"]).T
    used = set(b)
    proposed = []
    seen = set()
    against = set()
    expected = set()
    for i in neighborhood(graph, j)[:3]:
        x = move(refs[i][4], graph.transform[j, i])
        q = move(x, np.linalg.inv(T)) @ K.T
        uv = q[:, :2] / q[:, 2:].clip(0.01)
        mask = (q[:, 2] > 0.25) & (uv >= 0).all(1) & (uv < [480, 360]).all(1)
        # Одна передняя точка на ячейку 8x8, только частичный контроль окклюзий.
        cell = (uv[:, 1] // 8) * 60 + uv[:, 0] // 8
        order = np.argsort(q[:, 2])
        order = order[mask[order]]
        ids = order[np.unique(cell[order], return_index=True)[1]]
        tracks = np.round(x / 0.06).astype(int)
        expected.update(map(tuple, tracks[ids]))
        u, v = match(refs[i][3][ids], d).T
        u = ids[u]
        delta = np.linalg.norm(uv[u] - p[v], axis=1)
        score = (refs[i][3][u] * d[v]).sum(1)
        for k, r, s, e in zip(u, v, score, delta):
            if r in used or s < 0.72:
                continue
            if e <= 6:
                proposed.append((float(s), int(r), i, int(k), x[k], tuple(tracks[k])))
            elif s > 0.85 and e > 24:
                against.add(int(r))
    fresh = []
    tree = cKDTree(base[a])
    for s, r, i, k, x, v in sorted(proposed, key=lambda t: -t[0]):
        if r in used or v in seen or tree.query(x)[0] < 0.04:
            continue
        fresh.append((r, i, k, x))
        used.add(r)
        seen.add(v)
    # Не умножаем голоса станций. Один запрос и одна ячейка мира дают не более одного совпадения.
    v = np.array([r for r, *_ in fresh], int)
    refined = None
    if len(v) >= 4:
        ans = solve(np.vstack([base[a], *[r[-1] for r in fresh]]), p[np.r_[b, v]], K)
        if ans:
            R, keep, e = ans
            D = np.linalg.inv(T) @ R
            if angle(D) < 6 and np.linalg.norm(D[:3, 3]) < 0.15 and len(keep) > len(b):
                refined = R.tolist()

    def tiles(ids):
        return len(set(map(tuple, np.floor(p[list(ids)] / [80, 90]))))

    extra = tiles(used) - tiles(b)
    dissent = tiles(against - used)
    # Логарифм отношения правдоподобий по занятым областям, условная модель.
    extra_log = extra * np.log(0.6 / 0.2) + dissent * np.log(0.4 / 0.8)
    return {
        "expected": len(expected),
        "extra": extra,
        "conflicts": dissent,
        "additional": [[r, i, k] for r, i, k, _ in fresh],
        "refined": refined,
        "log_support": float(extra_log),
    }


def compact(h):
    if h is None:
        return None
    return {"j": h["j"], "T": h["T"]}


def infer(test):
    site = "office" if test == "office2" else test
    q = Sensor(test, True)
    f = Sensor(site)
    base = json.loads((B / (test + "-search-base.json")).read_text())
    old = Policy(folder(site))
    g = Policy(B / site)
    assert np.array_equal(base["ids"], g.map["ids"])
    refs = bank(f, base["ids"])
    pairs = [(j, False) for j in range(len(refs))]
    w = np.array(
        json.loads(Path("docs/lab_evidence/survey_lab/audit.json").read_text())["fit"][
            "w"
        ]
    )
    planner = None
    if site in ("office", "apartment_0"):
        from profiles import read

        key = "joint-office" if site == "office" else "joint"
        planner = Planner(key=key)
        planner.reasons = np.load(read(key, "base")[0] / "automatic.npz")["reason"]
    start = time.perf_counter()
    for row in base["rows"]:
        hs = row["h"]
        initial = old.predict(row, pairs)
        trained_h = max(hs, key=lambda h: trained(h, w), default=None)
        if trained_h and trained(trained_h, w) < 0.90:
            trained_h = None
        choices = {
            "stream": initial.get("stream"),
            "old": initial.get("isolated"),
            "trained": trained_h,
            "pnp": choose(hs),
        }
        p, d, _ = features(q, row["i"], "xfeat")
        tick = time.perf_counter()
        first = [h for h in hs if h["rank"] < 3]
        extra = []
        ids = row["attempts"][:3]
        lead = max(first, key=lambda h: h["score"], default=None)
        targets = (neighborhood(g, lead["j"]) if lead else []) + row["attempts"][3:]
        for j in targets:
            if len(ids) >= 8:
                break
            if j in ids:
                continue
            ids.append(j)
            if j in row["attempts"]:
                h = next((x for x in hs if x["j"] == j), None)
            else:
                h = verify(refs[j], p, d, q.K, len(ids) - 1, -1)
            if h:
                extra.append(h)
        choices.update(short=choose(first), expand=choose(first + extra))
        row["expanded"] = ids
        row["expand_s"] = time.perf_counter() - tick
        tick = time.perf_counter()
        challengers = sorted((h for h in hs if eligible(h)), key=lambda h: -h["score"])[
            :3
        ]
        for h in challengers:
            h.update(challenge(h, g, refs, p, d, q.K))
            h["evidence"] = np.log(h["score"]) + h["log_support"]
            h["physical"] = projection(planner, h) if planner else "unknown"
            h["soft"] = np.log(h["score"]) - np.log(3) * int(
                h["physical"] in ("height", "obstacle")
            )
        row["challenge_s"] = time.perf_counter() - tick
        best = choose(challengers, "evidence")
        soft = choose(challengers, "soft")
        h = choices["pnp"]
        choices.update(
            evidence=best,
            refine=(
                {**best, "T": best["refined"]} if best and best["refined"] else best
            ),
            soft=soft,
            hard=h if h and h["physical"] == "free" else None,
            abstain=best if best and best["evidence"] >= np.log(9) else None,
        )
        if h:
            near = g.neighbors(h["j"])
            x = np.array(h["T"])[:3, 3]
            same = np.flatnonzero(g.component == g.component[h["j"]])
            P = g.map["raw"]
            world = move(x, P[h["j"]])
            row["address"] = {
                "anchor": h["j"],
                "nearest": min(
                    [v for v in hs if eligible(v)],
                    key=lambda a: np.linalg.norm(np.array(a["T"])[:3, 3]),
                )["j"],
                "local": min(near, key=lambda j: np.linalg.norm(x - near[j][:3, 3])),
                "global_map": int(
                    same[np.argmin(np.linalg.norm(P[same, :3, 3] - world, axis=1))]
                ),
            }
        row["choices"] = {k: compact(v) for k, v in choices.items()}
    (B / (test + "-decisions.json")).write_text(json.dumps(base, allow_nan=False))
    print(test, len(base["rows"]), round(time.perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        infer(s)
