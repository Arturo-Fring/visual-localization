"""Дополнительные проверки после раскрытия основных серий. Рекомендации не переобучаются."""

import hashlib
import json

import numpy as np
from build import register
from decisions import choose
from evaluate import align
from infer import Policy
from measure import actual, error, quant, values
from reconstruct import tree
from scores import label
from sensors import B, Sensor, bank, folder, write
from vision import angle


def clean():
    f = Sensor("dust")
    q = Sensor("dust", True)

    def digest(x, i):
        return hashlib.sha256(x.rgb(i).tobytes()).hexdigest()

    reference = {digest(f, i) for i in f.survey()}
    selected = [i for i in q.queries() if digest(q, i) not in reference]
    gt = actual(q, q.queries())
    records = {}
    for file in sorted(B.glob("dust-search-*.json")):
        data = json.loads(file.read_text())
        ref = actual(f, data["ids"])
        err = []
        for i in selected:
            h = choose(data["rows"][i]["h"])
            if h:
                err.append(error(np.linalg.inv(gt[i]) @ ref[h["j"]] @ h["T"]))
        records[file.stem[12:]] = values(err)
    return {
        "excluded": sorted(set(q.queries()) - set(selected)),
        "n": len(selected),
        "search": records,
    }


def dynamic(site):
    # Возврат коротких связей при согласии с независимой третьей камерой.
    old = Policy(folder(site))
    g = Policy(B / site)
    new = g.links.copy()
    added = []
    for i, j, h in old.links.edges(data=True):
        if h["loop"] or g.links.has_edge(i, j):
            continue
        for k in sorted(set(old.links[i]) & set(old.links[j])):
            if old.links[i][k]["loop"] or old.links[j][k]["loop"]:
                continue
            D = old.transform[j, i] @ old.transform[i, k] @ old.transform[k, j]
            if angle(D) < 4 and np.linalg.norm(D[:3, 3]) < 0.12:
                new.add_edge(i, j, T=old.transform[i, j], kind="sparse")
                added.append((i, j))
                break
    P, c, _ = tree(new)
    t = actual(Sensor(site), g.map["ids"])
    ok = c == 0
    return {
        "added": values(
            [error(np.linalg.inv(t[j]) @ t[i] @ old.transform[i, j]) for i, j in added]
        ),
        "components": int(c.max() + 1),
        "largest": sum(ok),
        "ate": quant(np.linalg.norm((align(P[ok], t[ok]) - t[ok])[:, :3, 3], axis=1)),
    }


def sensitivity(site):
    f = Sensor(site)
    frames = f.survey()
    refs = bank(f, frames)
    cache = {}

    def pair(i, j):
        if (i, j) not in cache:
            left, right = [(refs[k][4], refs[k][3]) for k in (i, j)]
            cache[i, j] = register(left, right, f.K)
        return cache[i, j]

    rows = {}
    for d, a, n in (
        (0.32, 14, 22),
        (0.16, 14, 22),
        (0.64, 14, 22),
        (0.32, 7, 22),
        (0.32, 28, 22),
        (0.32, 14, 12),
        (0.32, 14, 44),
    ):
        sel = [0]
        reserve = None
        bridges = 0
        breaks = 0
        for j in range(1, len(frames)):
            h = pair(sel[-1], j)
            if h is None and reserve is not None:
                h = pair(reserve, j)
                if h:
                    sel.append(reserve)
                    bridges += 1
            if h and np.linalg.norm(h[0][:3, 3]) < d and angle(h[0]) < a and h[1] >= n:
                reserve = j
                continue
            breaks += int(h is None)
            reserve = None
            sel.append(j)
        rows[f"{d}/{a}/{n}"] = {"kept": len(sel), "bridges": bridges, "breaks": breaks}
    return rows


def propagation(site):
    # Сравнение ожидаемой и действительной ошибки, без подбора поправки на GT.
    g = Policy(B / site)
    t = actual(Sensor(site), g.map["ids"])
    out = {}
    for length in (1, 3, 8):
        scores = []
        from rigid import adj

        for i in range(len(t) - length):
            P = np.eye(4)
            C = np.zeros((6, 6))
            for j in range(i, i + length):
                if not g.links.has_edge(j, j + 1):
                    break
                e = g.links[j][j + 1]
                A = adj(P)
                C += A @ e["cov"] @ A.T
                P = P @ e["T"]
            else:
                E = np.linalg.inv(t[i]) @ t[i + length] @ np.linalg.inv(P)
                from scipy.spatial.transform import Rotation

                r = np.r_[E[:3, 3], Rotation.from_matrix(E[:3, :3]).as_rotvec()]
                scores.append(float(r @ np.linalg.solve(C, r)))
        out[str(length)] = {
            "n": len(scores),
            "median_p90": quant(scores),
            "inside95": sum(e <= 12.592 for e in scores),
        }
    return out


def shift(site):
    f = Sensor(site)
    q = Sensor(site, True)
    rows = json.loads((B / (site + "-decisions.json")).read_text())
    t = actual(f, rows["ids"])
    query = actual(q, q.queries())
    poses = np.load(B / site / "map.npz")["raw"]
    out = {}
    for step in (0, 0.25, 0.5, 1.0):
        x = poses.copy()
        x[len(x) // 2 :, :3, 3] += step * np.array([1.0, 0.0, 0.0])
        aligned = align(x, t)
        ok = local = addr = 0
        for y, r in zip(query, rows["rows"]):
            h = r["choices"]["pnp"]
            if not h:
                continue
            j = h["j"]
            point = x[j] @ h["T"]
            addr += int(
                np.linalg.norm(x[:, :3, 3] - point[:3, 3], axis=1).argmin()
                == np.linalg.norm(t[:, :3, 3] - y[:3, 3], axis=1).argmin()
            )
            local += int(label(np.linalg.inv(y) @ t[j] @ h["T"])[0])
            ok += int(label(np.linalg.inv(y) @ aligned[j] @ h["T"])[0])
        out[str(step)] = {
            "local": local,
            "global_ok": ok,
            "station": addr,
            "n": len(query),
        }
    return out


if __name__ == "__main__":
    write(
        "stress",
        {
            "dust": clean(),
            "sensitivity": {s: sensitivity(s) for s in ("apartment_0", "chess")},
            "third_view": {s: dynamic(s) for s in ("office", "3_walking_xyz", "dust")},
            "shift": {s: shift(s) for s in ("apartment_0", "office")},
            "calibration": {
                s: propagation(s) for s in ("apartment_0", "office", "1_room", "chess")
            },
        },
    )
