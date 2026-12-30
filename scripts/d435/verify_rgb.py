"""Доводка гипотезы Fresh общими 2D–3D опорами. Из запроса только признаки RGB."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from base import R, cv, np, out, project, read, save, transform
from windows import root, sites

K = R.copy()
K[:2, 2] += 0.5
K[:2] *= 0.75
K[:2, 2] -= 0.5


def model(s):
    g = dict(np.load(root / s / "aug.npz"))
    P = np.load(root / s / "basis.npy") @ g["X"]
    keys = read(out / s / "keys.json")
    data = {}
    for j in np.flatnonzero(g["L"] == 0):
        assert "query" not in keys[j][0]
        with np.load(root / s / "features" / f"{j}.npz") as f:
            a = f["x3"]
            good = a[:, 2] > 0
            data[j] = (transform(P[j], a[good]), f["xd"][good].astype("f"))
    return P, data


def refine(r, models):
    a = r["answer"]
    if not a:
        return r
    P, data = models[a["map"]]
    c = np.array(a["xyz"])
    rot = np.array(r["rotation"])
    with np.load(root / r["seq"] / "features" / f"{r['i']}.npz") as f:
        x = f["x"]
        d = f["xd"].astype("f")
    if not len(d):
        return r
    # Приближённое поле зрения в базисе карты и реальные общие точки.
    cost = np.linalg.norm(P[:, :3, 3] - c, axis=1) + 1.4 * (1 - P[:, :3, 2] @ rot[2])
    ids = [r["ref"]] + [j for j in cost.argsort() if j != r["ref"] and j in data][:11]
    matches = []
    for j in ids:
        _pts, b = data[j]
        if len(b) < 2:
            continue
        mat = d @ b.T
        y = mat.argmax(1)
        idx = np.arange(len(y))
        best = mat[idx, y].copy()
        back = mat.argmax(0)[y]
        mat[idx, y] = -1
        ok = (idx == back) & (best > 0.69) & (best - mat.max(1) > 0.02)
        matches.extend((j, u, y[u], best[u]) for u in idx[ok])
    if len(matches) < 10:
        return r
    j, u, v, _ = np.array(matches).T
    X = np.stack([data[int(i)][0][int(k)] for i, k in zip(j, v)])
    q = x[u.astype(int)].astype(float)
    b = rot.copy()
    pos = c.copy()
    for limit in [6.0, 4.0, 3.0, 2.5]:
        pc = (X - pos) @ b.T
        e = np.linalg.norm(project(pc, K) - q, axis=1)
        valid = np.flatnonzero((e < limit) & (pc[:, 2] > 0.18))
        valid = valid[np.argsort(e[valid])]
        _, first = np.unique(u[valid], return_index=True)
        keep = valid[first]
        if len(keep) < 9:
            return r
        if limit == 2.5:
            break
        w, t = cv.solvePnPRefineLM(
            X[keep], q[keep], K, None, cv.Rodrigues(b)[0], -b @ pos
        )
        b = cv.Rodrigues(w)[0]
        pos = -b.T @ t.ravel()
        if np.linalg.norm(pos - c) > 0.18 or np.trace(b @ rot.T) < 2.97:
            return r
    area = cv.contourArea(cv.convexHull(q[keep].astype("f"))) / (480 * 360)
    sources = np.unique(j[valid], return_counts=True)
    diverse = sources[0][sources[1] >= 5]
    r["fit"] = {
        "n": len(keep),
        "area": area,
        "stations": len(diverse),
        "delta": np.linalg.norm(c - pos),
        "err": np.median(e[keep]),
    }
    if len(diverse) >= 2 and len(keep) >= 14 and area >= 0.04:
        a["xyz"] = pos
        a["yaw"] = np.arctan2(b[2, 1], b[2, 0])
        r["rotation"] = b
        r["checked"] = True
    return r


def run():
    models = {s: model(s) for s in sites}
    with ThreadPoolExecutor(3) as pool:
        rows = list(
            pool.map(lambda r: refine(r, models), read(root / "rp_all_full.json"))
        )
    save(root / "fit.json", rows)
    strict = deepcopy(rows)
    for r in strict:
        if not r.get("checked"):
            r["answer"] = None
    save(root / "strict.json", strict)


if __name__ == "__main__":
    run()
