"""Проверка проекции, плотных невязок вне разреженных точек и окон RGB."""

from functools import lru_cache

from base import (
    D,
    E,
    csvfile,
    groups,
    lift,
    load,
    np,
    out,
    project,
    read,
    transform,
)


@lru_cache(maxsize=24)
def depth(n, i):
    with load(n, i) as f:
        return f["depth"].astype("f") * 0.001


def cloud(d, step=8):
    y, x = np.mgrid[0:480:step, 0:640:step]
    z = d[y, x]
    ok = (z > 0.16) & (z < 4)
    return lift(np.stack([x, y], 2)[ok], z[ok])


def score(d, e, T):
    p = transform(T, cloud(d))
    p = p[p[:, 2] > 0.16]
    x, y = np.rint(project(p, D)).astype(int).T
    ok = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
    z = e[y[ok], x[ok]]
    sel = (z > 0.16) & (z < 4)
    er = abs(p[ok, 2][sel] - z[sel])
    return (len(er), np.median(er), np.mean(er < 0.05)) if len(er) else (0, None, None)


def check():
    rows = []
    for a in read(out / "inventory.json"):
        if not a["good"]:
            continue
        n = a["name"]
        res = []
        for i in np.linspace(0, a["good"] - 1, 6).astype(int):
            with load(n, i) as f:
                im = f["rgb_original"]
                aligned = f["rgb"]
                d = f["depth"] * 0.001
            v, u = np.mgrid[0:480:6, 0:640:6]
            m = (d[v, u] > 0.16) & (d[v, u] < 5)
            v, u = v[m], u[m]
            xyz = lift(np.stack([u, v], 1), d[v, u])
            col = aligned[v, u]
            x, y = np.rint(project(transform(E, xyz))).astype(int).T
            ok = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
            if ok.sum() > 0:
                res.append(np.mean((col[ok] == im[y[ok], x[ok]]).all(1)))
        rows.append({"name": n, "exact": np.median(res)})
    csvfile(out / "projection.csv", rows)


def run(site):
    p = out / site
    keys = read(p / "keys.json")
    g = dict(np.load(p / "graph.npz"))
    if site.startswith("lab"):
        vals = {"tree": g["init"], "graph": g["X"], "ba": np.load(p / "ba.npy")}
        rows = []
        for k, (i, j) in enumerate(g["pairs"]):
            if not (g["mask"][k] and g["L"][i] == 0 and g["kinds"][k] == "cross"):
                continue
            for name, P in vals.items():
                count, err, within = score(
                    depth(*keys[i]), depth(*keys[j]), np.linalg.inv(P[j] @ E) @ P[i] @ E
                )
                rows.append(
                    {
                        "i": i,
                        "j": j,
                        "method": name,
                        "pixels": count,
                        "med": err,
                        "within": within,
                    }
                )
        csvfile(p / "cross.csv", rows)
        for name in vals:
            print(
                site,
                name,
                np.median(
                    [
                        [r["pixels"], r["med"], r["within"]]
                        for r in rows
                        if r["method"] == name and r["pixels"] > 100
                    ],
                    0,
                ),
            )
    rows = []
    for path in sorted(p.glob("pix*.npz")):
        a = dict(np.load(path))
        T = a["T"].astype(float)
        n = str(a["name"])
        ids = a["ids"]
        ratio = []
        for i, z in zip(ids, a["z"]):
            q = transform(E, cloud(depth(n, i)))
            x, y = np.floor((project(q) + 0.5) * 0.525).astype(int).T
            ok = (x >= 0) & (x < 336) & (y >= 0) & (y < 252)
            ratio.extend(q[ok, 2] / np.maximum(0.05, z[y[ok], x[ok]]))
        sc = np.median(ratio)
        for method, s in [("raw", 1.0), ("scaled", sc)]:
            P = T.copy()
            P[:, :3, 3] *= s
            for k in range(5):
                ct, err, w = score(
                    depth(n, ids[k]),
                    depth(n, ids[k + 4]),
                    np.linalg.inv(P[k + 4] @ E) @ P[k] @ E,
                )
                rows.append(
                    {
                        "window": path.stem,
                        "i": ids[k],
                        "j": ids[k + 4],
                        "method": method,
                        "scale": s,
                        "pixels": ct,
                        "med": err,
                        "within": w,
                    }
                )
    csvfile(p / "pix.csv", rows)
    for method in ["raw", "scaled"]:
        print(
            site,
            method,
            np.median(
                [
                    [r["scale"], r["med"], r["within"]]
                    for r in rows
                    if r["method"] == method and r["pixels"] > 100
                ],
                0,
            ),
        )


if __name__ == "__main__":
    check()
    for site in groups:
        run(site)
