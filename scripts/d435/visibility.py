"""Проверка видимости D4 соседями того же прохода и контроль по второму проходу."""

import sys

from base import D, E, csv, csvfile, cv, lift, np, out, project, read, transform
from metrics import depth, score
from windows import root, sites


def clean(d):
    z = cv.medianBlur(d, 3)
    ok = (
        (d > 0.2)
        & (d < 4)
        & (abs(z - d) < 0.015 + 0.009 * z * z)
        & (cv.dilate(z, None) - cv.erode(z, None) < 0.04 + 0.018 * z * z)
    )
    return np.where(ok, z, 0)


def visibility(d, neighbors):
    y, x = np.nonzero(d[::2, ::2])
    y *= 2
    x *= 2
    a = lift(np.stack([x, y], 1), d[y, x], D)
    agree, front, behind = np.zeros((3, len(a)), np.uint8)
    for e, T in neighbors:
        p = transform(T, a)
        u, v = np.rint(project(p, D)).astype(int).T
        valid = (p[:, 2] > 0.18) & (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
        z = e[v.clip(0, 479), u.clip(0, 639)]
        valid &= (z > 0.2) & (z < 4)
        err = p[:, 2] - z
        tol = 0.025 + 0.012 * z * z
        agree += valid & (abs(err) < tol)
        front += valid & (err < -tol)
        behind += valid & (err > tol)

    def expand(m):
        mat = np.zeros((240, 320), "u1")
        mat[y // 2, x // 2] = m
        return cv.resize(mat, (640, 480), interpolation=cv.INTER_NEAREST).astype(bool)

    return expand((agree >= 1) & (front < 2)), expand(front >= 2), expand(behind >= 2)


def run(site):
    p = root / site
    keys = read(out / site / "keys.json")
    g = dict(np.load(p / "aug.npz"))
    P = g["X"] @ E
    folder = p / "masks"
    folder.mkdir(exist_ok=True)
    checks = {int(r["j"]): [] for r in csv.DictReader((p / "indirect.csv").open())}
    for r in csv.DictReader((p / "indirect.csv").open()):
        checks[int(r["j"])].append(int(r["i"]))
    rows = []
    stats = []
    for j in np.flatnonzero(g["L"] == 0):
        n, i = keys[j]
        assert "query" not in n
        d = depth(n, i)
        z = clean(d)
        v = [
            (depth(*keys[k]), np.linalg.inv(P[k]) @ P[j])
            for k in range(max(j - 2, 0), min(len(P), j + 3))
            if k != j and keys[k][0] == n and not g["L"][k]
        ]
        keep, front, behind = visibility(z, v)
        np.save(folder / f"{j}.npy", np.packbits([keep, front, behind], axis=2))
        raw = (d > 0.2) & (d < 4)
        edge = z > 0
        stats.append(
            [x.mean() for x in [raw, edge, keep & edge, front & edge, behind & edge]]
        )
        for k in checks.get(j, []):
            r = {"src": j, "dst": k}
            for method, h in [
                ("raw", d),
                ("edge", z),
                ("stable", z * keep),
                ("conflict", z * front),
            ]:
                N, med, w = score(h, depth(*keys[k]), np.linalg.inv(P[k]) @ P[j])
                r[method + "N"] = N
                r[method] = med
                r[method + "W"] = w
            rows.append(r)
    csvfile(p / "visibility.csv", rows)
    print(site, "coverage", np.mean(stats, 0))
    for m in ["raw", "edge", "stable", "conflict"]:
        a = [
            r
            for r in rows
            if min(r[k + "N"] for k in ["raw", "edge", "stable"]) >= 300 and r[m + "N"]
        ]
        print(
            site,
            m,
            len(a),
            sum(r[m + "N"] for r in a),
            np.median([r[m] for r in a]),
            np.median([r[m + "W"] for r in a]),
        )


def surface(site):
    from fuse import fuse

    p = root / site
    keys = read(out / site / "keys.json")
    g = dict(np.load(p / "aug.npz"))
    P = np.load(p / "basis.npy") @ g["X"]
    ids = np.flatnonzero(g["L"] == 0)
    lookup = {tuple(keys[j]): j for j in ids}

    def filter_depth(key, d):
        keep = np.unpackbits(
            np.load(p / "masks" / f"{lookup[tuple(key)]}.npy")[0], axis=1
        )
        return clean(d) * keep

    fuse(
        p, [keys[j] for j in ids], P[ids], 0.03, tag="stable", filter_depth=filter_depth
    )


if __name__ == "__main__":
    for site in sites:
        if "mesh" in sys.argv:
            surface(site)
        else:
            run(site)
