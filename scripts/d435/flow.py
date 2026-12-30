"""Достраиваем пропуски только там, где промежуточные кадры подтверждают каждый шаг."""

import itertools

from base import R, cv, load, np, out, points, project, read, save, transform
from edges import matrix, refine, residual


def step(n, i):
    def get(j):
        with load(n, j) as f:
            return cv.cvtColor(f["rgb_original"], cv.COLOR_RGB2GRAY), cv.medianBlur(
                f["depth"], 3
            )

    g, d = get(i)
    h, e = get(i + 1)
    u = cv.goodFeaturesToTrack(g, 900, 0.002, 8)
    if u is None or len(u) < 12:
        return
    opts = {"winSize": (25, 25), "maxLevel": 4}
    v, s, _ = cv.calcOpticalFlowPyrLK(g, h, u, None, **opts)
    back, t, _ = cv.calcOpticalFlowPyrLK(h, g, v, None, **opts)
    keep = (s.ravel() * t.ravel() > 0) & (np.linalg.norm((back - u)[:, 0], axis=1) < 1)
    u = u[keep, 0]
    v = v[keep, 0]
    a = points(u, d)
    b = points(v, e)
    good = (a[:, 2] > 0) & (b[:, 2] > 0)
    a, b, u, v = a[good], b[good], u[good], v[good]
    if len(a) < 10:
        return
    ok, w, x, _inl = cv.solvePnPRansac(
        b, u, R, None, iterationsCount=200, reprojectionError=4, flags=cv.SOLVEPNP_EPNP
    )
    if not ok:
        return
    T = matrix(cv.Rodrigues(w)[0], x.ravel())
    tol = 0.02 + 0.012 * a[:, 2] ** 2
    mask = residual(T, a, b) < tol
    if mask.sum() < 10:
        return
    T = refine(T, a[mask], b[mask])
    m = (residual(T, a, b) < tol) & (
        np.linalg.norm(project(transform(T, b)) - u, axis=1) < 4
    )
    if (
        m.sum() < 12
        or m.mean() < 0.24
        or cv.contourArea(cv.convexHull(u[m])) < 4500
        or np.linalg.norm(T[:3, 3]) > 0.14
        or np.linalg.norm(cv.Rodrigues(T[:3, :3])[0]) > 0.27
    ):
        return
    return T, int(m.sum())


for site in ["lab1", "lab2"]:
    p = out / site
    keys = read(p / "keys.json")
    r = []
    with np.load(p / "first.npz") as data:
        L = data["L"]
        X = data["X"]
    for j, ((n, a), (m, b)) in enumerate(itertools.pairwise(keys)):
        if m != n or (
            L[j] == L[j + 1] and np.linalg.norm(X[j, :3, 3] - X[j + 1, :3, 3]) < 0.18
        ):
            continue
        steps = [step(n, i) for i in range(a, b)]
        T = np.eye(4)
        counts = []
        for s in steps:
            if s is not None:
                T = T @ s[0]
            counts.append(s[1] if s is not None else 0)
        r.append({"i": j, "j": j + 1, "T": T, "ok": min(counts) > 0, "inliers": counts})
        print(n, a, b, counts)
    save(p / "bridges.json", r)
