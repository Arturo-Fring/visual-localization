"""Ограниченное уточнение SE(3) по глубине и нормалям, без подмены пропусков."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from base import D, E, cv, lift, load, np, out, project, read, transform
from edges import matrix
from windows import root, sites

Einv = np.linalg.inv(E)
y, x = np.mgrid[2:480:4, 2:640:4]
rays = (
    lift(np.stack((x, y), -1).reshape(-1, 2), np.ones(x.size), D)
    .reshape(*x.shape, 3)
    .astype("f")
)


@lru_cache(maxsize=42)
def grid(n, i):
    with load(n, i) as f:
        d = f["depth"]
    z = cv.medianBlur(d, 5)[2::4, 2::4].astype("f") * 0.001
    z[(z < 0.24) | (z > 3.7)] = 0
    m = (cv.dilate(z, None) - cv.erode(z, None) < 0.025 + 0.016 * z**2) & (z > 0)
    pts = z[:, :, None] * rays
    dy, dx = np.gradient(pts, axis=(0, 1))
    normal = np.cross(dx, dy)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True).clip(1e-8)
    m &= abs(np.sum(normal * rays, 2)) > 0.35
    m[[0, -1]] = False
    m[:, [0, -1]] = False
    normal[~m] = 0
    return pts, normal, pts[::2, ::2][m[::2, ::2]]


def icp(dst, src, prior):
    points, normals, _ = dst
    base = transform(Einv @ prior @ E, src[2])
    delta = np.eye(4)
    quality = 0
    count = 0
    # Поправка относительно исходного измерения. Вырожденную плоскость удерживает априорная поза.
    for radius in (0.14, 0.105, 0.08, 0.065, 0.05, 0.04, 0.035):
        p = transform(delta, base)
        v = p[:, 2] > 0.2
        x, y = np.rint((project(p[v], D) - 2) / 4).astype(int).T
        good = (x >= 0) & (x < 160) & (y >= 0) & (y < 120)
        x, y = x[good], y[good]
        q = p[v][good]
        d = q - points[y, x]
        n = normals[y, x]
        r = np.sum(d * n, 1)
        valid = (
            (abs(d[:, 2]) < radius * 1.7) & (abs(r) < radius) & (np.sum(n * n, 1) > 0.8)
        )
        count = valid.sum()
        if count < 130:
            return prior, 0, 0
        q, n, r = q[valid], n[valid], r[valid]
        quality = count / max(len(base), 1)
        w = (1 - (r / radius) ** 2) ** 2 / (1 + (q[:, 2] / 2) ** 4)
        J = np.column_stack([np.cross(q, n), n])
        B = J.T * w
        reg = np.array([20.0, 20.0, 20.0, 5.0, 5.0, 5.0])
        state = np.r_[cv.Rodrigues(delta[:3, :3])[0].ravel(), delta[:3, 3]]
        step = np.linalg.solve(B @ J + np.diag(reg), -B @ r - reg * state)
        delta = matrix(cv.Rodrigues(step[:3])[0], step[3:]) @ delta
    dt = np.linalg.norm(delta[:3, 3])
    dr = np.linalg.norm(cv.Rodrigues(delta[:3, :3])[0])
    ok = quality > 0.15 and dt < 0.095 and dr < 0.065
    return (E @ delta @ Einv @ prior if ok else prior), quality, int(ok)


def refine(site):
    p = root / site
    p.mkdir(exist_ok=True)
    g = dict(np.load(out / site / "graph.npz"))
    keys = read(out / site / "keys.json")

    def run(k):
        i, j = g["pairs"][k]
        return icp(grid(*keys[i]), grid(*keys[j]), g["T"][k])

    ids = np.flatnonzero(g["mask"])
    with ThreadPoolExecutor(3) as pool:
        result = list(pool.map(run, ids))
    T, quality, ok = map(np.stack, zip(*result))
    print(site, len(ids), ok.sum(), np.percentile(quality, [10, 50, 90]))
    np.savez(p / "icp.npz", idx=ids, T=T, quality=quality, ok=ok)
    grid.cache_clear()


if __name__ == "__main__":
    for site in sites:
        refine(site)
