"""Регистрация в оптических координатах RGB. Измерение T_i_from_j."""

import sys
from multiprocessing import Pool

from base import D, R, csvfile, cv, np, out, project, read, ref, save, transform


def rigid(a, b):
    x = a.mean(-2, keepdims=True)
    y = b.mean(-2, keepdims=True)
    u, _, v = np.linalg.svd((a - x).swapaxes(-1, -2) @ (b - y))
    u[..., 2] *= np.sign(np.linalg.det(u @ v))[..., None]
    rot = u @ v
    return rot, (x - y @ rot.swapaxes(-1, -2)).squeeze(-2)


def matrix(r, t):
    T = np.eye(4)
    T[:3, :3] = r
    T[:3, 3] = t
    return T


def residual(T, a, b):
    return np.linalg.norm(transform(T, b) - a, axis=1)


def refine(T, a, b):
    # Ковариация ROOM в осях RDF, с базой D435 и дополнительным шумом привязки.
    def cov(x):
        return (x[:, 2:, None] / D[0, 0]) ** 2 * (
            np.eye(3) * 2.25
            + x[:, :, None] * x[:, None, :] * (0.25 / ref["baseline_m"]) ** 2
        ) + np.eye(3) * 0.004**2

    ca, cb = cov(a), cov(b)
    for scale in [3, 1.5, 1, 1]:
        y = transform(T, b)
        err = y - a
        W = np.linalg.inv(ca + T[:3, :3] @ cb @ T[:3, :3].T)
        s = np.einsum("ij,ijk,ik->i", err, W, err)
        W *= np.maximum(0, 1 - s[:, None, None] / (11.345 * scale**2)) ** 2
        J = np.empty((len(a), 3, 6))
        J[:, :, :3] = -np.cross(np.eye(3)[None, :, :], y[:, None, :])
        J[:, :, 3:] = np.eye(3)
        h = J.transpose(0, 2, 1) @ W
        step = np.linalg.solve(
            (h @ J).sum(0) + np.eye(6) * 1e-5, -np.einsum("ijk,ik->j", h, err)
        )
        T = matrix(cv.Rodrigues(step[:3])[0], step[3:]) @ T
    return T


def fit(k):
    i, j = M["pairs"][k]
    a, b = M["ij"][M["mo"][k] : M["mo"][k + 1]].T + M["off"][[i, j], None]
    name = "cross" if keys[i][0] != keys[j][0] else ("near" if j - i <= 3 else "far")
    row = {
        "k": k,
        "i": i,
        "j": j,
        "kind": name,
        "n": len(a),
        "sift": M["ns"][k],
        "both": 0,
        "pnp": 0,
        "ransac": 0,
        "good": 0,
        "sift_good": 0,
        "xfeat_good": 0,
        "area": 0,
        "med": None,
        "ok": False,
    }
    A, B = M["xyz"][a].astype(float), M["xyz"][b].astype(float)
    ids = np.flatnonzero((A[:, 2] > 0) & (B[:, 2] > 0))
    row["both"] = len(ids)
    if len(ids) < 6:
        return row, None, None
    A, B = A[ids], B[ids]
    u, v = M["uv"][a[ids]], M["uv"][b[ids]]
    rng = np.random.default_rng(k)
    cv.setRNGSeed(k)
    ia = rng.integers(len(A), size=(80, 3))
    r, t = rigid(A[ia], B[ia])
    tol = 0.018 + 0.009 * np.minimum(A[:, 2], B[:, 2]) ** 2
    err = np.linalg.norm(B @ r.transpose(0, 2, 1) + t[:, None, :] - A, axis=-1)
    ix = (err < tol).sum(1).argmax()
    row["ransac"] = int(sum(err[ix] < tol))
    seeds = [matrix(r[ix], t[ix])]
    if row["ransac"] >= 5:
        ok, w, d, inl = cv.solvePnPRansac(
            B,
            u,
            R,
            None,
            iterationsCount=120,
            reprojectionError=4,
            flags=cv.SOLVEPNP_EPNP,
        )
        if ok:
            row["pnp"] = len(inl)
            seeds.append(matrix(cv.Rodrigues(w)[0], d.ravel()))

    def tests(T):
        Y = transform(T, B)
        X = transform(np.linalg.inv(T), A)
        pix = np.maximum(
            np.linalg.norm(project(Y) - u, axis=1),
            np.linalg.norm(project(X) - v, axis=1),
        )
        return (pix < 6) & (residual(T, A, B) < tol * 1.6)

    T = max(seeds, key=lambda s: sum(tests(s)))
    good = residual(T, A, B) < tol * 1.6
    if sum(good) < 5:
        return row, None, None
    T = refine(T, A[good], B[good])
    good = tests(T)
    if sum(good) < 5:
        return row, None, None
    area = min(cv.contourArea(cv.convexHull(x[good])) for x in [u, v]) / 307200
    ns = sum(ids[good] < row["sift"])
    ng = sum(good)
    row.update(
        good=ng,
        sift_good=ns,
        xfeat_good=ng - ns,
        area=area,
        med=np.median(residual(T, A[good], B[good])),
    )
    near = name == "near"
    row["ok"] = bool(
        ng >= (8 if near else 16)
        and area > (0.009 if near else 0.03)
        and ng / len(ids) > (0.16 if near else 0.2)
        and (not near or np.linalg.norm(T[:3, 3]) < 0.17 * (j - i) + 0.1)
    )
    return row, T, np.column_stack([a[ids[good]], b[ids[good]]])


def run(site):
    global M, keys
    p = out / site
    source = out / site.removesuffix("_masked")
    keys = read(source / "keys.json")
    M = dict(np.load(source / "matches.npz"))
    if site.endswith("_masked"):
        p.mkdir(exist_ok=True)
        save(p / "keys.json", keys)
        for j, (_, frame) in enumerate(keys):
            xyz = M["xyz"][M["off"][j] : M["off"][j + 1]]
            limit = 0.51 if site.startswith("head") else (0.68 if frame < 300 else 0.86)
            xyz[xyz[:, 2] > limit] = 0
    with Pool(5) as pool:
        results = pool.map(fit, range(len(M["pairs"])), chunksize=12)
    rows = [r for r, _, _ in results]
    csvfile(p / "edges.csv", rows)
    ids = [k for k, (r, t, m) in enumerate(results) if r["ok"]]
    mm = [results[k][2] for k in ids]
    np.savez(
        p / "accepted.npz",
        k=ids,
        pairs=M["pairs"][ids],
        T=np.stack([results[k][1] for k in ids]),
        ij=np.vstack(mm),
        off=np.cumsum([0] + list(map(len, mm))),
    )
    from scipy.sparse.csgraph import connected_components

    for kinds in [["near"], ["near", "far"], ["near", "far", "cross"]]:
        mat = np.zeros((len(keys), len(keys)))
        for k in ids:
            if rows[k]["kind"] in kinds:
                mat[tuple(M["pairs"][k])] = 1
        nc, L = connected_components(mat, directed=False)
        print(site, kinds, mat.sum(), nc, sorted(np.bincount(L), reverse=True)[:12])


if __name__ == "__main__":
    for site in sys.argv[1:]:
        run(site)
