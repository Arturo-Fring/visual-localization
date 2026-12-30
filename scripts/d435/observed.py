"""Явные свидетельства опоры, лучей и препятствий. Консервативные области STUDIO."""

import open3d as o
from base import E, groups, np, out, read, transform
from metrics import cloud, depth
from profiles import auto, configured, split
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from visibility import clean
from windows import root, sites


def run(site):
    p = root / site
    keys = read(out / site / "keys.json")
    g = dict(np.load(p / "aug.npz"))
    ids = np.flatnonzero(g["L"] == 0)
    P = np.load(p / "basis.npy") @ g["X"] @ E
    c = P[ids, :3, 3]
    origin = c[:, :2].min(0) - 7
    size = tuple(np.ceil((np.ptp(c[:, :2], 0) + 14) / 0.05).astype(int))

    def coords(a):
        idx = np.rint((a[:, :2] - origin) / 0.05).astype(int)
        assert (idx >= 0).all() and (idx < size).all()
        return tuple(idx.T)

    mesh = o.io.read_triangle_mesh(str(p / "stable.ply"))
    v = np.asarray(mesh.vertices)
    normal = np.asarray(mesh.vertex_normals)
    i, j = coords(v)
    raw = np.full(size, np.nan)
    sel = np.flatnonzero((abs(v[:, 2]) < 0.08) & (normal[:, 2] > 0.8))
    sel = sel[np.argsort(-abs(v[sel, 2]))]
    raw[i[sel], j[sel]] = v[sel, 2]
    dist, which = nd.distance_transform_edt(~np.isfinite(raw), return_indices=True)
    floor = nd.median_filter(raw[tuple(which)], size=3)
    grid = np.indices(size).transpose(1, 2, 0) * 0.05 + origin
    gap = cKDTree(c[:, :2]).query(grid)[0]
    cfg = configured("room")
    res = auto(
        {"floor": floor},
        {"dist": dist * 0.05, "gap": gap, "rel": v[:, 2] - floor[i, j], "i": i, "j": j},
        cfg,
    )
    layers = [0.1, 0.25, 0.4, 0.55, 0.65]
    ray = np.zeros((len(layers), *size), "u2")
    hits = np.zeros((2, *size), "u2")
    blocks = np.zeros(size, "u2")
    for k in ids:
        n, f = keys[k]
        assert n in groups[site]
        keep = np.unpackbits(np.load(p / "masks" / f"{k}.npy")[0], axis=1)
        d = clean(depth(n, f))
        xyz = transform(P[k], cloud(d, 4))
        ix = coords(xyz)
        h = xyz[:, 2] - floor[ix]
        blocks[coords(xyz[(h > 0.075) & (h < cfg["height"])])] += 1
        points = transform(P[k], cloud(d * keep, 4))
        ix = coords(points)
        ok = (abs(points[:, 2]) < 0.085) & (abs(points[:, 2] - floor[ix]) < 0.045)
        hits[groups[site].index(n)][coords(points[ok])] += 1
        center = P[k, :3, 3]
        for l, z in enumerate(layers):
            sel = points[:, 2] < z - 0.04
            a = points[sel] - center
            cross = center + a * ((z - center[2]) / a[:, 2:])
            ray[l][coords(cross)] += 1
    obs = res["obstacle"] | (blocks >= 2)
    direct = (hits.sum(0) >= 2) & (dist <= 1.5) & res["known"]
    clear = (ray >= 2).all(0)
    free = direct & clear & ~obs & (blocks == 0)
    state = np.where(obs, 2, np.where(free, 1, 0)).astype("u1")
    k = res["k"]
    eligible = nd.minimum_filter(free, 2 * k + 1, mode="constant", cval=0) & (
        res["reason"] == 0
    )
    cc, _num = nd.label(eligible)
    valid = eligible & (np.bincount(cc.ravel())[cc] >= 20)
    labels, parents = split(valid)
    assert not ((labels >= 0) & ~valid).any()
    zone, _zn = nd.label(free)
    observed = free & (np.bincount(zone.ravel())[zone] >= 100)
    regions, _ = split(observed)
    print(
        site,
        "m2 raw auto, obs, direct, clear, free, both, eligible, retained",
        np.array(
            [
                (res["reason"] == 0).sum(),
                obs.sum(),
                direct.sum(),
                clear.sum(),
                free.sum(),
                (free & (hits > 0).all(0)).sum(),
                eligible.sum(),
                valid.sum(),
            ]
        )
        * 0.0025,
        "places",
        labels.max() + 1,
        "regions",
        regions.max() + 1,
        "k",
        k,
    )
    np.savez_compressed(
        p / "observed.npz",
        labels=labels,
        parents=parents,
        regions=regions,
        origin=origin,
        state=state,
        ray=ray,
        hits=hits,
        blocks=blocks,
        floor=floor,
        auto_reason=res["reason"],
        k=k,
    )


if __name__ == "__main__":
    for site in sites:
        run(site)
