"""Проверка опоры алгоритмом STUDIO base с оценённой, а не заданной высотой."""

import matplotlib
import open3d as o
from base import E, groups, load, np, out, read, transform
from metrics import cloud
from profiles import auto, configured, split
from scipy import ndimage as nd
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def run(site):
    p = out / site
    keys = read(p / "keys.json")
    f = dict(np.load(p / "graph.npz"))
    ids = np.flatnonzero(f["L"] == 0)
    P = np.load(p / "basis.npy") @ f["X"]
    c = P[ids, :3, 3]
    origin = c[:, :2].min(0) - 4.5
    size = tuple(np.ceil((np.ptp(c[:, :2], 0) + 9) / 0.05).astype(int))
    mesh = o.io.read_triangle_mesh(str(p / "surface.ply"))
    v = np.asarray(mesh.vertices)
    norm = np.asarray(mesh.vertex_normals)
    i, j = np.rint((v[:, :2] - origin) / 0.05).astype(int).T
    raw = np.full(size, np.nan)
    sel = (abs(v[:, 2]) < 0.08) & (norm[:, 2] > 0.75)
    ix = np.flatnonzero(sel)
    ix = ix[np.argsort(-abs(v[ix, 2]))]
    raw[i[ix], j[ix]] = v[ix, 2]
    dist, which = nd.distance_transform_edt(~np.isfinite(raw), return_indices=True)
    floor = nd.median_filter(raw[tuple(which)], size=3)
    grid = np.indices(size).transpose(1, 2, 0) * 0.05 + origin
    gap = cKDTree(c[:, :2]).query(grid)[0]
    res = auto(
        {"floor": floor},
        {"dist": dist * 0.05, "gap": gap, "rel": v[:, 2] - floor[i, j], "i": i, "j": j},
        configured("room"),
    )
    lab, parents = split(res["reason"] == 0)
    cov = np.zeros((2, *size), int)
    for k in ids[::2]:
        n, id = keys[k]
        with load(n, id) as z:
            d = z["depth"] * 0.001
        pts = transform(P[k] @ E, cloud(d, 5))
        pts = pts[abs(pts[:, 2]) < 0.08]
        u, w = np.rint((pts[:, :2] - origin) / 0.05).astype(int).T
        cov[groups[site].index(n), u, w] += 1
    np.savez(
        p / "studio.npz",
        labels=lab,
        parents=parents,
        origin=origin,
        cov=cov,
        raw=raw,
        floor=floor,
        **res,
    )
    print(
        site,
        "support single, both",
        [(cov > 0).any(0).sum() * 0.0025, (cov > 0).all(0).sum() * 0.0025],
        "base",
        np.bincount(res["reason"].ravel()) * 0.0025,
        "places",
        lab.max() + 1,
        "floor raw",
        sel.sum(),
    )
    fig, axs = plt.subplots(1, 3, figsize=(14, 5.6), layout="constrained")
    for ax in axs:
        ax.set_aspect("equal")
        ax.set_facecolor("#f2f5f8")
        ax.set_xlim(c[:, 0].min() - 2, c[:, 0].max() + 2)
        ax.set_ylim(c[:, 1].min() - 2, c[:, 1].max() + 2)
        ax.set_xlabel("X, м")
        ax.set_ylabel("Y, м")
    sel = (v[:, 2] > 0.24) & (v[:, 2] < 1.6)
    axs[0].scatter(*v[sel, :2].T, s=0.025, color="#45515c", alpha=0.38)
    for n, color in zip(groups[site], ["#087a79", "#d56c25"]):
        h = [i for i in ids if keys[i][0] == n]
        for a in np.split(h, np.flatnonzero(np.diff(h) > 1) + 1):
            axs[0].plot(*P[a, :2, 3].T, color=color, lw=1)
        axs[0].scatter(*P[h[::30], :2, 3].T, color=color, s=9, label=n)
    axs[0].legend(fontsize=8)
    axs[0].set_title("Срез 0,24–1,60 м и траектории")
    ext = [
        origin[0] - 0.025,
        origin[0] + size[0] * 0.05 - 0.025,
        origin[1] - 0.025,
        origin[1] + size[1] * 0.05 - 0.025,
    ]
    axs[1].imshow(
        ((cov[0] > 0) + 2 * (cov[1] > 0)).T,
        origin="lower",
        extent=ext,
        cmap=ListedColormap(["#f2f5f8", "#087a79", "#d56c25", "#422d95"]),
        vmin=0,
        vmax=3,
        interpolation="nearest",
    )
    axs[1].set_title("Пол ±8 см · фиолетовый — оба прохода")
    axs[2].imshow(
        res["reason"].T,
        origin="lower",
        extent=ext,
        cmap=ListedColormap(
            ["#00996b", "#f2f5f8", "#ffbf44", "#fc985a", "#4e5965", "#c1ccdc"]
        ),
        vmin=0,
        vmax=5,
        interpolation="nearest",
    )
    axs[2].set_title("STUDIO base · зелёный — допуск")
    fig.savefig(p / "plan.png", dpi=150)


for site in ["lab1", "lab2"]:
    run(site)
