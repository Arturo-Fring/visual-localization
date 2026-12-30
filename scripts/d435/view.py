"""Локальные записи Rerun. Отдельные сцены имеют собственные базисы."""

import sys

import open3d as o
import rerun as rr
import rerun.blueprint as bp
from base import D, E, cv, fb, groups, load, np, out, project, read, transform
from metrics import cloud


def view(key, title, items=""):
    kw = (
        {"contents": ["+ /" + key + "/" + s + "/**" for s in items.split()]}
        if items
        else {}
    )
    return bp.Spatial3DView(
        origin="/" + key, name=title, background=[24, 32, 44], line_grid=False, **kw
    )


def im(key, title):
    return bp.Spatial2DView(origin="/" + key, name=title)


def log(key, x):
    rr.log(key, x, static=True)


def start(n, *tabs):
    rr.init("d435_" + n, strict=True)
    rr.save(
        out / (n + ".rrd"),
        default_blueprint=bp.Blueprint(
            bp.Tabs(*tabs, active_tab=0),
            bp.TimePanel(expanded=True, timeline="пример", fps=2),
            bp.SelectionPanel(expanded=False),
            auto_layout=False,
            auto_views=False,
        ),
    )


def surface(root, path, cut=False):
    m = o.io.read_triangle_mesh(str(path))
    v = np.asarray(m.vertices)
    c = np.asarray(m.vertex_colors)
    tri = np.asarray(m.triangles)
    if cut:
        tri = tri[v[tri, 2].min(1) < 1.55]
    log(
        root,
        rr.Mesh3D(
            vertex_positions=v, triangle_indices=tri, vertex_colors=np.uint8(c * 255)
        ),
    )


def local(n, i):
    with load(n, i) as f:
        d = f["depth"].astype("f") * 0.001
        d[d >= 65.534] = 0
        rr.log("rgb", rr.Image(f["rgb_original"]).compress(jpeg_quality=87))
        rr.log("d4", rr.DepthImage(d, meter=1))
        pts = cloud(d, 5)
        x, y = np.rint(project(pts, D)).astype(int).T
        rr.log("local/points", rr.Points3D(pts, colors=f["rgb"][y, x], radii=0.005))


def stereo_view():
    start(
        "stereo",
        bp.Vertical(
            bp.Horizontal(im("rgb", "RGB"), im("left", "ИК L"), im("right", "ИК R")),
            bp.Horizontal(
                im("d4", "D4"),
                im("raw", "SGBM"),
                im("lr", "ROOM LR"),
                im("ffs", "C-FFS"),
            ),
            bp.Horizontal(
                im("disp", "Диспаратность LR, px"),
                im("diff", "|LR − D4|, м"),
                view("local", "Облако D4"),
            ),
            name="Проектор · 0–2 вкл, 3–5 выкл",
        ),
    )
    for k, n in enumerate(["active_stereo", "passive_stereo"]):
        for j, i in enumerate((0, 37, 74)):
            rr.set_time("пример", sequence=3 * k + j)
            local(n, i)
            with load(n, i) as f:
                for side in ["left", "right"]:
                    rr.log(side, rr.Image(f["ir_" + side]))
            a = dict(np.load(out / n / f"pair{i}.npz"))
            for method in ["raw", "lr", "ffs"]:
                rr.log(method, rr.DepthImage(a[method], meter=1))
            z = a["lr"]
            d = a["D4"]
            rr.log(
                "disp",
                rr.DepthImage(
                    np.divide(fb, z, out=np.zeros_like(z), where=z > 0), meter=1
                ),
            )
            rr.log(
                "diff",
                rr.DepthImage(np.where((z > 0) & (d > 0), abs(z - d), 0), meter=1),
            )


def room(site):
    p = out / site
    keys = read(p / "keys.json")
    g = dict(np.load(p / "graph.npz"))
    ids = np.flatnonzero(g["L"] == 0)
    start(
        site,
        view("world", "Срез и траектории", "cut path"),
        view("world", "Поверхность D4", "mesh"),
        bp.Horizontal(
            view("world", "Дерево", "before"),
            view("world", "Граф SE(3)", "after"),
            name="До и после",
        ),
        view("world", "Связи · зелёные приняты, красные отклонены", "path edges"),
        bp.Vertical(
            im("match", "Соответствия RGB"),
            bp.Horizontal(
                im("rgb", "RGB"), im("d4", "D4"), view("local", "Локальное облако")
            ),
            name="Наблюдения",
        ),
        view("world", "TSDF · выборка вокселей", "tsdf"),
        view("pix", "Pi3X + D4 · 9 видов"),
        im("plan", "STUDIO base"),
    )
    for root in ["world", "pix"]:
        log(root, rr.ViewCoordinates.RIGHT_HAND_Z_UP)
    B = np.load(p / "basis.npy")
    P = B @ g["X"]
    A = B @ g["init"]
    surface("world/mesh", p / "surface.ply")
    surface("world/cut", p / "surface.ply", True)
    surface("pix/mesh", p / "hybrid.ply")
    log("plan", rr.Image(cv.imread(str(p / "plan.png"))[:, :, ::-1].copy()))
    t = dict(np.load(p / "tsdf.npz"))
    a = np.uint8(np.clip((t["value"] + 1) * 127, 0, 255))
    log(
        "world/tsdf",
        rr.Points3D(
            t["xyz"],
            colors=np.stack([a, 255 - abs(a.astype(int) - 128), 255 - a], 1).astype(
                "u1"
            ),
            radii=0.011,
        ),
    )
    for n, color in zip(groups[site], [[250, 183, 71], [62, 203, 255]]):
        h = [i for i in ids if keys[i][0] == n]
        lines = [
            P[s, :3, 3]
            for s in np.split(h, np.flatnonzero(np.diff(h) > 1) + 1)
            if len(s) > 1
        ]
        log("world/path/" + n, rr.LineStrips3D(lines, colors=color, radii=0.02))
    for name, col, mask in [
        ("принято", [35, 215, 150], g["mask"]),
        ("отклонено", [250, 75, 92], ~g["mask"]),
    ]:
        ij = g["pairs"][mask & (g["L"][g["pairs"]] == 0).all(1)]
        log(
            "world/edges/" + name,
            rr.LineStrips3D(P[ij, :3, 3], colors=col, radii=0.004),
        )
    x = []
    y = []
    c = []
    for i in ids[::6]:
        with load(*keys[i]) as f:
            pts = cloud(f["depth"] * 0.001, 10)
            u, v = np.rint(project(pts, D)).astype(int).T
            x.append(transform(A[i] @ E, pts))
            y.append(transform(P[i] @ E, pts))
            c.append(f["rgb"][v, u])
    for name, pts in [("before", x), ("after", y)]:
        log(
            "world/" + name,
            rr.Points3D(np.vstack(pts), colors=np.vstack(c), radii=0.013),
        )
    a = dict(np.load(p / "accepted.npz"))
    m = dict(np.load(p / "matches.npz"))
    for seq, k in enumerate(
        np.flatnonzero(
            (g["kinds"] == "cross") & g["mask"] & (g["L"][g["pairs"][:, 0]] == 0)
        )[::12][:18]
    ):
        i, j = g["pairs"][k]
        rr.set_time("пример", sequence=seq)
        local(*keys[i])
        ims = []
        for h in (i, j):
            with load(*keys[h]) as f:
                ims.append(f["rgb_original"])
        img = np.hstack(ims)
        for h, l in a["ij"][a["off"][k] : a["off"][k + 1]][:70]:
            cv.line(
                img,
                np.int32(m["uv"][h]),
                np.int32(m["uv"][l]) + [640, 0],
                (55, 240, 153),
                1,
                cv.LINE_AA,
            )
        cv.putText(
            img,
            str(keys[i]) + "   " + str(keys[j]),
            (12, 26),
            0,
            0.68,
            (255, 213, 50),
            2,
        )
        rr.log("match", rr.Image(img).compress(jpeg_quality=90))


def person(site):
    p = out / (site + "_masked")
    start(
        site,
        view("model", "Поверхность D4"),
        view("cloud", "Цветные точки"),
        view("pix", "Pi3X + D4 · фрагмент"),
    )
    for root in ["model", "cloud", "pix"]:
        log(root, rr.ViewCoordinates.RIGHT_HAND_Z_UP)
    surface("model/mesh", p / (site + ".ply"))
    surface("pix/mesh", out / site / "hybrid.ply")
    pc = o.io.read_point_cloud(str(p / (site + "_points.ply")))
    log(
        "cloud/points",
        rr.Points3D(
            np.asarray(pc.points),
            colors=np.uint8(np.asarray(pc.colors) * 255),
            radii=0.0015,
        ),
    )


if __name__ == "__main__":
    site = sys.argv[1]
    if site == "stereo":
        stereo_view()
    elif site.startswith("lab"):
        room(site)
    else:
        person(site)
    rr.disconnect()
