"""Нативная сцена Rerun. Отдельные сущности можно скрывать глазом в дереве Blueprint."""

import sys

sys.path.extend(
    [
        ".lab/envs/cpu-geometry/lib/python3.12/site-packages",
        ".lab/envs/local-matching/lib/python3.12/site-packages",
        ".lab/envs/da3-small-cpu/lib/python3.12/site-packages",
    ]
)
import os
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as bp
from decision import matrix, rank, records
from floorplan import NAMES, PALETTE, STEP, load
from labels import Labels
from room_data import ROOT, bundle, source
from scipy import sparse

MINT = [39, 235, 174]
GOLD = [255, 194, 61]
BLUE = [68, 188, 255]
RED = [255, 81, 100]
WHITE = [225, 233, 238]
PURPLE = [192, 135, 255]
BG = [22, 29, 42]


def layout(xyz, title):
    mid = (xyz.min(0) + xyz.max(0)) / 2
    radius = np.ptp(xyz, axis=0).max() + 3

    def world(name, layers, angle=False):
        eye = bp.EyeControls3D(
            position=mid
            + radius * np.array([0.42, -0.64, 0.82] if angle else [0, -0.001, 1.31]),
            look_target=mid,
            eye_up=[0, 0, 1] if angle else [0, 1, 0],
        )
        return bp.Spatial3DView(
            origin="/room",
            contents=["+ /room/" + s + "/**" for s in layers.split()],
            name=name,
            eye_controls=eye,
            background=BG,
            line_grid=False,
        )

    def image(name, key):
        return bp.Spatial2DView(origin="/" + key, name=name, background=BG)

    live = bp.Horizontal(
        world(
            title + "  ·  принят зелёный, варианты жёлтые, контроль голубой",
            "оболочка решение варианты контроль след",
            True,
        ),
        bp.Vertical(
            image("RGB  ·  исходные соответствия", "rgb"),
            image("Кадр обследования  ·  опора", "ref"),
            bp.TimeSeriesView(origin="/score", name="Оценка гипотезы и граница выдачи"),
            row_shares=[0.39, 0.39, 0.22],
        ),
        column_shares=[0.65, 0.35],
        name="01  Локализация",
    )
    return bp.Blueprint(
        bp.Tabs(
            live,
            world("02  Объём", "оболочка верх", True),
            world("03  Маршрут", "места переходы путь решение варианты контроль"),
            world("04  Проходимость", "опора исправления путь контроль_пути"),
            world("05  Обзор", "оболочка обзор связи ориентиры", True),
            world("06  Связи", "оболочка решение лучи варианты контроль", True),
            bp.Vertical(
                bp.Horizontal(
                    image("RGB  ·  контроль", "novel/rgb"),
                    image("Проекция точек", "novel/point"),
                ),
                bp.Horizontal(
                    image("Поверхность", "novel/mesh"),
                    image("Текстурный атлас", "novel/texture"),
                    image("Гауссианы", "novel/gauss"),
                ),
                name="07  Синтез",
            ),
            active_tab=int(os.getenv("ROOM_TAB", "0")),
        ),
        bp.TimePanel(expanded=True, timeline="кадр", fps=6),
        bp.SelectionPanel(expanded=False),
        bp.BlueprintPanel(expanded=True),
        auto_layout=False,
        auto_views=False,
    )


def log(path, obj):
    rr.log("room/" + path, obj, static=True)


def lines(path, pairs, col, radius=0.014):
    if len(pairs):
        log(path, rr.LineStrips3D(pairs, colors=col, radii=radius))


def skin(p):
    p = p / "preview" if (p / "preview/surface.npz").exists() else p
    m = dict(np.load(p / "surface.npz"))
    uv = np.load(p / "uv.npz")["uv"]
    tex = cv2.imread(str(p / "texture.png"))[:, :, ::-1].copy()
    v, tri = m["v"], m["tri"]
    z = v[tri, 2].mean(1)
    for layer, mask in [("оболочка", z < 1.10), ("верх", z >= 1.10)]:
        textured = uv[:, 0, 0] >= 0
        use = mask & textured
        ids = tri[use].ravel()
        if len(ids):
            # На швах у вершины больше одного UV. Сохраняем отдельные углы граней.
            log(
                layer + "/текстура",
                rr.Mesh3D(
                    vertex_positions=v[ids],
                    vertex_texcoords=uv[use].reshape(-1, 2),
                    albedo_texture=tex,
                    face_rendering="DoubleSided",
                ),
            )
        ids = tri[mask & ~textured].ravel()
        if len(ids):
            log(
                layer + "/цвет_TSDF",
                rr.Mesh3D(
                    vertex_positions=v[ids],
                    vertex_colors=m["color"][ids],
                    face_rendering="DoubleSided",
                ),
            )


def static(p, a, g, f, bank):
    def xy(ij, z):
        return np.c_[ij * STEP + a["origin"], np.full(len(ij), z)]

    for j, key in enumerate(NAMES):
        ij = np.argwhere(a["reason"] == j)
        if not len(ij):
            continue
        stride = 2 if j == 1 else 1
        log(
            "опора/" + key.replace(" ", "_"),
            rr.Points3D(
                xy(ij[::stride], -0.55), colors=PALETTE[j], radii=STEP * 0.7 * stride
            ),
        )
    for j, name, col in [(1, "допуск", BLUE), (-1, "запрет", RED)]:
        ij = np.argwhere(a["edits"] == j)
        if len(ij):
            log(
                "исправления/" + name,
                rr.Points3D(xy(ij, -0.46), colors=col, radii=0.043),
            )
    lab = g["labels"]
    ij = np.argwhere(lab >= 0)
    rng = np.random.default_rng(411)
    pal = rng.integers([56, 96, 118], [165, 207, 238], (len(g["centers"]), 3)).astype(
        "u1"
    )
    log(
        "места/зоны",
        rr.Points3D(xy(ij, -0.54), colors=pal[lab[tuple(ij.T)]], radii=0.038),
    )
    for code, arr, col in [("границы", lab, WHITE), ("области", g["parents"], GOLD)]:
        for axis in (0, 1):
            u, v = np.where(np.diff(arr, axis=axis) != 0)
            x, y = u + (axis == 0), v + (axis == 1)
            use = (arr[u, v] >= 0) & (arr[x, y] >= 0)
            loc = xy(
                np.c_[u[use] + x[use], v[use] + y[use]] * 0.5,
                -0.4 if code == "границы" else -0.32,
            )
            delta = np.array([axis, 1 - axis, 0]) * STEP / 2
            lines(
                "места/" + code + "/" + str(axis),
                np.stack([loc - delta, loc + delta], 1),
                col,
                0.018 if code == "границы" else 0.034,
            )
    centers = xy(g["centers"], -0.1)
    log(
        "места/узлы",
        rr.Points3D(
            centers,
            radii=0.095,
            colors=WHITE,
            labels=[str(i) for i in range(len(centers))],
            show_labels=len(centers) < 30,
        ),
    )
    if len(g["edges"]):
        door = xy((g["portals"][:, 1:3] + g["portals"][:, 3:5]) / 2, -0.12)
        i, j = g["edges"].T
        lines(
            "переходы/соседство",
            np.stack([centers[i], door, centers[j]], 1),
            [40, 66, 103],
            0.025,
        )
        log("переходы/контакты", rr.Points3D(door, radii=0.06, colors=GOLD))
    path = xy(g["path"], 0.1)
    lines("путь/Дейкстра", [path], MINT, 0.06)
    log(
        "путь/концы",
        rr.Points3D(path[[0, -1]], colors=[BLUE, GOLD], radii=0.15, labels=["A", "B"]),
    )
    pos = f["xyz"]
    log("обзор/центры", rr.Points3D(pos, colors=BLUE, radii=0.043))
    log(
        "обзор/направления",
        rr.Arrows3D(
            origins=pos, vectors=f["rot"][:, :, 2] * 0.38, colors=GOLD, radii=0.012
        ),
    )
    indices = np.arange(0, len(pos), max(1, len(pos) // 36))
    rays = (
        np.array(
            [[-0.84, -0.63, 1], [0.84, -0.63, 1], [0.84, 0.63, 1], [-0.84, 0.63, 1]]
        )
        * 0.37
    )
    edges = []
    for i in indices:
        edge = rays @ f["rot"][i].T + pos[i]
        edges.extend([[pos[i], q] for q in edge])
        edges.append(edge[[0, 1, 2, 3, 0]])
    lines("обзор/поле_зрения", edges, GOLD, 0.007)
    v = bank["view"]
    tr = bank["track"]
    inc = sparse.csr_matrix(
        (np.ones(len(tr)), (v, tr)), shape=(len(bank["cams"]), tr.max() + 1)
    )
    cov = (inc @ inc.T).toarray()
    np.fill_diagonal(cov, 0)
    u = np.arange(len(cov))
    j = cov.argmax(1)
    good = cov[u, j] > 0
    lines("связи/общие_треки", bank["cams"][np.c_[u[good], j[good]]], PURPLE, 0.012)
    ix = np.unique(tr, return_index=True)[1]
    log("ориентиры/точки", rr.Points3D(bank["xyz"][ix], radii=0.013, colors=WHITE))
    skin(p)


def picture(path, img):
    rr.log(path, rr.Image(img).compress(jpeg_quality=90))


def dynamic(mode, site, p, bank):
    dust = site == "court"
    control = Labels(mode, "test")
    r, t, _ = control.map[site]
    model = dict(np.load(ROOT / "weights.npz"))
    for key, col in [("лидер", MINT), ("порог", GOLD), ("конкурент", RED)]:
        rr.log("score/" + key, rr.SeriesLines(colors=col), static=True)
    views = sorted((ROOT / "eval/novel" / mode / site).glob("*.png"))
    total = 0
    elapsed = 0.0
    summary = []
    for clip, order in zip(records(mode, "test"), control.clips, strict=True):
        if order[0][0] != site:
            continue
        history = []
        for j, (frame, x, (tag, i)) in enumerate(
            zip(clip, matrix(clip), order, strict=True)
        ):
            elapsed += frame["dt"]
            rr.set_time("кадр", sequence=total)
            rr.set_time("секунды", duration=elapsed)
            if total % 20 == 0 and views:
                file = views[(total // 20) % len(views)]
                for key, img in zip(
                    ("rgb", "point", "mesh", "texture", "gauss"),
                    np.hsplit(cv2.imread(str(file)), 5),
                    strict=True,
                ):
                    picture("novel/" + key, img[:, :, ::-1].copy())
            rows = frame["h"]
            scores = (
                rank(rows, x, model, "full")
                if not dust
                else np.array([h["n"] if h["kind"] == "global" else 0 for h in rows])
            )
            threshold = 10 if dust else 0.9
            best = int(scores.argmax()) if len(rows) else -1
            leader = rows[best] if best >= 0 else None
            here = leader and leader["site"] == site
            take = bool(here and scores[best] >= threshold)
            ids = [k for k in np.argsort(-scores) if rows[k]["site"] == site]
            selected = []
            for k in ids:
                if all(
                    np.linalg.norm(np.subtract(rows[v]["xy"], rows[k]["xy"])) > 0.25
                    for v in selected
                ):
                    selected.append(k)
            dots = np.array([rows[k]["c"] for k in selected]).reshape(-1, 3)
            if len(dots):
                dots[:, 2] = 0.35
            rr.log(
                "room/варианты/позы",
                rr.Points3D(
                    dots,
                    colors=GOLD,
                    radii=0.13,
                    labels=[f"{rows[k]['kind']} · {scores[k]:.2f}" for k in selected],
                    show_labels=True,
                ),
            )
            rr.log(
                "room/варианты/направления",
                rr.Arrows3D(
                    origins=dots,
                    vectors=np.array([rows[k]["r"][2] for k in selected]).reshape(-1, 3)
                    * 0.65,
                    radii=0.028,
                    colors=GOLD,
                ),
            )
            if tag == site:
                gt = control.poses[site][i]
                truth = np.r_[(gt[:2] - t) @ r.T, 0.25]
                rr.log(
                    "room/контроль/эталон",
                    rr.Points3D([truth], colors=BLUE, radii=0.145),
                )
            else:
                rr.log("room/контроль", rr.Clear(recursive=True))
            rgbroot = source(site) / "queries" if dust else ROOT / "test" / tag / "rgb"
            rgb = cv2.imread(str(rgbroot / f"{i:05}.png"))
            picture("rgb", rgb[:, :, ::-1].copy())
            rr.log("room/решение", rr.Clear(recursive=True))
            if take:
                pos = np.r_[leader["xy"], 0.45]
                rr.log(
                    "room/решение/позиция",
                    rr.Arrows3D(
                        origins=[pos],
                        vectors=[np.array(leader["r"][2]) * 1.15],
                        colors=MINT,
                        radii=0.075,
                    ),
                )
                if history and np.linalg.norm(history[-1] - pos) > 2:
                    history = []
                history.append(pos)
            else:
                history = []
            trail = np.array(history[-50:]).reshape(-1, 3)
            rr.log(
                "room/след/принятые",
                rr.LineStrips3D(
                    [trail] if len(trail) > 1 else [], colors=MINT, radii=0.038
                ),
            )
            if ids:
                h = rows[ids[0]]
                idx = np.array(h["idx"])
                col = MINT if take else RED
                uv = np.array(h["uv"])
                rr.log("rgb/опоры", rr.Points2D(uv, colors=col, radii=2))
                xyz = bank["xyz"][idx]
                rays = np.stack([np.broadcast_to(h["c"], xyz.shape), xyz], 1)
                rr.log(
                    "room/лучи/опоры", rr.LineStrips3D(rays, colors=col, radii=0.009)
                )
                rr.log("room/лучи/якоря", rr.Points3D(xyz, colors=WHITE, radii=0.028))
                view = bank["view"][idx]
                ref = int(np.bincount(view).argmax())
                pic = cv2.imread(
                    str(source(site) / "rgb" / f"{bank['ids'][ref]:05}.png")
                )
                picture("ref", pic[:, :, ::-1].copy())
                rr.log(
                    "ref/опоры",
                    rr.Points2D(bank["uv"][idx[view == ref]], colors=GOLD, radii=3),
                )
            else:
                for key in ("room/лучи", "rgb/опоры", "ref"):
                    rr.log(key, rr.Clear(recursive=True))
            peak = float(scores[ids[0]]) if ids else 0.0
            for k, val in [
                ("лидер", peak),
                ("порог", threshold),
                ("конкурент", float(scores[selected[1]]) if len(selected) > 1 else 0.0),
            ]:
                rr.log("score/" + k, rr.Scalars(val))
            summary.append([total, peak, int(take), len(dots), i])
            total += 1
    return np.array(summary)


def record(mode, site, correction=None):
    p = bundle(mode, site)
    cv2.setNumThreads(1)
    f = dict(np.load(p / "frame.npz"))
    a = load(mode, site, correction)
    if correction:
        from places import graph

        g = graph(mode, site, correction)
    else:
        g = dict(np.load(p / "places.npz"))
    with np.load(p / "bank.npz") as data:
        bank = {k: data[k] for k in ("xyz", "view", "track", "uv", "cams", "ids")}
    title = site + " · " + mode
    name = "operator" if correction else "room"
    rr.init("uirs_" + name + "_" + mode + "_" + site, strict=True)
    rr.save(p / (name + ".tmp.rrd"), default_blueprint=layout(f["xyz"], title))
    log("", rr.ViewCoordinates.RIGHT_HAND_Z_UP)
    static(p, a, g, f, bank)
    from roads import control

    r, t, _ = Labels(mode, "test").map[site]
    path = g["path"] * STEP + a["origin"]
    bad = path[~control(site)(path @ r + t)]
    if len(bad):
        log(
            "контроль_пути/нарушения",
            rr.Points3D(np.c_[bad, np.full(len(bad), 0.2)], colors=RED, radii=0.088),
        )
    counts = dynamic(mode, site, p, bank)
    rr.disconnect()
    np.save(p / (name + ".npy"), counts)
    (p / (name + ".tmp.rrd")).replace(p / (name + ".rrd"))
    print(mode, site, len(counts), counts[:, 2:].sum(0), flush=True)


if __name__ == "__main__":
    record(*sys.argv[1:3], Path(sys.argv[3]) if len(sys.argv) > 3 else None)
