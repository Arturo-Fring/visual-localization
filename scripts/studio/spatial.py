"""Общий базис и независимые нативные слои Rerun. Исходная сетка служит фоном."""

import numpy as np
import rerun as rr
from audit_drive import reference
from catalog import paths
from control import align
from palette import BLUE, GOLD, MINT, PALETTE, PURPLE, REASONS, RED, REGIONS, WHITE
from profiles import CELL, read
from roads import control
from room_data import survey
from scipy import sparse


def fixed(key, obj, **info):
    parts = [rr.AnyValues(**info)] if info else []
    rr.log("зал/" + key, obj, *parts, static=True)


def lines(key, points, col, width=0.012, **info):
    if len(points):
        fixed(key, rr.LineStrips3D(points, colors=col, radii=width), **info)


def dots(key, x, col, size, **info):
    if len(x):
        fixed(key, rr.Points3D(x, colors=col, radii=size), **info)


def mesh(p, out, original):
    import cv2

    if original:
        m = dict(np.load(out / "original.npz"))
    else:
        folder = p / "preview" if (p / "preview/surface.npz").exists() else p
        m = dict(np.load(folder / "surface.npz"))
        m["uv"] = np.load(folder / "uv.npz")["uv"]
        m["tex"] = cv2.imread(str(folder / "texture.png"))[:, :, ::-1].copy()
    name = "оригинал" if original else "карта"
    v, tri = m["v"], m["tri"]
    z = v[tri, 2].min(1)
    textured = m["uv"][:, 0, 0] >= 0
    for part, mask in [("срез", z < 0.82), ("верх", z >= 0.82)]:
        key = name + "/" + part
        take = mask & textured
        ids = tri[take].ravel()
        if len(ids):
            fixed(
                key + "/атлас",
                rr.Mesh3D(
                    vertex_positions=v[ids],
                    vertex_texcoords=m["uv"][take].reshape(-1, 2),
                    albedo_texture=m["tex"],
                    face_rendering="DoubleSided",
                ),
            )
        take = mask & ~textured
        if take.any():
            ids, idx = np.unique(tri[take].ravel(), return_inverse=True)
            fixed(
                key + "/цвет",
                rr.Mesh3D(
                    vertex_positions=v[ids],
                    triangle_indices=idx.reshape(-1, 3),
                    vertex_colors=m["color"][ids],
                    face_rendering="DoubleSided",
                ),
            )


def mapping(key, name, *, studio_paths=True):
    p, _out, mode, site = paths(key)
    folder, c, g = read(key, name)
    _, base, b = read(key, "base")
    a = np.load(p / "auto.npz")
    floor = a["floor"]
    origin = a["origin"]
    rad = max(
        0.012, np.ptp(np.load(p / "frame.npz")["xyz"][:, :2], axis=0).max() * 0.00085
    )

    def xy(ij, h):
        ij = np.asarray(ij).reshape(-1, 2)
        return np.c_[ij * CELL + origin, floor[tuple(ij.astype(int).T)] + h]

    def paint(path, mask, col, h=0.08, radius=0.026):
        ij = np.argwhere(mask)
        dots(path, xy(ij, h), col, radius)

    codes = g.get("reason", np.load(folder / "automatic.npz")["reason"])
    for i, reason in enumerate(REASONS):
        # У невидимой опоры показываем только полосу у границы обследованного места.
        visible = codes == i
        if i == 1:
            from scipy import ndimage as nd

            visible &= nd.maximum_filter(codes != 1, size=21)
        paint(
            "допуск/" + reason.replace(" ", "_"),
            visible,
            PALETTE[i],
            0.09,
            0.021 if i else 0.032,
        )
    paint("правка/разрешено", g["edits"] == 1, BLUE, 0.14, 0.037)
    paint("правка/запрещено", g["edits"] == -1, RED, 0.14, 0.037)
    paint("база/допуск", b["mask"], PALETTE[0])
    paint("разница/добавлено", g["mask"] & ~b["mask"], BLUE)
    paint("разница/убрано", ~g["mask"] & b["mask"], RED)
    for k, data in [("места", g["labels"]), ("области", g["parents"])]:
        mask = data >= 0
        if mask.any():
            ij = np.argwhere(mask)
            dots(k + "/цвет", xy(ij, 0.08), REGIONS[data[mask] % len(REGIONS)], 0.026)
        for axis in (0, 1):
            u, v = np.where(np.diff(data, axis=axis) != 0)
            i, j = u + (axis == 0), v + (axis == 1)
            mid = xy(np.c_[u + i, v + j] * 0.5, 0.15)
            delta = np.array([axis, 1 - axis, 0]) * CELL * 0.5
            lines(
                k + "/границы/" + str(axis),
                np.stack([mid - delta, mid + delta], 1),
                WHITE,
                rad,
            )
    ctr = xy(g["centers"], 0.28)
    if len(ctr):
        labels = [f"M{i}" for i in range(len(ctr))]
        fixed(
            "граф/переходы/места",
            rr.Points3D(
                ctr,
                colors=WHITE,
                radii=5 * rad,
                labels=labels,
                show_labels=len(ctr) < 26,
            ),
            place=np.arange(len(ctr)),
            region=g["parents"][tuple(g["centers"].T)],
        )
    if len(g["edges"]):
        door = g["portals"]
        mid = xy((door[:, 1:3] + door[:, 3:5]) / 2, 0.25)
        i, j = g["edges"].T
        lines(
            "граф/переходы/смежность",
            np.stack([ctr[i], mid, ctr[j]], 1),
            BLUE,
            rad * 1.35,
            place_a=i,
            place_b=j,
            margin_m=door[:, 0],
        )
        dots(
            "граф/переходы/контакты",
            mid,
            GOLD,
            rad * 4,
            place_a=i,
            place_b=j,
            margin_m=door[:, 0],
        )
    if not studio_paths:
        return rad
    for layer, config, plan in [("база", base, b), ("путь", c, g)]:
        if len(plan["path"]):
            trace = xy(plan["path"], 0.37)
            lines(layer + "/Дейкстра", [trace], MINT, rad * 3)
            if layer == "путь":
                r, t, _ = align(mode, site)
                bad = ~control(site)(trace[:, :2] @ r[:2, :2] + t[:2])
                dots(
                    "контроль_пути/вне_допуска",
                    trace[bad] + [0, 0, 0.065],
                    RED,
                    rad * 4.5,
                )
        endpoints = xy(config["ends"], 0.44)
        fixed(
            layer + "/концы",
            rr.Points3D(
                endpoints, colors=[MINT, GOLD], labels=["A", "B"], radii=rad * 6
            ),
        )
    return rad


def cameras(key, rad, *, survey_only=False):
    p, _out, mode, site = paths(key)
    f = dict(np.load(p / "frame.npz"))
    with np.load(p / "bank.npz") as data:
        b = {k: data[k] for k in ("xyz", "view", "track", "uv", "cams", "ids", "rot")}
    c = f["xyz"]
    dots("сбор/реконструкция", c, WHITE, rad * 2, frame_id=f["ids"])
    fixed(
        "сбор/оси",
        rr.Arrows3D(
            origins=c,
            vectors=f["rot"][:, :, 2] * rad * 22,
            colors=GOLD,
            radii=rad * 0.7,
        ),
        frame_id=f["ids"],
    )
    if survey_only:
        for i, passage in enumerate(np.array_split(c, 2)):
            lines("сбор/обход_" + str(i + 1), [passage], BLUE, rad * 1.6)
    else:
        _, poses, extra = reference(key, drive=False)
        fixed(
            "досъёмка/Field",
            rr.Arrows3D(
                origins=extra[:, :3] + [0, 0, 0.14],
                vectors=np.c_[
                    np.cos(extra[:, 3]), np.sin(extra[:, 3]), np.zeros(len(extra))
                ]
                * rad
                * 24,
                colors=PURPLE,
                radii=rad,
            ),
            extra_id=np.arange(len(extra)),
        )
        if site == "court":
            # Станции Atlas содержат панорамы и возвраты. Не рисуем перелёты между ними.
            segments = poses[:, :3]
            valid = np.linalg.norm(np.diff(segments, axis=0), axis=1) < 0.75
            lines(
                "сбор/обходы",
                np.stack([segments[:-1][valid], segments[1:][valid]], 1),
                BLUE,
                rad,
            )
        else:
            for i, passage in enumerate(np.array_split(poses, 2)):
                lines("сбор/проход_" + str(i + 1), [passage[:, :3]], BLUE, rad)
    dots("граф/позы/камеры", c, WHITE, rad * 1.6, frame_id=f["ids"])
    if survey_only:
        m = np.load(p / "surface.npz")
        dots("плотность/вершины_TSDF", m["v"], m["color"], 0.018)
        return b
    if mode in ("stereo", "sensor"):
        src = survey(mode, site) / "metric"
        z = np.load(src / "measured.npz")["edges"]
        centers = np.load(src / "sync.npz")["step1"][:, :2] - f["center"][:2]
        centers = np.c_[centers, np.zeros(len(centers))]
        u, v = z[:, :2].T.astype(int)
        for part, ok, col in [
            ("последовательные", v - u == 1, BLUE),
            ("кандидаты_замыканий", v - u > 1, GOLD),
        ]:
            lines(
                "граф/позы/" + part,
                np.stack([centers[u[ok]], centers[v[ok]]], 1),
                col,
                rad * 0.33,
                first=u[ok],
                second=v[ok],
                pair_inliers=z[ok, 5],
                sigma=z[ok, 6] / np.sqrt(z[ok, 5]),
            )
    else:
        # Из SfM доступны треки и камеры, но не полный список факторов оптимизации.
        ids = b["ids"]
        ok = np.diff(ids) == (8 if site == "court" else 2)
        lines(
            "граф/позы/порядок_съёмки",
            np.stack([b["cams"][:-1][ok], b["cams"][1:][ok]], 1),
            BLUE,
            rad,
        )
    v, tr = b["view"], b["track"]
    inc = sparse.csr_matrix(
        (np.ones(len(tr)), (v, tr)), shape=(len(b["ids"]), tr.max() + 1)
    )
    shared = (inc @ inc.T).toarray()
    den = np.sqrt(shared.diagonal().clip(1))
    score = shared / den[:, None] / den[None, :]
    np.fill_diagonal(score, 0)
    i = np.arange(len(score))
    j = score.argmax(1)
    keep = score[i, j] > 0
    i, j = i[keep], j[keep]
    lines(
        "граф/видимость/косинус",
        b["cams"][np.c_[i, j]],
        PURPLE,
        rad,
        first=b["ids"][i],
        second=b["ids"][j],
        weight=score[i, j],
        shared=shared[i, j],
    )
    dots(
        "граф/видимость/камеры",
        b["cams"],
        WHITE,
        rad * 2,
        frame_id=b["ids"],
        features=np.diff(inc.indptr),
    )
    ids, first, count = np.unique(tr, return_index=True, return_counts=True)
    dots(
        "ориентиры/RootSIFT",
        b["xyz"][first],
        GOLD,
        rad * 0.9,
        track=ids,
        observations=count,
        first_frame=b["ids"][v[first]],
    )
    m = np.load(p / "surface.npz")
    dots("плотность/вершины_TSDF", m["v"], m["color"], 0.018)
    return b
