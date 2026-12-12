"""Инженерная запись Atlas. Приведение к метрам только в диагностике."""

import json
import sys

import numpy as np
import rerun as rr
import rerun.blueprint as bp

sys.path.append(".lab/envs/local-matching/lib/python3.12/site-packages")
from common import D, K, apply, name, rgb, sim3

E = D / "eval"
PLAN = np.load(E / "plan.npz")
GT = PLAN["poses"][:, :3]
DATA = dict(np.load(D / "clean/sparse.npz"))
POSE = dict(np.load(D / "bridge_pix/sparse.npz"))
VALID = POSE["valid"]
ANCHOR = POSE["anchor"]
IDS = POSE["ids"]
T = POSE["T"]
TR = sim3(T[ANCHOR, :, 3], GT[IDS[ANCHOR]])
S, R, _ = TR
C = apply(T[:, :, 3], TR)
BLUE = (40, 111, 205)
TEAL = (0, 147, 135)
GOLD = (231, 145, 32)
RED = (217, 56, 71)
INK = (42, 56, 80)
GRAY = (135, 151, 166)
WHITE = (244, 247, 249)


def scene(title, paths, top=True):
    lo, hi = np.percentile(GT, [0, 100], axis=0)
    aim = (lo + hi) * 0.5
    span = max(hi - lo) * 0.95
    eye = bp.EyeControls3D(
        position=aim + span * np.array([0, 0, 1.3] if top else [0.33, -1, 0.87]),
        look_target=aim,
        eye_up=[0, 1, 0] if top else [0, 0, 1],
    )
    return bp.Spatial3DView(
        name=title,
        origin="/map",
        contents=["+ /map/" + s + "/**" for s in paths.split()],
        eye_controls=eye,
        background=WHITE,
        line_grid=False,
    )


def panel(root, title):
    return bp.Spatial2DView(origin="/" + root, name=title, background=WHITE)


def note(root, title):
    return bp.TextDocumentView(origin="/" + root, name=title)


def layout():
    return bp.Blueprint(
        bp.Tabs(
            bp.Horizontal(
                scene("Pi3X и опорные камеры · м", "cloud track added camera", False),
                bp.Vertical(
                    panel("frame", "RGB · треки RootSIFT"),
                    panel("pred", "Уточнённая глубина · м"),
                    note("detail", "Диагностика"),
                    row_shares=[1, 1, 0.54],
                ),
                column_shares=[2, 1],
                name="Карта",
            ),
            bp.Vertical(
                bp.Horizontal(
                    scene("Motion · RootSIFT", "truth loops"),
                    scene("Слияние и фильтр", "truth track added camera"),
                ),
                bp.TimeSeriesView(
                    origin="/error", name="Ошибка центра после одного совмещения · м"
                ),
                row_shares=[3, 1],
                name="Деформация",
            ),
            bp.Horizontal(
                scene("Pi3X · цепочка", "truth chain_pix"),
                scene("VGGT-SLAM · без петель", "truth sl4"),
                scene("VGGT-SLAM · проверенные пары", "truth sl4loops"),
                name="Дрейф",
            ),
            bp.Horizontal(
                scene("Опоры SfM", "truth track"),
                scene("Мосты Pi3X", "truth track added"),
                scene("Резерв MASt3R-SLAM", "truth track added retry"),
                name="Разрывы",
            ),
            bp.Horizontal(
                scene("До поправки", "raw camera"),
                scene("Поправка и ≥ 3 подтверждения", "checked camera"),
                name="Свободное пространство",
            ),
            bp.Horizontal(
                scene("Места и переходы", "edges nodes suggested camera"),
                scene("Совместная видимость ≥ 25 треков", "visual nodes"),
                name="Граф",
            ),
            bp.Horizontal(
                scene("Ошибки запросов · м", "truth failures probe"),
                bp.Vertical(
                    panel("query", "Независимый RGB"),
                    panel("stress", "Парное искажение"),
                    note("answer", "Оценка места"),
                ),
                column_shares=[2, 1],
                name="Локализация",
            ),
            bp.Vertical(
                bp.Horizontal(
                    panel("before", "Pi3X · масштаб по опорам"),
                    panel("pred", "Поправка по дальности"),
                    panel("target", "Контрольная Z"),
                ),
                bp.Horizontal(
                    panel("frame", "RGB"),
                    bp.TensorView(
                        origin="/diff", name="Абсолютная ошибка после поправки · м"
                    ),
                    note("detail", "Камера"),
                ),
                name="Глубина",
            ),
            bp.Horizontal(
                scene("Почти плоские опоры", "truth flatcase", False),
                bp.Vertical(
                    panel("suspect", "Запрос · все опоры"),
                    panel("suspect_ref", "Наиболее частый источник"),
                    note("suspect_text", "Статический пример отказа"),
                ),
                column_shares=[1.6, 1],
                name="Разбор отказа",
            ),
            note("legend", "Как читать запись"),
        )
    )


def dots(path, pts, col, size):
    if len(pts):
        rr.log("map/" + path, rr.Points3D(pts, colors=col, radii=size), static=True)


def lines(path, paths, col, size):
    if len(paths):
        rr.log(
            "map/" + path, rr.LineStrips3D(paths, colors=col, radii=size), static=True
        )


def cells(label, method):
    z = np.load(D / f"cells_{method}.npz")
    ref = np.load(E / "slice.npz")
    free, hit = z["votes"].T
    walls = ref["votes"][:, 1]
    truth = set(map(tuple, ref["xy"][(walls >= 2) & (walls >= ref["votes"][:, 0])]))
    xy = z["xy"]
    clear = (free >= 3) & (free > 4 * hit)
    danger = clear & np.array([tuple(p) in truth for p in xy])
    pts = apply(z["origin"] + xy @ z["B"][:, :2].T * z["pitch"], TR)
    dots(label + "/free", pts[clear & ~danger], (166, 217, 210), 0.085)
    dots(label + "/wall", pts[(hit >= 2) & (hit >= free)], INK, 0.105)
    dots(label + "/conflict", pts[danger] + [0, 0, 0.2], RED, 0.18)
    return int(danger.sum())


def geometry():
    rr.log("map", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    lines("truth", [GT], GRAY, 0.048)
    for tag, color in [
        ("loops", RED),
        ("chain_pix", GOLD),
        ("sl4", RED),
        ("sl4loops", BLUE),
    ]:
        a = np.load(E / f"{tag}_aligned.npz")
        dots(tag, a["center"], color, 0.103)
    dots("track", C[ANCHOR], BLUE, 0.095)
    dots("added", C[VALID & ~ANCHOR], GOLD, 0.155)
    retry = np.load(D / "retry/sparse.npz")
    extra = retry["valid"] & ~VALID
    dots("retry", apply(retry["T"][extra, :, 3], TR), (154, 63, 193), 0.25)
    graph = json.loads((D / "clean/topology.json").read_text())
    centers = apply(np.array(graph["centers"]), TR)
    rr.log(
        "map/nodes",
        rr.Points3D(
            centers,
            colors=INK,
            radii=0.19,
            labels=[str(i) for i in range(len(centers))],
            show_labels=True,
        ),
        static=True,
    )
    for key, path, color, width in [
        ("physical", "edges", TEAL, 0.067),
        ("inferred", "edges/gaps", GOLD, 0.04),
        ("visual", "visual", GRAY, 0.012),
    ]:
        lines(path, [centers[[i, j]] for i, j, _ in graph[key]], color, width)
    directions = []
    for i, _, a in graph["candidates"]:
        u = np.deg2rad(a)
        end = (
            centers[i]
            + np.array([np.cos(u), np.sin(u)])
            @ np.array(graph["basis"])[:, :2].T
            @ R
            * 0.6
        )
        directions.append([centers[i], end])
    lines("suggested", directions, RED, 0.025)
    cloud = []
    for j in np.flatnonzero(VALID):
        z = np.load(D / "z_refine_pix" / f"depth{IDS[j]:05}.npz")
        depth = z["z"].astype("f")
        conf = z["conf"].astype("f")
        y, x = np.mgrid[4:252:9, 4:336:9]
        ok = (depth[y, x] * S < 11) & (depth[y, x] > 0.01) & (conf[y, x] > 0.48)
        x, y = x[ok], y[ok]
        uv = (np.c_[x, y] + 0.5) / 0.7 - 0.5
        points = (
            np.c_[uv, np.ones(len(x))] @ np.linalg.inv(K).T * depth[y, x, None]
        ) @ T[j, :, :3].T + T[j, :, 3]
        ix, iy = np.rint(uv).astype(int).T
        cloud.append((apply(points, TR), rgb(IDS[j])[iy, ix]))
    points, colors = map(np.vstack, zip(*cloud))
    dots("cloud", points, colors, 0.028)
    raw = cells("raw", "pix_0")
    checked = cells("checked", "refine_pix_mv3")
    rr.log(
        "legend",
        rr.TextDocument(
            f"""# Atlas · {D.name}

Шкала листает пары независимых примеров. Кадр обследования выбран равномерно по сохранённым позам, запрос с тем же номером в записи пространственно с ним не связан.

* Серый путь — истина только для анализа. Синие точки — ядро SfM, янтарные — добавленные Pi3X камеры. Фиолетовые — резерв MASt3R-SLAM после раскрытия. В сравнении дрейфа все карты совмещены целиком.
* Срез на высоте камеры. Бирюзовый — свободная ячейка, тёмный — поверхность. Красный — конфликт с препятствием на отложенных лучах. Было {raw}, осталось {checked}. Не гарантия проезда.
* Граф. Зелёные связи — наблюдавшиеся переходы, янтарные включают достроенную позу. Красные штрихи — отсутствующие направления обзора. Видимость не задаёт путь.
* Запросы. Красные точки — отказы, оранжевые — ошибки места. Активная истинная позиция тёмная. Отрезки показывают ошибку Motion (красный) и Atlas (синий).
""",
            media_type=rr.MediaType.MARKDOWN,
        ),
        static=True,
    )


def example():
    flat = np.load(E / "flat_queries.npz")
    clean = np.load(E / "clean_queries.npz")
    select = np.flatnonzero(flat["valid"] & ~clean["valid"])
    if not len(select):
        return
    i = int(select[flat["err"][select].argmax()])
    pts = np.load(D / "flat" / f"support{i}.npy")
    ids, counts = np.unique(pts[:, 5], return_counts=True)
    ref = int(ids[counts.argmax()])
    mask = pts[:, 5] == ref
    rr.log("suspect", rr.EncodedImage(path=D / "queries" / name(i)), static=True)
    rr.log("suspect/all", rr.Points2D(pts[:, :2], colors=BLUE, radii=2), static=True)
    rr.log(
        "suspect/shared", rr.Points2D(pts[mask, :2], colors=GOLD, radii=3), static=True
    )
    rr.log("suspect_ref", rr.EncodedImage(path=D / "rgb" / name(ref)), static=True)
    rr.log(
        "suspect_ref/shared",
        rr.Points2D(pts[mask, 6:], colors=GOLD, radii=3),
        static=True,
    )
    xyz = apply(pts[:, 2:5], TR)
    p = flat["center"][i]
    gt = PLAN["queries"][i, :3]
    lines("flatcase/matches", [[p, x] for x in xyz], BLUE, 0.012)
    lines("flatcase/error", [[p, gt]], RED, 0.09)
    dots("flatcase/plane", xyz, GOLD, 0.085)
    dots("flatcase/true", [gt], TEAL, 0.32)
    dots("flatcase/estimate", [p], RED, 0.27)
    rr.log(
        "suspect_text",
        rr.TextDocument(
            f"Запрос {i} · эталон {ref}\nОпор {len(pts)}, из этого кадра {mask.sum()} (золотые).\nБез фильтра ошибка XY {flat['err'][i]:.3f} м.\nИстина зелёная, отклонённая поза красная."
        ),
        static=True,
    )


def run():
    rr.init("atlas_" + D.name, strict=True)
    rr.save(D / "atlas.rrd", default_blueprint=layout())
    geometry()
    example()
    q = PLAN["queries"][:, :3]
    results = {k: dict(np.load(E / f"{k}_queries.npz")) for k in ["loops", "clean"]}
    a = results["clean"]
    dots("failures/rejected", q[~a["valid"]], RED, 0.17)
    dots("failures/boundary", q[a["valid"] & (a["pred"] != a["target"])], GOLD, 0.2)
    errors = {}
    for tag, col in [("loops", RED), ("bridge_pix", BLUE)]:
        data = np.load(E / f"{tag}_aligned.npz")
        errors[tag] = dict(zip(data["ids"], data["error"], strict=True))
        rr.log("error/" + tag, rr.SeriesLines(colors=col, names=tag), static=True)
    use = np.flatnonzero(VALID)
    for k, j in enumerate(use[np.linspace(0, len(use) - 1, len(q), dtype=int)]):
        i = IDS[j]
        rr.set_time("пример", sequence=k)
        rr.log("map/camera", rr.Transform3D(translation=C[j], mat3x3=R.T @ T[j, :, :3]))
        rr.log(
            "map/camera",
            rr.Pinhole(
                image_from_camera=K,
                resolution=[480, 360],
                image_plane_distance=0.93,
                color=BLUE if ANCHOR[j] else GOLD,
            ),
        )
        rr.log("frame", rr.EncodedImage(path=D / "rgb" / name(i)))
        obs = DATA["ids"][DATA["view"]] == i
        rr.log("frame/tracks", rr.Points2D(DATA["uv"][obs], colors=BLUE, radii=1.5))
        gt = np.load(E / "z" / f"{i:05}.npy").astype("f")
        for path, tag in [("before", "pix"), ("pred", "refine_pix"), ("target", None)]:
            z = (
                gt
                if not tag
                else np.load(D / ("z_" + tag) / f"depth{i:05}.npz")["z"].astype("f") * S
            )
            rr.log(
                path,
                rr.DepthImage(z, meter=1.0, depth_range=[0, 14], colormap="Viridis"),
            )
            if path == "pred":
                y, x = np.mgrid[:252, :336]
                diff = abs(
                    z - gt[((y + 0.5) / 0.7).astype(int), ((x + 0.5) / 0.7).astype(int)]
                )
                rr.log("diff", rr.Tensor(np.clip(diff, 0, 1), value_range=[0.0, 1.0]))
        for tag, d in errors.items():
            if i in d:
                rr.log("error/" + tag, rr.Scalars(float(d[i])))
        rr.log(
            "detail",
            rr.TextDocument(
                f"Кадр {i} · {'SfM' if ANCHOR[j] else 'мост Pi3X'}\nНаблюдений RootSIFT  {obs.sum()}\nОшибка центра  {np.linalg.norm(C[j] - GT[i]) * 100:.1f} см"
            ),
        )
        rr.log("query", rr.EncodedImage(path=D / "queries" / name(k)))
        rr.log("stress", rr.EncodedImage(path=D / "stress" / name(k)))
        rr.log("map/probe", rr.Clear(recursive=True))
        rr.log("map/probe/gt", rr.Points3D([q[k]], colors=INK, radii=0.29))
        msg = [f"Запрос {k} · место {a['target'][k]}"]
        for tag, color in [("loops", RED), ("clean", BLUE)]:
            d = results[tag]
            if not d["valid"][k]:
                msg.append(tag + " · отказ")
                continue
            p = d["center"][k]
            rr.log(
                "map/probe/" + tag,
                rr.LineStrips3D([[q[k], p]], colors=color, radii=0.08),
            )
            msg.append(f"{tag} · место {d['pred'][k]} · {d['err'][k]:.3f} м")
        rr.log("answer", rr.TextDocument("\n".join(msg)))
    rr.disconnect()


if __name__ == "__main__":
    run()
