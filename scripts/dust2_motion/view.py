"""Три нативные записи Rerun. Метрические оси только для независимой диагностики."""

import json
import sys
from collections import Counter

import numpy as np
import rerun as rr
import rerun.blueprint as bp

sys.path.append(".lab/envs/local-matching/lib/python3.12/site-packages")
from common import D, K, apply, name
from evaluate import A, align, inputs, rotation, truth

BLUE = (65, 129, 160)
OCHRE = (205, 147, 72)
RED = (191, 77, 66)
GRAY = (126, 134, 143)
INK = (48, 60, 74)
LIGHT = (187, 198, 205)
WHITE = (242, 243, 243)
TR = align("loops")[0]
S, R, _ = TR
DATA = dict(np.load(D / "loops/sparse.npz"))
T = DATA["T"]
IDS = DATA["ids"]
OK = DATA["valid"]
CENTERS = apply(T[:, :, 3], TR)


def scene(title, paths, top=False):
    eye = bp.EyeControls3D(
        position=[-5, -8, 30] if top else [6, -32, 23],
        look_target=[-5, -8, 1],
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


def note(body):
    rr.log(
        "readme", rr.TextDocument(body, media_type=rr.MediaType.MARKDOWN), static=True
    )


def camera(path, center, r, col, scale=0.65):
    rr.log(path, rr.Transform3D(translation=center, mat3x3=r))
    rr.log(
        path,
        rr.Pinhole(
            image_from_camera=K,
            resolution=[480, 360],
            image_plane_distance=scale,
            color=col,
        ),
    )


def geometry():
    rr.log("map", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    cloud = np.load(D / "surface.npz")
    rr.log(
        "map/surface",
        rr.Points3D(apply(cloud["xyz"], TR), colors=cloud["rgb"], radii=0.047),
        static=True,
    )
    _, ix = np.unique(DATA["track"], return_index=True)
    p = apply(DATA["xyz"][ix], TR)
    inside = (
        (p[:, 2] < 10)
        & (p[:, 2] > -2)
        & (np.linalg.norm(p[:, :2] - [-5, -8], axis=1) < 25)
    )
    rr.log("map/sparse", rr.Points3D(p[inside], colors=GRAY, radii=0.023), static=True)
    for i, seq in enumerate(
        np.split(
            np.flatnonzero(OK), np.flatnonzero(np.diff(np.flatnonzero(OK)) > 1) + 1
        )
    ):
        if len(seq) > 1:
            rr.log(
                f"map/path/{i}",
                rr.LineStrips3D([CENTERS[seq]], colors=BLUE, radii=0.028),
                static=True,
            )
    rr.log(
        "map/cameras",
        rr.Arrows3D(
            origins=CENTERS[OK],
            vectors=(T[OK, :, 2] @ R) * 0.42,
            colors=INK,
            radii=0.013,
        ),
        static=True,
    )


def layers():
    cfg = json.loads((D / "topology.json").read_text())
    seeds = CENTERS[np.searchsorted(IDS, cfg["seed_ids"])].copy()
    seeds[:, 2] = 0.8
    rr.log(
        "map/places",
        rr.Points3D(
            seeds,
            colors=INK,
            radii=0.16,
            labels=[str(i) for i in range(len(seeds))],
            show_labels=True,
        ),
        static=True,
    )
    for tag in ["physical", "visual"]:
        edges = cfg[tag]
        rr.log(
            "map/" + tag,
            rr.LineStrips3D(
                [seeds[[a, b]] for a, b, _ in edges],
                colors=BLUE if tag == "physical" else GRAY,
                radii=0.045
                if tag == "physical"
                else [0.006 + 0.025 * min(w, 200) / 200 for a, b, w in edges],
            ),
            static=True,
        )
    B = np.array(cfg["basis"])
    rays = []
    for i, j, angle in cfg["candidates"]:
        y = np.deg2rad(angle)
        rays.append(np.array([np.cos(y), np.sin(y), 0]) @ B.T @ R)
    rr.log(
        "map/missing",
        rr.Arrows3D(
            origins=[seeds[i] for i, _, _ in cfg["candidates"]],
            vectors=rays,
            colors=OCHRE,
            radii=0.018,
        ),
        static=True,
    )
    ref = np.load(D / "eval/target.npz")
    a, b = ref["votes"].T
    walls = set(map(tuple, ref["xy"][(b >= 2) & (b >= a)]))
    for variant, tag in [
        ("pix_layer_0.45", "normal"),
        ("pix_layer_0.7", "strict"),
        ("pi_layer_0.45", "pi"),
    ]:
        grid = np.load(D / f"grid_{variant}.npz")
        xy = grid["xy"]
        p = apply(grid["origin"] + xy @ grid["B"][:, :2].T * grid["pitch"], TR)
        p[:, 2] = 0
        a, b = grid["votes"].T
        free = (a >= 3) & (a > 4 * b)
        hit = (b >= 2) & (b >= a)
        wrong = free & np.array([tuple(v) in walls for v in xy])
        for key, sel, col, radius, z in [
            ("free", free, LIGHT, 0.078, 0),
            ("surface", hit, INK, 0.09, 0.04),
            ("conflict", wrong, RED, 0.17, 0.13),
        ]:
            rr.log(
                f"map/{tag}/{key}",
                rr.Points3D(p[sel] + [0, 0, z], colors=col, radii=radius),
                static=True,
            )


def survey():
    rr.init("dust2_motion_survey", strict=True)
    views = bp.Tabs(
        bp.Horizontal(
            scene("Реконструкция · м", "surface path current"),
            bp.Vertical(
                panel("frame", "RGB · треки SfM"),
                panel("pred", "Pi3X · оптическая глубина"),
                bp.TensorView(origin="/confidence", name="Pi3X · уверенность [0, 1]"),
                row_shares=[1, 1, 1],
            ),
            column_shares=[2.4, 1],
            name="Обследование",
        ),
        bp.Horizontal(
            scene("Треки · лучи активного вида", "sparse cameras current rays"),
            bp.Vertical(
                panel("frame", "Наблюдения"),
                bp.TextDocumentView(origin="/details", name="Камера"),
            ),
            name="Ориентиры",
            column_shares=[2, 1],
        ),
        bp.Horizontal(
            scene("Pi3X · порог 0,45", "normal path current", True),
            scene("Pi3X · порог 0,70", "strict path current", True),
            name="Свободное пространство",
        ),
        bp.Horizontal(
            scene("Переходы по времени", "places physical path", True),
            scene("Общие треки ≥25", "places visual", True),
            name="Графы",
        ),
        bp.Horizontal(
            scene("Секторы без кадров", "places normal missing", True),
            scene("Pi3 · порог 0,45", "pi path", True),
            name="Покрытие",
        ),
        bp.Vertical(
            scene(
                "Сравнение с траекторией симулятора", "reference accumulated path", True
            ),
            bp.TimeSeriesView(origin="/ate", name="Ошибка центра · м"),
            row_shares=[2.3, 1],
            name="Дрейф",
        ),
        bp.TextDocumentView(origin="/readme", name="Условия"),
        active_tab=0,
    )
    rr.save(D / "survey.rrd", default_blueprint=bp.Blueprint(views))
    geometry()
    layers()
    note("""Счётчик — номер кадра исходного потока, шаг 8. Синим показана одобренная часть траектории SfM. Серые стрелки — направления камер. Оранжевый фрустум — выбранный кадр. Пропуски соответствуют отбраковке скачков.

Светлые точки — свободные ячейки среза на уровне камеры. Тёмные — концы лучей. Красные — конфликт с поверхностью на отложенных лучах. Белый фон — нет решения. Проходимость корпуса не проверялась.

На графах линии обозначают отношения между номерами областей. Фактический проход показан ломаной. Оранжевые стрелки — сектора без оптических осей камер. Перекрытие полей зрения возможно.

На вкладке дрейфа серый — симулятор, синий — SfM, охра — цепочка Pi3X. Единицы получены при оценке. Pi3X совмещена без подгонки масштаба.""")
    gt = truth("loops")[IDS, :3]
    chain = np.load(D / "pix_chain/sparse.npz")
    estimated = apply(chain["T"][:, :, 3], align("pix_chain", True)[0])
    for key, c, col in [("reference", gt, GRAY), ("accumulated", estimated, OCHRE)]:
        rr.log("map/" + key, rr.LineStrips3D([c], colors=col, radii=0.025), static=True)
    for key, col in [("SfM", BLUE), ("Pi3X", OCHRE)]:
        rr.log("ate/" + key, rr.SeriesLines(colors=col, names=key), static=True)
    for j in np.flatnonzero(OK):
        i = IDS[j]
        rr.set_time("кадр", sequence=int(i))
        camera("map/current", CENTERS[j], R.T @ T[j, :, :3], OCHRE)
        idx = np.flatnonzero(DATA["view"] == j)
        rr.log("frame", rr.EncodedImage(path=D / "rgb" / name(i)))
        rr.log("frame/tracks", rr.Points2D(DATA["uv"][idx], colors=BLUE, radii=1.6))
        pts = apply(DATA["xyz"][idx], TR)
        rr.log(
            "map/rays",
            rr.LineStrips3D(
                [[CENTERS[j], p] for p in pts if np.linalg.norm(p - CENTERS[j]) < 14],
                colors=BLUE,
                radii=0.004,
            ),
        )
        with np.load(D / "pix_layer" / f"depth{i:05}.npz") as data:
            rr.log(
                "pred",
                rr.DepthImage(
                    data["z"].astype("f") * S,
                    meter=1.0,
                    depth_range=[0, 14],
                    colormap="Viridis",
                ),
            )
            rr.log(
                "confidence", rr.Tensor(data["conf"].astype("f"), value_range=[0, 1])
            )
        for key, c in [("SfM", CENTERS), ("Pi3X", estimated)]:
            rr.log("ate/" + key, rr.Scalars(float(np.linalg.norm(c[j] - gt[j]))))
        rr.log(
            "details",
            rr.TextDocument(
                f"Кадр {i}  ·  {len(idx)} опор\nМедиана длины трека {np.median(DATA['length'][idx]):.0f}\nМедиана ошибки репроекции {np.median(DATA['error'][idx]):.2f} px"
            ),
        )
    rr.disconnect()


def localization():
    from PIL import Image

    rr.init("dust2_motion_queries", strict=True)
    views = bp.Tabs(
        bp.Horizontal(
            scene("Запрос и опорные лучи", "sparse path current"),
            bp.Vertical(
                panel("query", "Запрос · инлаеры"),
                panel("ref", "Опорный вид · общие точки"),
                bp.TextDocumentView(origin="/details", name="Измерения"),
                row_shares=[1, 1, 0.54],
            ),
            column_shares=[2, 1],
            name="Локализация",
        ),
        bp.Vertical(
            panel("pair", "Запрос и вид с наибольшим числом общих опор"),
            bp.Horizontal(
                scene("Положение · м", "normal path current", True),
                bp.TextDocumentView(origin="/details", name="Измерения"),
            ),
            name="Соответствия",
        ),
        bp.Horizontal(
            scene("SfM и Anchor", "normal path current anchor", True),
            scene("Цепочка Pi3X", "normal path current/truth chain", True),
            name="Сравнение",
        ),
        bp.TextDocumentView(origin="/readme", name="Условия"),
        active_tab=0,
    )
    rr.save(D / "localization.rrd", default_blueprint=bp.Blueprint(views))
    geometry()
    layers()
    note("""Шаги 0–94 — независимые запросы fresh. Далее идут все 378 запросов test в границах эксперимента. Номер исходного изображения указан в измерениях.

Тёмная камера — симулятор. Синяя — восстановленная поза. Охра — опорный вид, на вкладке сравнения — другой метод. Красным отмечены расхождения более двух метров. В режиме отказа виден только запрос и его истинное положение.

В первой вкладке синим показаны все инлаеры запроса, охрой выделено подмножество из одного опорного кадра. На второй вкладке линии связывают координаты этих наблюдений. Метки мест для сравнения получены уже после локализации в общей системе Anchor.""")
    offset = 0
    for split in ["fresh", "test"]:
        gt, y, sel = inputs(split)
        poses = (
            np.load(D / "eval/fresh.npy")
            if split == "fresh"
            else np.array(
                [
                    [*t["center"], *np.deg2rad([t["yaw"], t["pitch"]])]
                    for t in json.loads((A / "test_truth.json").read_text())
                ]
            )
        )
        rot = rotation(poses)
        rows = json.loads((D / "loops" / f"safe_{split}.json").read_text())
        anchor = json.loads(
            (
                (D / "anchor_fresh.json")
                if split == "fresh"
                else A / "final_full_test.json"
            ).read_text()
        )
        chain = dict(np.load(D / "eval" / f"direct_safe_{split}.npz"))
        ev = dict(np.load(D / "eval" / f"loops_safe_{split}.npz"))
        for k, i in enumerate(sel):
            rr.set_time("запрос", sequence=offset + k)
            for path in [
                "map/current",
                "map/anchor",
                "map/chain",
                "query",
                "ref",
                "pair",
            ]:
                rr.log(path, rr.Clear(recursive=True))
            camera("map/current/truth", gt[i], rot[i], INK, 1)
            f = (
                D / "queries" / name(i)
                if split == "fresh"
                else A / "test" / f"{i:04}.png"
            )
            rr.log("query", rr.EncodedImage(path=f))
            for key, point in [
                ("anchor", anchor[i].get("center") if anchor[i]["n"] else None),
                ("chain", chain["pred"][i] if chain["valid"][i] else None),
            ]:
                if point is None:
                    continue
                rr.log("map/" + key, rr.Points3D([point], colors=OCHRE, radii=0.19))
                rr.log(
                    "map/" + key + "/delta",
                    rr.LineStrips3D([[gt[i], point]], colors=OCHRE, radii=0.037),
                )
            p = rows[i]
            body = f"{split} {i}  ·  место {y[i]}"
            if not p["n"]:
                rr.log("details", rr.TextDocument(body + "\nОтказ"))
                continue
            center = ev["pred"][i]
            err = ev["err"][i]
            col = BLUE if err <= 2 else RED
            camera("map/current/estimate", center, R.T @ np.array(p["R"]).T, col, 0.68)
            rr.log(
                "map/current/delta",
                rr.LineStrips3D([[gt[i], center]], colors=col, radii=0.047),
            )
            support = np.array(p["support"])
            j = int(Counter(support[:, 5]).most_common(1)[0][0])
            q = np.searchsorted(IDS, j)
            camera("map/current/ref", CENTERS[q], R.T @ T[q, :, :3], OCHRE, 0.48)
            hit = support[support[:, 5] == j]
            pts = apply(support[:, 2:5], TR)
            rr.log("map/current/inliers", rr.Points3D(pts, colors=col, radii=0.074))
            rr.log(
                "map/current/rays",
                rr.LineStrips3D([[center, x] for x in pts], colors=col, radii=0.005),
            )
            rr.log("query/all", rr.Points2D(support[:, :2], colors=BLUE, radii=2))
            rr.log("query/shared", rr.Points2D(hit[:, :2], colors=OCHRE, radii=3))
            ref = D / "rgb" / name(j)
            rr.log("ref", rr.EncodedImage(path=ref))
            rr.log("ref/shared", rr.Points2D(hit[:, 6:], colors=OCHRE, radii=3))
            with Image.open(f) as left, Image.open(ref) as right:
                rr.log(
                    "pair",
                    rr.Image(np.hstack([np.asarray(left), np.asarray(right)])).compress(
                        jpeg_quality=92
                    ),
                )
            ends = hit[:, 6:] + [480, 0]
            rr.log(
                "pair/links",
                rr.LineStrips2D(
                    np.stack([hit[:, :2], ends], 1), colors=OCHRE, radii=0.65
                ),
            )
            rr.log(
                "pair/points",
                rr.Points2D(np.vstack([hit[:, :2], ends]), colors=BLUE, radii=2),
            )
            rr.log(
                "details",
                rr.TextDocument(
                    body
                    + f" → {ev['out'][i]}\nОшибка XY {err:.3f} м  ·  {p['err']:.2f} px\n{p['n']} инлаеров  ·  {len(hit)} из кадра {j}"
                ),
            )
        offset += len(sel)
    rr.disconnect()


def drive():
    rr.init("dust2_motion_drive", strict=True)
    views = bp.Tabs(
        bp.Vertical(
            bp.Horizontal(
                scene("Области и проходы", "places physical normal run active", True),
                bp.Vertical(
                    panel("rgb", "Вид камеры"),
                    bp.TextDocumentView(origin="/details", name="Решение"),
                    row_shares=[3, 1],
                ),
                column_shares=[2, 1],
            ),
            bp.TimeSeriesView(origin="/support", name="Число опор PnP · 0 при отказе"),
            row_shares=[4, 1],
            name="Проходы",
        ),
        bp.Horizontal(
            scene("Траектория обследования и запрос", "surface path run active"),
            panel("rgb", "RGB"),
            name="Геометрия",
            column_shares=[2, 1],
        ),
        bp.TextDocumentView(origin="/readme", name="Условия"),
        active_tab=0,
    )
    rr.save(D / "drive.rrd", default_blueprint=bp.Blueprint(views))
    geometry()
    layers()
    note("""Четыре прохода. Шкала общая, состояние локализатора независимо. Тёмным отмечено истинное положение, синим — принятая поза, охрой — выбор соседнего места, красным — отказ. Цветные точки на всей линии прохода показывают результаты по кадрам.

Метки — номера областей собственной карты. Оценщик сравнивает два ближайших центра областей по горизонтали в системе симулятора. Малый зазор означает близость к границе. Синие линии переходов показывают соседство, без гарантии прямого проезда.""")
    rr.log("support/count", rr.SeriesLines(colors=BLUE, names="Инлаеры"), static=True)
    cfg = json.loads((D / "topology.json").read_text())
    seeds = truth("loops")[cfg["seed_ids"], :2]
    offset = 0
    for run in range(4):
        rows = [
            json.loads(line)
            for line in (D / f"pass{run}.jsonl").read_text().splitlines()
        ]
        gt = np.load(D / "eval" / f"pass{run}.npz")["poses"]
        rot = rotation(gt)
        dist = np.linalg.norm(gt[:, None, :2] - seeds, axis=-1)
        target = dist.argmin(1)
        gap = np.diff(np.sort(dist, axis=1)[:, :2], axis=1).ravel()
        colors = [
            RED if not p["n"] else BLUE if p["place"] == t else OCHRE
            for p, t in zip(rows, target, strict=True)
        ]
        for i, p in enumerate(rows):
            rr.set_time("кадр", sequence=i + offset)
            if i == 0:
                rr.log("map/run", rr.Points3D(gt[:, :3], colors=colors, radii=0.066))
            rr.log("map/active", rr.Clear(recursive=True))
            camera("map/active/truth", gt[i, :3], rot[i], INK, 1)
            rr.log("rgb", rr.EncodedImage(path=D / f"pass{run}" / name(i)))
            rr.log("support/count", rr.Scalars(p["n"]))
            msg = f"Проход {run}, кадр {i}  ·  область {target[i]}\nРазность расстояний до центров {gap[i]:.3f} м\n"
            if p["n"]:
                c = apply(np.array(p["center"]), TR)
                camera("map/active/pose", c, R.T @ np.array(p["R"]).T, colors[i], 0.67)
                msg += f"Ответ {p['place']}  ·  {p['n']} опор  ·  ошибка XY {np.linalg.norm(c[:2] - gt[i, :2]):.3f} м"
            else:
                msg += "Отказ"
            rr.log("details", rr.TextDocument(msg))
        offset += len(rows)
    rr.disconnect()


if __name__ == "__main__":
    {"survey": survey, "localization": localization, "drive": drive}[sys.argv[1]]()
