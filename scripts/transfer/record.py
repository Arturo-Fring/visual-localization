"""Инженерный разбор. Контрольные координаты появляются только после принятия решения."""

import json
import sys

# Среда Rerun берёт OpenCV и SciPy из прежних локальных окружений.
sys.path.extend(
    [
        ".lab/envs/cpu-geometry/lib/python3.12/site-packages",
        ".lab/envs/local-matching/lib/python3.12/site-packages",
    ]
)

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as bp
from boundary import BANK
from evaluate_transfer import alignment, load_replay
from geometry import Scene
from inspect_graph import (
    amber,
    blue,
    graph,
    gray,
    ink,
    matching,
    paper,
    red,
    teal,
    text,
    xyz,
)
from workspace import KNOWN, ROOT, clips

BASE = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "metric")


def layout(maps):
    def world(group, s, name):
        m = maps[s]
        path = np.argwhere(m.lab >= 0) * 0.1 + m.f["origin"]
        mid = np.r_[path.mean(0), 0]
        eye = bp.EyeControls3D(
            position=mid + [0, 0, np.ptp(path, axis=0).max() * 1.45],
            look_target=mid,
            eye_up=[0, 1, 0],
        )
        return bp.Spatial3DView(
            origin="/" + group + "/" + s,
            name=s + " · " + name,
            eye_controls=eye,
            background=paper,
            line_grid=False,
        )

    def pair(group, name):
        return bp.Horizontal(*(world(group, s, name) for s in KNOWN))

    def note(s, name):
        return bp.TextDocumentView(origin="/" + s, name=name)

    def plot(s, name):
        return bp.TimeSeriesView(origin="/" + s, name=name)

    def rgb():
        return bp.Spatial2DView(
            origin="/matches", name="Запрос и опора исходного Lattice", background=paper
        )

    return bp.Blueprint(
        bp.Tabs(
            bp.Vertical(
                bp.Horizontal(
                    pair("track", "гипотезы"),
                    note("decision", "Решение"),
                    column_shares=[3, 1],
                ),
                bp.Horizontal(rgb(), plot("confidence", "Оценки кандидата и отказ")),
                row_shares=[2, 1],
                name="01   Локализация",
            ),
            bp.Horizontal(
                bp.Vertical(rgb(), note("support", "Соответствия лидера Lattice")),
                bp.Vertical(
                    note("ranking", "Конкурирующие решения"),
                    bp.Spatial2DView(
                        origin="/chain",
                        name="Генеалогия PnP · 4 кадра",
                        background=paper,
                    ),
                    plot("mass", "Масса карты и пустой гипотезы"),
                ),
                name="02   Проверка гипотез",
            ),
            bp.Vertical(
                pair("cloud", "измеренная глубина и цвет"),
                pair("drift", "Motion и два обхода"),
                name="03   Реконструкция",
            ),
            bp.Vertical(
                pair("field", "прогноз по направлениям"),
                pair("paths", "план и контрольный просвет"),
                name="04   Обследование и путь",
            ),
            bp.Horizontal(
                note("guide", "Легенда"),
                note("stats", "Проверка решений"),
                name="05   События",
            ),
        )
    )


def rgbd(s, m):
    src = ROOT / "atlas" / s
    K = np.load(src / "K.npy")
    y, x = np.mgrid[4:360:14, 4:480:14]
    rays = np.stack([x, y, np.ones_like(x)], 2) @ np.linalg.inv(K).T
    points = []
    colors = []
    for k in range(0, len(m.refs), 4):
        stem = f"{m.f['ids'][k]:05}"
        z = np.load(src / "depth" / (stem + ".npy"))[y, x] * 0.001
        p = rays * z[:, :, None] @ m.f["rot"][k].T + m.f["xyz"][k]
        keep = (z > 0.2) & (z < 8) & (p[:, :, 2] < 1.4) & (p[:, :, 2] > -0.61)
        points.append(p[keep])
        colors.append(cv2.imread(str(src / "rgb" / (stem + ".png")))[y, x, ::-1][keep])
    rr.log(
        "cloud/" + s + "/rgbd",
        rr.Points3D(np.vstack(points), colors=np.vstack(colors), radii=0.025),
        static=True,
    )


def static(s, m):
    h = BASE / "topology" / s
    r, t, _ = alignment(BASE, s)
    origin = m.f["origin"]
    rgbd(s, m)
    gt = np.load(ROOT / "atlas" / s / "eval/survey.npy")
    actual = (gt[:, :2] - t) @ r.T
    drift = "drift/" + s + "/"
    for name, color, pts, z in [
        ("контроль", ink, actual, 0),
        ("согласование", teal, m.refs, 0.1),
    ]:
        rr.log(
            drift + name,
            rr.LineStrips3D(
                [xyz(a, z) for a in np.array_split(pts, 2)], colors=color, radii=0.035
            ),
            static=True,
        )
    for version, color in [("motion", red), ("finite", blue)]:
        if version == "finite" and s == "office":
            continue
        root = ROOT / version
        q, b, _ = alignment(root, s)
        f = np.load(root / "topology" / s / "frame.npz")
        pred = (f["xyz"][:, :2] @ q + b - t) @ r.T
        rr.log(
            drift + version,
            rr.Points3D(xyz(pred, 0.2), colors=color, radii=0.055),
            static=True,
        )
    err = np.linalg.norm(m.refs - actual[m.f["ids"]], axis=1)
    bad = np.flatnonzero(err > 0.25)
    if len(bad):
        rr.log(
            drift + "ошибки",
            rr.LineStrips3D(
                [xyz([m.refs[j], actual[m.f["ids"][j]]], 0.3) for j in bad],
                radii=0.018,
                colors=amber,
            ),
            static=True,
        )
    edges = json.loads((h / "graph.json").read_text())["links"]
    route = [xyz(np.array(e["path"]) * 0.1 + origin, 0.06) for e in edges]
    for group in ("track", "paths"):
        rr.log(
            group + "/" + s + "/связи",
            rr.LineStrips3D(route, colors=ink, radii=0.018),
            static=True,
        )
    ij = np.argwhere(m.lab >= 0)
    color = np.array(
        [[211, 226, 240], [212, 237, 225], [242, 222, 215], [233, 227, 246]]
    )
    rr.log(
        "track/" + s + "/места",
        rr.Points3D(
            xyz(ij * 0.1 + origin, 0), colors=color[m.lab[tuple(ij.T)] % 4], radii=0.073
        ),
        static=True,
    )
    tab = np.load(BASE / "field" / s / "features.npz")
    n = int(tab["grid"])
    p = m.field[:n]
    pts = tab["centers"][:n, :2]
    pal = np.array(red) + (np.array(teal) - red) * p.mean(1)[:, None]
    rr.log(
        "field/" + s + "/среднее",
        rr.Points3D(xyz(pts, 0), colors=pal.astype("u1"), radii=0.2),
        static=True,
    )
    a = tab["angles"][p.argmax(1)]
    rr.log(
        "field/" + s + "/максимум",
        rr.Arrows3D(
            origins=xyz(pts, 0.1),
            vectors=xyz(np.c_[np.cos(a), np.sin(a)] * 0.19, 0),
            colors=ink,
            radii=0.012,
        ),
        static=True,
    )
    if s == "office":
        stations = np.load(BANK / "eval/plan.npz")["local"]
        for k, name, color in [(0, "повторы", blue), (2, "за_границей", amber)]:
            rr.log(
                "field/" + s + "/" + name,
                rr.Points3D(xyz(stations[k], 0.25), radii=0.16, colors=color),
                static=True,
            )
    path = "paths/" + s + "/"
    terrain = np.load(h / "terrain.npz")
    wall = (terrain["hit"] >= 2) & (terrain["hit"] >= terrain["support"])
    rr.log(
        path + "стены",
        rr.Points3D(xyz(np.argwhere(wall) * 0.1 + origin, 0), radii=0.06, colors=gray),
        static=True,
    )
    for name, color, z in [("plain", red, 0.1), ("margin", teal, 0.2)]:
        plan = np.load(h / (name + ".npz"))
        if len(plan["pairs"]):
            points = plan["ij"][: plan["offset"][1]] * 0.1 + origin
            rr.log(
                path + name,
                rr.LineStrips3D([xyz(points, z)], colors=color, radii=0.08),
                static=True,
            )


def record(split):
    folder = BASE / split
    maps = {s: Scene(s, root=BASE) for s in KNOWN}
    summary = json.loads((folder / "report.json").read_text())
    z = load_replay(folder)
    y = np.load(folder / "truth.npy")
    pred = np.load(folder / "predictions.npz")
    scores = np.load(folder / "scores.npz")["graph"]
    output = pred["guard"]
    issued = output[:, 5] >= 0.8
    good = (
        issued
        & (output[:, 0] == y[:, 0])
        & (output[:, 1] == y[:, 3])
        & (np.linalg.norm(output[:, 2:4] - y[:, 1:3], axis=1) <= 0.25)
    )
    rr.init("transfer_" + BASE.name + "_" + split, strict=True)
    rr.save(folder / "view.tmp.rrd", default_blueprint=layout(maps))
    for s, m in maps.items():
        static(s, m)
    for key, color in [("office", blue), ("apartment_0", teal), ("null", red)]:
        rr.log("mass/" + key, rr.SeriesLines(colors=color, widths=2), static=True)
    for key, color in [
        ("graph", blue),
        ("guard", teal),
        ("error", red),
        ("frozen", amber),
    ]:
        rr.log("confidence/" + key, rr.SeriesLines(colors=color, widths=2), static=True)
    text(
        "guide",
        "Каждые 120 кадров независимый старт. Оранжевый — контроль, синий — гипотезы Lattice, бирюза — принято guard. Отсутствие точки при отказе намеренно. На графе сверху Office, снизу Replica. Справа текущий такт. Размер кодирует массу Lattice. Лучи ведут к наиболее частой опоре лидера Lattice.\n\nРеконструкция. Чёрный обход генератора, красный исходный Motion, бирюза — используемая карта, синий исправленный Motion. Жёлтые отрезки — сдвиг более 25 см.\n\nПоле. Зелёный означает высокий прогноз, стрелка указывает максимум. Синие станции у повторов, жёлтые за_границей. На схеме путей красный и бирюзовый — самые длинные найденные маршруты без запаса и с запасом. Концы могут различаться.\n\n"
        + (
            "В frontier все 10 проходов пересекают окрестности границы Office. Пустая карта Replica позволяет видеть ложные гипотезы."
            if split == "frontier"
            else "Перенос на кадре 43, заслонка на 413–427. В test сравните 1082–1087, 1744–1748 и 1793–1799."
        ),
        True,
    )
    text(
        "stats",
        "Совместный успех / грубая ошибка / ответ вне маски\n\n"
        + "\n".join(
            f"{k}    {v['joint']} / {v['gross']} / {v['off']}"
            for k, v in summary["methods"].items()
        ),
        True,
    )
    times = np.cumsum(z["dt"])
    for c, block in enumerate(clips(split)):
        log = json.loads((folder / f"clip{c:02}.json").read_text())
        history = []
        for a, (site, k) in enumerate(block):
            i = c * 120 + a
            rr.set_time("кадр", sequence=i)
            rr.set_time("секунды", duration=float(times[i]))
            m = z["m"][i]
            w = z["w"][i]
            valid = np.flatnonzero(m[:, 0] > 0)
            nodes = [
                {
                    "site": KNOWN[int(m[j, 1])],
                    "age": m[j, 6],
                    "parent": log[a]["parent"][j],
                }
                for j in valid
            ]
            history = (history + [(nodes, w)])[-4:]
            graph(history, KNOWN)
            for b, s in enumerate(KNOWN):
                rr.log("mass/" + s, rr.Scalars(w[m[:, 1] == b].sum()))
                prefix = "track/" + s + "/"
                rr.log(prefix + "такт", rr.Clear(recursive=True))
                idx = valid[m[valid, 1] == b]
                if len(idx):
                    rr.log(
                        prefix + "такт/кандидаты",
                        rr.Points3D(
                            xyz(m[idx, 2:4], 0.15),
                            colors=blue,
                            radii=0.07 + 0.35 * np.sqrt(w[idx]),
                        ),
                    )
                if y[i, 0] == b:
                    rr.log(
                        prefix + "такт/контроль",
                        rr.Points3D(
                            xyz(y[i : i + 1, 1:3], 0.3), radii=0.2, colors=amber
                        ),
                    )
                if issued[i] and output[i, 0] == b:
                    rr.log(
                        prefix + "такт/выдача",
                        rr.Points3D(
                            xyz(output[i : i + 1, 2:4], 0.45),
                            radii=0.14,
                            colors=teal if good[i] else red,
                        ),
                    )
            rr.log("mass/null", rr.Scalars(z["null"][i]))
            for name in ("graph", "guard", "frozen"):
                rr.log("confidence/" + name, rr.Scalars(pred[name][i, 5]))
            rr.log("confidence/error", rr.Scalars(float(issued[i] and not good[i])))
            j = z["j"][i]
            matching(
                ROOT / split / site / "rgb" / f"{k:05}.png",
                log[a]["lead"],
                maps[KNOWN[int(m[j, 1])]],
                BASE,
            )
            reason = (
                "Принято"
                if issued[i]
                else "Нет геометрии"
                if not len(valid)
                else "Визуальный конфликт"
                if scores[i].max() >= 0.8
                else "Нет уверенного адреса"
            )
            addr = (
                f"{KNOWN[int(output[i, 0])]} / {int(output[i, 1])}"
                if issued[i]
                else "—"
            )
            text(
                "decision",
                f"Кадр {i} · Δt {z['dt'][i]:.2f} с\nКонтроль {site} / {int(y[i, 3])}\n\n{reason}\nАдрес {addr}\n\nГипотез {len(valid)}\nИсходный Lattice {z['confidence'][i]:.3f}\nГраф {scores[i].max():.3f}\nПосле проверки {output[i, 5]:.3f}",
            )
            text(
                "ranking",
                "Масса  Оценка  Карта / адрес   Инлайеры  Возраст\n"
                + "\n".join(
                    f"{w[j]:.3f}   {scores[i, j]:.3f}   {KNOWN[int(m[j, 1])]} / {int(m[j, 4])}     {int(m[j, 0])}    {int(m[j, 6])}"
                    for j in valid[np.argsort(-scores[i, valid])[:8]]
                ),
            )
        print(split, c, flush=True)
    rr.disconnect()
    (folder / "view.tmp.rrd").replace(folder / "analysis.rrd")


if __name__ == "__main__":
    record(sys.argv[1])
