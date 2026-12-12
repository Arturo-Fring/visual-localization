"""Интерактивная запись диагностики. Контрольные слои доступны только здесь и оценщику."""

import colorsys
import json
import sys

import numpy as np
import rerun as rr
import rerun.blueprint as bp
from sweep_check import checked_sweep

sys.path.append(".lab/envs/local-matching/lib/python3.12/site-packages")
import cv2
from common import D, K, name, rgb
from frame import H, Map, depth, next_cells, rays

m = Map()
z = dict(np.load(H / "regions.npz"))
a = dict(np.load(H / "shots.npz"))
g = json.loads((H / "graph.json").read_text())
ink = (29, 50, 78)
teal = (0, 148, 128)
amber = (225, 137, 19)
blue = (35, 105, 222)
red = (216, 49, 71)
gray = (210, 220, 229)
snow = (247, 249, 251)
mask = z["labels"] >= 0
xy = m.xy
lo, hi = xy[mask].min(0), xy[mask].max(0)
aim = np.r_[(lo + hi) / 2, 0]
span = max(hi - lo)


def scene(title, paths, tilt=False):
    eye = bp.EyeControls3D(
        position=aim + span * np.array([0.22, -0.86, 0.75] if tilt else [0, 0, 1.32]),
        look_target=aim,
        eye_up=[0, 0, 1] if tilt else [0, 1, 0],
    )
    return bp.Spatial3DView(
        name=title,
        origin="/map",
        contents=["+ /map/" + s + "/**" for s in paths.split()],
        eye_controls=eye,
        background=snow,
        line_grid=False,
    )


def panel(root, title):
    return bp.Spatial2DView(origin="/" + root, name=title, background=snow)


def note(root, title):
    return bp.TextDocumentView(origin="/" + root, name=title)


def layout():
    def tab(title, main, *side):
        return bp.Horizontal(
            main, bp.Vertical(*side), column_shares=[2.15, 1], name=title
        )

    return bp.Blueprint(
        bp.Tabs(
            tab(
                "01  Места",
                scene(
                    "Границы мест и проверяемые переходы",
                    "places border edges nodes bad",
                ),
                scene("Крупные области", "parents"),
                note("structure", "Устройство графа"),
            ),
            tab(
                "02  Реконструкция",
                scene("Atlas · локальные метры", "cloud camera landmarks", True),
                panel("source", "Исходный RGB и треки"),
                panel("depth", "Глубина Pi3X"),
                note("features", "Опорный кадр"),
            ),
            tab(
                "03  Маршрут",
                scene(
                    "Путь Дейкстры и проверка габаритов",
                    "base edges nodes route bad conflicts",
                ),
                scene("Красный · ложный проезд   |   серый · пропуск", "validation"),
                note("planning", "Аудит физической модели"),
            ),
            tab(
                "Проверка ребра",
                closeup(),
                panel("witness", "Ближайшая камера Atlas"),
                note("conflict", "Источник риска"),
            ),
            tab(
                "04  Обследование",
                scene("Направления досъёмки", "base anchors suggestions current"),
                panel("before", "До поворота"),
                panel("after", "Рекомендованный ракурс"),
                note("utility", "Покрытие наблюдениями"),
            ),
            tab(
                "05  Локализация",
                scene("Контрольный путь и оценки", "places border trail estimate"),
                panel("query", "Новый RGB"),
                panel("retrieved", "Лучший эталон SALAD"),
                note("answer", "Текущий кадр"),
            ),
            tab(
                "06  Неопределённость",
                scene("Масса фильтра SALAD по местам", "base posterior truth"),
                scene(
                    "Красный · отрицательный отрыв от чужого места", "base ambiguity"
                ),
                note("confidence", "Диагностика неоднозначности"),
            ),
            bp.Horizontal(
                note("physical_report", "Проходимость и маршруты"),
                note("visual_report", "Распознавание и досъёмка"),
                name="07  Проверки",
            ),
        )
    )


def focus():
    stats = json.loads((H / "eval/swept.json").read_text())["graph"]
    fails = stats["failures"]
    a, b, n = (
        max(fails, key=lambda item: item[2])
        if fails
        else (g["links"][0]["a"], g["links"][0]["b"], 0)
    )
    edge = next(t for t in g["links"] if (t["a"], t["b"]) == (a, b))
    p = at(edge["path"], 0.25)
    code = np.load(H / "eval/physical.npz")["code"]
    ix = np.flatnonzero(code[tuple(np.array(edge["path"]).T)] != 4)
    center = p[ix[len(ix) // 2] if len(ix) else len(p) // 2]
    targets = np.linalg.norm(m.xyz[:, :2] - center[:2], axis=1)
    j = targets.argmin()
    return a, b, n, p, ix, center, targets, j


def closeup():
    a, b, _, _, _, center, _, _ = focus()
    eye = bp.EyeControls3D(
        position=center + [0, 0, 4], look_target=center, eye_up=[0, 1, 0]
    )
    return bp.Spatial3DView(
        name=f"Компоненты {a} и {b}",
        origin="/map",
        contents=["+ /map/validation/**", "+ /map/focus/**"],
        eye_controls=eye,
        background=snow,
        line_grid=False,
    )


def reports():
    swept = json.loads((H / "eval/swept.json").read_text())
    a, b, n, p, ix, _, targets, j = focus()
    lines("focus/edge", [p], ink, 0.032)
    dots("focus/near", flat(m.xyz[targets < 2, :2], 0.18), blue, 0.054)
    dots("focus/selected", flat([m.xyz[j, :2]], 0.36), amber, 0.085)
    dots("focus/error", p[ix] + [0, 0, 0.2], red, 0.091)
    rr.log("witness", rr.EncodedImage(path=D / "rgb" / name(m.ids[j])), static=True)
    text(
        "conflict",
        f"Ребро {a} → {b}  ·  конфликтных клеток {len(ix)}\nЗатронуто маршрутов {n} из 200\n\nОпорная камера {m.ids[j]} · "
        + ("SfM" if m.anchor[j] else "мост Pi3X")
        + f"\nРасстояние до центра {targets[j]:.2f} м\n\nТёмная линия — реальный путь по сетке. Синие точки — камеры. Золотая — показанный кадр. Красные точки на линии не прошли проверку. При отсутствии конфликтов показано первое ребро.",
    )
    stats = json.loads((H / "eval/space.json").read_text())
    paths = [
        f"{t}   {swept[t]['valid']} / 200"
        for t in ["short", "graph", "strict", "band_0.426"]
    ]
    cells = [
        f"{k}    {stats['cells'][k]['precision']:.1%}   ·   {stats['cells'][k]['recall']:.1%}"
        for k in ["slice", "contact", "tube0.3"]
    ]
    text(
        "physical_report",
        D.name.upper()
        + "\n\nТочность и полнота центров\n"
        + "\n".join(cells)
        + "\n\nПути, прошедшие проверку объёма\n"
        + "\n".join(paths),
    )
    results = json.loads((H / "eval/confirm.json").read_text())
    msg = ["Верное место   /   ошибки больше 2 м"]
    for folder, r in results.items():
        msg.append(f"\n{folder}  ·  {150 * len(r['pnp']['pass'])} кадров")
        for t in ("pnp", "speed", "graph", "directed", "random"):
            msg.append(f"{t}    {r[t]['correct']} / {r[t]['gross']}")
    text(
        "visual_report",
        "\n".join(msg)
        + "\n\ndirected и random используют резервную карту после двух согласованных наблюдений.",
    )


def flat(x, h=0.0):
    return np.c_[x, np.full(len(x), h)]


def at(indices, h=0.0):
    return flat(xy[tuple(np.asarray(indices).T)], h)


def dots(path, pts, col, size, static=True):
    if len(pts):
        rr.log("map/" + path, rr.Points3D(pts, colors=col, radii=size), static=static)


def lines(path, paths, col, size, static=True):
    if len(paths):
        rr.log(
            "map/" + path, rr.LineStrips3D(paths, colors=col, radii=size), static=static
        )


def text(path, s, static=True):
    rr.log(path, rr.TextDocument(s), static=static)


def structure():
    rr.log("map", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    colors = np.array(
        [
            colorsys.hsv_to_rgb((i * 0.618 + 0.54) % 1, 0.32, 0.94)
            for i in range(len(g["nodes"]))
        ]
    )
    dots("base", flat(xy[mask]), gray, 0.073)
    for k in ["places", "parents"]:
        ids = z["labels" if k == "places" else k]
        dots(k, flat(xy[mask]), (colors[ids[mask]] * 255).astype("u1"), 0.073)
    w = mask & (
        (z["labels"] != next_cells(z["labels"], 0))
        | (z["labels"] != next_cells(z["labels"], 1))
    )
    dots("border", flat(xy[w], 0.06), (120, 142, 163), 0.047)
    dots("nodes", at(g["representatives"], 0.18), ink, 0.122)
    lines("edges", [at(e["path"], 0.1) for e in g["links"]], ink, 0.038)
    bad = {edge for edge, status in checked_sweep(H).items() if status != "clear"}
    lines(
        "bad",
        [at(e["path"], 0.32) for e in g["links"] if (e["a"], e["b"]) in bad],
        red,
        0.10,
    )
    r = json.loads((H / "route.json").read_text())
    conflict = any(
        tuple(sorted(pair)) in bad for pair in zip(r["parts"], r["parts"][1:])
    )
    lines("route", [at(r["ij"], 0.23)], blue, 0.09)
    dots("route/ends", at([r["ij"][0], r["ij"][-1]], 0.3), blue, 0.25)
    code = np.load(H / "eval/physical.npz")["code"]
    state = z["states"] >= 0
    dots("conflicts", flat(xy[state & (code != 4)], 0.42), red, 0.082)
    for path, t, col in [
        ("missed", (code == 4) & ~mask, gray),
        ("correct", mask & (code == 4), teal),
        ("false", mask & (code != 4), red),
    ]:
        dots("validation/" + path, flat(xy[t]), col, 0.073)
    v = json.loads((H / "eval/space.json").read_text())["routes"]
    text(
        "structure",
        f"{D.name.upper()}   /   0,10 м на клетку\n\n{z['parents'].max() + 1} крупных областей\n{len(g['nodes'])} мест · {len(g['parts'])} компонент хода\n{len(g['links'])} переходов · конфликтов {len(bad)}\n\nЦвет разделяет области. Линии идут по сетке, точки задают узлы маршрута. Красные рёбра не прошли независимую проверку.\n\nМеняйте шаг «пример» для вкладок 02, 04–06.",
    )
    text(
        "planning",
        f"Между компонентами {r['parts'][0]} и {r['parts'][-1]}\nДлина {r['length']:.1f} м · цена {r['cost']:.1f}\n"
        + ("КОНФЛИКТ с геометрией" if conflict else "Пройден контроль модели")
        + f"\n\n{v['valid_swept']} из 200 путей прошли проверку.\nСиний путь выбран по максимальной стоимости. Красные точки обозначают ошибки полосы хода. Справа проверка всей области мест. Геометрия симулятора только для оценки.",
    )
    dots("anchors", flat(m.xyz[m.anchor, :2], 0.06), ink, 0.056)
    n = int(a["budget"])
    origin = flat(m.xyz[m.anchor, :2][a["station"][:n]], 0.14)
    b = a["angle"][:n]
    vec = flat(np.c_[np.cos(b), np.sin(b)])
    rr.log(
        "map/suggestions",
        rr.Arrows3D(origins=origin, vectors=0.65 * vec, colors=teal, radii=0.023),
        static=True,
    )
    u = np.load(H / "eval/frame_scores.npz")
    for key, sel, col in [
        ("weak", u["margin"] < 0, red),
        ("strong", u["margin"] >= 0, teal),
    ]:
        dots(
            "ambiguity/" + key,
            flat(m.xyz[m.anchor, :2][sel & u["usable"]], 0.1),
            col,
            0.095,
        )
    return origin, vec


def cloud():
    ray = rays()[::7, ::7]
    pts = []
    colors = []
    for j in np.linspace(0, len(m.ids) - 1, min(len(m.ids), 240), dtype=int):
        i = m.ids[j]
        d, conf = depth(i)
        d = d[::7, ::7] * m.scale
        use = (d > 0.2) & (d < 9) & (conf[::7, ::7] > 0.5 * np.median(conf))
        pts.append((ray[use] * d[use, None]) @ m.rot[j].T + m.xyz[j])
        colors.append(
            cv2.resize(rgb(i), (336, 252), interpolation=cv2.INTER_AREA)[::7, ::7][use]
        )
    dots("cloud", np.concatenate(pts), np.concatenate(colors), 0.026)


def samples():
    origin, vec = structure()
    sparse = dict(np.load(D / "clean/sparse.npz"))
    count = 0
    for folder, prefix in [("passes", ""), ("offset", "offset_")]:
        u = np.load(H / "eval" / (prefix + "frame_scores.npz"))
        y = u["y"]
        q = u["target"]
        pred = dict(np.load(H / (prefix + "pred.npz")))
        prob = np.load(H / (prefix + "posterior.npz"))["edges_0.3_0.03"]
        ref = np.load(H / (prefix + "scores.npz"))["sim"].argmax(1)
        rows = json.loads((H / (prefix + "pnp.json")).read_text())
        for i in range(len(y)):
            if i % 10 and i % 150 != 149 and not (i % 3 == 0 and rows[i]["n"] == 0):
                continue
            rr.set_time("пример", sequence=count)
            k = count % int(a["budget"])
            count += 1
            j = np.flatnonzero(m.anchor)[a["station"][k]]
            idx = m.ids[j]
            rr.log("map/camera", rr.Transform3D(translation=m.xyz[j], mat3x3=m.rot[j]))
            rr.log(
                "map/camera",
                rr.Pinhole(
                    image_from_camera=K,
                    resolution=[480, 360],
                    image_plane_distance=0.77,
                    color=blue,
                ),
            )
            obs = sparse["ids"][sparse["view"]] == idx
            dots("landmarks", m.metric(sparse["xyz"][obs]), amber, 0.05, False)
            rr.log("source", rr.EncodedImage(path=D / "rgb" / name(idx)))
            rr.log(
                "source/tracks", rr.Points2D(sparse["uv"][obs], colors=blue, radii=1.6)
            )
            rr.log(
                "depth",
                rr.DepthImage(
                    depth(idx)[0] * m.scale,
                    meter=1.0,
                    depth_range=[0, 12],
                    colormap="Viridis",
                ),
            )
            text(
                "features",
                f"Камера {idx} · {obs.sum()} наблюдений\nЗолотой цвет обозначает ориентиры SfM на этом кадре.",
                False,
            )
            rr.log("before", rr.EncodedImage(path=D / "rgb" / name(idx)))
            rr.log("after", rr.EncodedImage(path=H / "shots" / name(k)))
            rr.log(
                "map/current",
                rr.Arrows3D(
                    origins=[origin[k] + [0, 0, 0.24]],
                    vectors=[1.6 * vec[k]],
                    colors=red,
                    radii=0.085,
                ),
            )
            text(
                "utility",
                f"Кадр {idx} · поворот {np.rad2deg(a['turn'][k]):+.0f}°\nШаг {k + 1} из {len(vec)}\nПрирост покрытия {a['extra'][k]:.2f}\n\nТочки — опорные камеры. Стрелки — план досъёмки. Красная стрелка — показанный ракурс.",
                False,
            )
            rr.log("query", rr.EncodedImage(path=H / folder / name(i)))
            rr.log(
                "retrieved",
                rr.EncodedImage(path=D / "rgb" / name(m.ids[m.anchor][ref[i]])),
            )
            rr.log("map/estimate", rr.Clear(recursive=True))
            start = i // 150 * 150
            lines(
                "trail",
                [flat(np.vstack([q[start : i + 1], q[i]]), 0.12)],
                ink,
                0.065,
                False,
            )
            dots("truth", flat([q[i]], 0.55), ink, 0.19, False)
            dots("estimate/target", flat([q[i]], 0.35), ink, 0.17, False)
            msg = [
                f"{folder} · проход {i // 150 + 1} · кадр {i % 150 + 1}",
                f"Контроль · место {y[i]}   |   опор {rows[i]['n']}",
            ]
            for key, tag, col, h in [
                ("salad", "SALAD", amber, 0.19),
                ("speed", "PnP + память", blue, 0.54),
            ]:
                p = pred[key][i]
                if not np.isfinite(p).all():
                    msg.append(tag + " · отказ")
                    continue
                dots("estimate/" + key, flat([p], h), col, 0.16, False)
                lines(
                    "estimate/" + key + "/error", [flat([q[i], p], h)], col, 0.04, False
                )
                msg.append(f"{tag} · {np.linalg.norm(q[i] - p):.2f} м")
            text(
                "answer",
                "\n".join(msg)
                + "\n\nЧёрный — контроль. Синий — оценка с памятью. Охра — поиск по изображению. Показана выборка кадров.",
                False,
            )
            p = prob[i]
            top = np.argsort(p)[-5:][::-1]
            dots(
                "posterior",
                at(z["centers"][top], 0.2),
                blue,
                0.05 + 0.78 * np.sqrt(p[top]),
                False,
            )
            text(
                "confidence",
                f"Контроль · место {y[i]}\nМасса правильного места {p[y[i]]:.3f}\nЭнтропия {-(p * np.log(p + 1e-12)).sum():.2f} нат\n\nПять кандидатов\n"
                + "\n".join(f"{j:3d}     {p[j]:.3f}" for j in top)
                + "\n\nМасса модели не откалибрована.",
                False,
            )
    print(D.name, count, flush=True)


if __name__ == "__main__":
    rr.init("topology_" + D.name, strict=True)
    rr.save(H / "topology.tmp.rrd", default_blueprint=layout())
    reports()
    samples()
    cloud()
    rr.disconnect()
    (H / "topology.tmp.rrd").replace(H / "topology.rrd")
