"""Общий просмотр графа и ответа. Размещение в мире — исключительно после вывода."""

import sys

sys.path.extend(
    [
        ".lab/envs/cpu-geometry/lib/python3.12/site-packages",
        ".lab/envs/local-matching/lib/python3.12/site-packages",
        ".lab/envs/da3-small-cpu/lib/python3.12/site-packages",
    ]
)
import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as bp
from atlas_links import atlas
from decide import utility
from display import BG, BLUE, GOLD, GREY, MINT, PURPLE, RED, WHITE, font, strip
from links import graph
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from visual import ROOT, read, rotation


def view(tab):
    def world(label, content, local=False):
        target = np.zeros(3) if local else np.array([24, 5, 0])
        eye = bp.EyeControls3D(
            position=target + [0, -0.001, 14 if local else 134],
            look_target=target,
            eye_up=[0, 1, 0],
        )
        return bp.Spatial3DView(
            origin="/карта",
            name=label,
            contents=["+ /карта/" + p + "/**" for p in content.split()],
            eye_controls=eye,
            background=BG,
            line_grid=False,
        )

    def img(name, p):
        return bp.Spatial2DView(origin="/" + p, name=name, background=BG)

    def station():
        return img("Решение по текущему кадру", "панель")

    def key(path):
        return img("Легенда", "ключ/" + path)

    def near(layers):
        return world(
            "Окрестность контроля · 1 м между делениями",
            "фрагмент сетка " + layers,
            True,
        )

    local = bp.Vertical(
        near("узлы адрес поза кандидаты"),
        station(),
        key("ход"),
        row_shares=[0.7, 0.2, 0.1],
    )
    rgb = bp.Vertical(
        img("Запрос · только RGB", "запрос"),
        img("Опора победителя · обследование", "опора"),
        bp.TimeSeriesView(origin="/риск", name="Вероятность попадания в 0,5 м"),
        row_shares=[0.4, 0.4, 0.2],
    )
    overview = world(
        "Все компоненты · масштабирование колесом", "покрытие сеть съёмка положение"
    )
    return bp.Blueprint(
        bp.Tabs(
            bp.Horizontal(local, rgb, column_shares=[0.63, 0.37], name="Поток"),
            bp.Vertical(
                bp.Horizontal(
                    near("узлы поза лучи"),
                    bp.Vertical(
                        img("Инлайеры · запрос и опорный снимок", "пары"),
                        station(),
                        bp.TimeSeriesView(origin="/ошибка", name="Ошибка XYZ, м"),
                        row_shares=[0.46, 0.22, 0.32],
                    ),
                ),
                key("ход"),
                row_shares=[0.91, 0.09],
                name="Опоры",
            ),
            bp.Vertical(
                bp.Horizontal(near("узлы первая поза"), near("узлы адрес поза")),
                station(),
                key("граф"),
                row_shares=[0.72, 0.18, 0.1],
                name="Адрес",
            ),
            bp.Vertical(overview, key("всё"), row_shares=[0.92, 0.08], name="Dust II"),
            bp.Vertical(
                bp.Horizontal(
                    world("Прямые связи · 6 883", "покрытие связи/первичные"),
                    world(
                        "Панорамы и посредники · 10 009",
                        "покрытие связи/прямые связи/новые",
                    ),
                ),
                key("граф"),
                row_shares=[0.92, 0.08],
                name="Графы",
            ),
            active_tab=tab,
        ),
        bp.TimePanel(expanded=False, timeline="секунды", play_state="Playing"),
        bp.SelectionPanel(expanded=False),
        bp.BlueprintPanel(expanded=False),
        auto_layout=False,
        auto_views=False,
    )


def board(i, truth, prev, pred, err, votes, h, reason):
    img = Image.new("RGB", (1260, 164), BG)
    draw = ImageDraw.Draw(img)

    def addr(i):
        return "—" if i < 0 else "S" + str(i)

    for x, label, value, color in [
        (18, "КАДР", str(i), WHITE),
        (200, "КОНТРОЛЬ", addr(truth), BLUE),
        (422, "ДО", addr(prev), PURPLE),
        (
            601,
            "ОТВЕТ",
            addr(pred) if pred >= 0 else "Отказ",
            MINT if pred == truth else RED,
        ),
        (
            841,
            "ОШИБКА",
            "—" if err is None else f"{err:.2f} м",
            RED if err and err > 0.5 else WHITE,
        ),
        (1080, "ГОЛОСА", str(votes), GOLD),
    ]:
        draw.text((x, 9), label, font=font(21), fill=GREY)
        draw.text((x, 40), value, font=font(35, True), fill=color)
    text = (
        reason
        if h is None
        else f"Стартовая камера {int(h[1])}   /   "
        + ("связанные опоры" if h[2] else "одна опора")
        + f"   /   {int(h[8])} инлайеров   /   LK {int(h[22])}   /   корреляция {h[20]:.2f}"
    )
    draw.line((18, 99, 1240, 99), fill=GREY)
    draw.text((18, 116), text, font=font(26), fill=WHITE)
    return np.asarray(img)


def edge_list(g):
    return {(i, j) for i, a in enumerate(g) for j in a if i < j}


def line(p, xyz, color, r, static=False, **meta):
    parts = [rr.AnyValues(**meta)] if meta else []
    rr.log(
        "карта/" + p, rr.LineStrips3D(xyz, colors=color, radii=r), *parts, static=static
    )


def photo(p, rgb):
    rr.log(p, rr.Image(rgb).compress(jpeg_quality=90))


def frame(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def run(name, tab=0, limit=0):
    first, n = (2960, 80) if name == "test" else (0, 480)
    folder = ROOT / "eval"
    data = np.load(folder / "world.npz")
    camera = data["poses"][::6]
    c = camera[:, :3]
    R = np.array([rotation(v) for v in camera[:, 3]])
    q = np.load(folder / f"{name}.npz")["poses"]
    truth = cKDTree(c).query(q[:, :3])[1]
    result = dict(np.load(ROOT / f"consensus_{name}.npz"))
    addr = np.load(ROOT / f"address_consensus_{name}.npy")
    seq = dict(np.load(ROOT / f"seq_{name}.npz"))
    offset = np.r_[0, np.cumsum(seq["lengths"])]
    probs = np.load(ROOT / f"scores_{name}_both.npz")["time"].mean(0)
    uv = read("world", ["p"])["p"]
    a = graph()
    b = atlas("photo")
    g = atlas("closure")
    edges = [edge_list(z) for z in (a, b, g)]
    name_out = f"preview-{tab}" if limit else f"demo-{name}"
    rr.init("relay_" + name + "_" + name_out, strict=True)
    rr.save(ROOT / f"{name_out}.tmp.rrd", default_blueprint=view(tab))
    rr.log("карта", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    strip(
        "ход",
        [
            (BLUE, "контроль"),
            (MINT, "выдача"),
            (GOLD, "кандидаты"),
            (PURPLE, "адрес"),
            (RED, "ошибка или отказ"),
            (WHITE, "станции"),
        ],
    )
    strip(
        "всё",
        [
            (GREY, "поверхность RGB-D"),
            (BLUE, "физическая сеть · контроль"),
            (WHITE, "950 станций"),
            (MINT, "ответ"),
            (GOLD, "контрольный кадр"),
        ],
    )
    strip(
        "граф",
        [
            (PURPLE, "исходные связи"),
            (BLUE, "прямые после проверки"),
            (GOLD, "через посредников"),
            (MINT, "решение"),
        ],
    )
    for key, idx, col in [
        ("первичные", edges[0], PURPLE),
        ("прямые", edges[1], BLUE),
        ("новые", edges[2] - edges[1], GOLD),
    ]:
        u, v = np.array(sorted(idx)).T
        line(
            "связи/" + key,
            np.stack([c[u], c[v]], 1),
            col,
            0.032,
            True,
            from_station=u,
            to_station=v,
        )
    i, j = data["edges"].T
    line(
        "сеть",
        [
            x
            for x in np.stack([data["xyz"][i[i < j]], data["xyz"][j[i < j]]], 1)
            + [0, 0, 0.4]
        ],
        BLUE,
        0.052,
        True,
    )
    rr.log(
        "карта/съёмка",
        rr.Points3D(c, radii=0.19, colors=WHITE),
        rr.AnyValues(station_id=np.arange(len(c))),
        static=True,
    )
    # Проекция измерений в мировой базис нужна только для объяснения результата.
    tiles = np.load(ROOT / "tiles.npz")
    xyz = tiles["p"][:, ::3]
    l = tiles["l"].reshape(len(c), -1)[:, ::3]
    ok = (xyz[:, :, 2] < 0.45) & (xyz[:, :, 2] > -1) & (np.linalg.norm(xyz, axis=2) < 9)
    cloud = (xyz @ R.transpose(0, 2, 1) + c[:, None])[ok]
    color = (l[ok, None] * np.array([0.78, 0.76, 0.72])).astype("u1")
    rr.log("карта/покрытие", rr.Points3D(cloud, radii=0.062, colors=color), static=True)
    tree = cKDTree(cloud)
    line(
        "сетка",
        [[[k, -0.09, 0.55], [k, 0.09, 0.55]] for k in range(-8, 9)]
        + [[[-0.09, k, 0.55], [0.09, k, 0.55]] for k in range(-8, 9)],
        GREY,
        0.018,
        True,
    )
    for key, col in [("выдача", MINT), ("кандидат", GOLD)]:
        rr.log("риск/" + key, rr.SeriesLines(colors=col, widths=2), static=True)
    secs = 0.0
    for i in range(first, first + (limit or n)):
        if i > first:
            secs += seq["dt"][i]
        rr.set_time("кадр", sequence=i)
        rr.set_time("секунды", duration=secs)
        at = q[i, :3]
        ix = np.array(tree.query_ball_point(at, 10), int)
        rr.log(
            "карта/фрагмент", rr.Points3D(cloud[ix] - at, radii=0.064, colors=color[ix])
        )
        local = np.where(np.linalg.norm(c - at, axis=1) < 8.6)[0]
        pts = c[local] - at
        pts[:, 2] = 0.58
        rr.log(
            "карта/узлы",
            rr.Points3D(
                pts,
                radii=0.075,
                colors=WHITE,
                labels=[f"S{j}" for j in local],
                show_labels=len(local) < 21,
            ),
            rr.AnyValues(station_id=local),
        )
        rr.log(
            "карта/поза/контроль",
            rr.Arrows3D(
                origins=[[0, 0, 0.8]],
                vectors=[[np.cos(q[i, 3]), np.sin(q[i, 3]), 0]],
                colors=BLUE,
                radii=0.085,
            ),
        )
        rr.log(
            "карта/положение/контроль",
            rr.Points3D([at + [0, 0, 0.9]], radii=1.1, colors=GOLD),
        )
        rgb = frame(ROOT / name / f"{i:05}.png")
        photo("запрос", rgb)
        h = seq["h"][offset[i] : offset[i + 1]]
        st = h[:, 0].astype(int)
        pos = c[st] + np.einsum("bij,bj->bi", R[st], h[:, 3:6])
        win = result["idx"][i]
        idx = np.flatnonzero(np.arange(len(h)) != win)
        rr.log(
            "карта/кандидаты",
            rr.Points3D(pos[idx] - at + [0, 0, 0.68], radii=0.09, colors=GOLD),
            rr.AnyValues(
                candidate_id=idx,
                probability=probs[i, idx, 0],
                inliers=h[idx, 8].astype(int),
                source_station=st[idx],
                utility=utility(probs[i, idx]),
                gross_probability=probs[i, idx, 2],
            ),
        )
        rr.log("риск/кандидат", rr.Scalars(float(probs[i, idx, 0].max(initial=0))))
        err = None
        reason = ""
        if win < 0:
            reason = (
                "Нет геометрического решения"
                if not len(h)
                else f"Все {len(h)} вариантов отклонены  ·  лучшая полезность {utility(probs[i, : len(h)]).max():.3f}"
            )
            for path in (
                "карта/поза/решение",
                "карта/положение/ответ",
                "карта/лучи",
                "карта/первая",
                "карта/адрес",
                "пары/соответствия",
                "запрос/опоры",
            ):
                rr.log(path, rr.Clear(recursive=True))
            # Явная заглушка исключает показ опоры предыдущего кадра.
            blank = Image.new("RGB", (480, 360), BG)
            ImageDraw.Draw(blank).text(
                (240, 180), "Опора не выбрана", anchor="mm", font=font(31), fill=GREY
            )
            photo("опора", np.asarray(blank))
            photo("пары", np.hstack([rgb, np.asarray(blank)]))
            rr.log("ошибка/XYZ", rr.Scalars([]))
            rr.log("риск/выдача", rr.Scalars([]))
        else:
            row = result["h"][i]
            ref = int(row[0])
            p = c[ref] + R[ref] @ row[3:6]
            err = float(np.linalg.norm(p - at))
            col = RED if err > 0.5 else MINT
            yaw = camera[ref, 3] + row[6]
            loc = np.r_[(p - at)[:2], 1.0]
            rr.log(
                "карта/поза/решение",
                rr.Arrows3D(
                    origins=[loc],
                    vectors=[[np.cos(yaw), np.sin(yaw), 0]],
                    radii=0.06,
                    colors=col,
                ),
                rr.AnyValues(source=ref, address=int(addr[i]), winner=int(win)),
            )
            rr.log(
                "карта/положение/ответ",
                rr.Points3D([p + [0, 0, 1.0]], radii=0.72, colors=col),
            )
            rr.log("ошибка/XYZ", rr.Scalars(err))
            rr.log("риск/выдача", rr.Scalars(probs[i, win, 0]))
            for path, net, answer in [
                ("первая", a, result["address"][i]),
                ("адрес", g, addr[i]),
            ]:
                nodes = list(net[ref])
                end = np.array([net[ref][k].t for k in nodes]) @ R[ref].T + c[ref] - at
                end[:, 2] = 0.5
                origin = np.r_[(c[ref] - at)[:2], 0.5]
                lines = np.stack([np.broadcast_to(origin, end.shape), end], 1)
                colors = [
                    PURPLE if path == "первая" else BLUE if k in b[ref] else GOLD
                    for k in nodes
                ]
                line(
                    path + "/смежность",
                    lines,
                    colors,
                    0.018,
                    to_station=np.array(nodes),
                )
                v = end[nodes.index(answer)]
                rr.log(
                    "карта/" + path + "/место",
                    rr.Points3D(
                        [v],
                        radii=0.14,
                        labels=[f"S{answer}"],
                        show_labels=True,
                        colors=PURPLE,
                    ),
                )
            with np.load(ROOT / f"trace/{name}/{i:05}.npz") as trace:
                j = int(trace["view"])
                r = frame(ROOT / f"world/{j:05}.png")
                photo("опора", r)
                photo("пары", np.hstack([rgb, r]))
                take = trace["mask"]
                codes = trace["ix"][take]
                rr.log(
                    "запрос/опоры",
                    rr.Points2D(trace["q"], colors=col, radii=2),
                    rr.AnyValues(bank_row=trace["ix"]),
                )
                rr.log(
                    "пары/соответствия",
                    rr.LineStrips2D(
                        np.stack([trace["q"][take], uv[codes] + [480, 0]], 1),
                        colors=col,
                        radii=0.83,
                    ),
                    rr.AnyValues(bank_row=codes),
                )
                xyz = trace["xyz"] @ R[ref].T + c[ref] - at
                line(
                    "лучи",
                    np.stack([np.broadcast_to(pos[win] - at, xyz.shape), xyz], 1),
                    GOLD,
                    0.009,
                    bank_row=trace["ix"],
                )
        photo(
            "панель",
            board(
                i,
                truth[i],
                result["address"][i],
                addr[i],
                err,
                result["votes"][i],
                None if win < 0 else h[win],
                reason,
            ),
        )
    rr.disconnect()
    (ROOT / f"{name_out}.tmp.rrd").replace(ROOT / f"{name_out}.rrd")
    print(name_out, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], *map(int, sys.argv[2:]))
