"""Полная запись сенсорного опыта. Контрольные данные появляются только после оценки."""

import itertools
import json
import sys

import numpy as np
import viewer
from palette import PALETTE, PURPLE, REASONS, REGIONS
from score import OUT
from spatial import dots, fixed, lines
from viewer import (
    BLUE,
    GOLD,
    MINT,
    RED,
    WHITE,
    H,
    Tabs,
    V,
    doc,
    img,
    note,
    photo,
    rr,
    world,
)
from wheel_map import ROOT, Wheel, address, geometry, network, rig
from wheel_relay import CACHE

viewer.DEST = ROOT
TAG = "wheel-preview" if "preview" in sys.argv else "wheel-survey"


def frustum(key, T, K, length, color):
    """Рёбра пирамиды из K в координатах 3D-вида, без дочерних 2D-сцен."""
    pixels = np.array([[0, 0, 1], [479, 0, 1], [479, 359, 1], [0, 359, 1]])
    x = T[:3, 3]
    v = pixels @ np.linalg.inv(K).T @ T[:3, :3].T * length + x
    rr.log(
        key,
        rr.LineStrips3D(
            [v[[0, 1, 2, 3, 0]], *[np.stack([x, y]) for y in v]],
            colors=color,
            radii=0.065,
        ),
    )


def geometry_layers(p, C):
    from scipy.spatial import cKDTree

    original = dict(np.load(ROOT / "eval/original.npz"))
    xyz = original["v"].reshape(-1, 3, 3)
    lower = (
        original["cut"]
        & (np.ptp(xyz[:, :, 2], axis=1) < 4)
        & (np.ptp(xyz, axis=1).max(1) < 16)
    )
    for name, mask in [("срез", lower), ("верх", ~lower)]:
        fixed(
            "оригинал/" + name,
            rr.Mesh3D(
                vertex_positions=original["v"].reshape(-1, 3, 3)[mask].reshape(-1, 3),
                vertex_texcoords=original["uv"][mask].reshape(-1, 2),
                albedo_texture=original["tex"],
                face_rendering="DoubleSided",
            ),
        )
    del original
    m = geometry("checked")
    local = m["P"]
    # Разнесение для просмотра не определяет отношения между компонентами.
    cursor = np.zeros(2)
    height = 0
    layout = np.zeros_like(p)
    for k in range(C.max() + 1):
        ids = np.flatnonzero(C == k)
        block = dict(np.load(ROOT / "surfaces" / f"{k:03}.npz"))
        v, tri, color = block["v"], block["tri"], block["color"]
        size = np.ptp(v[:, :2], axis=0) + [3, 4]
        if cursor[0] + size[0] > 203:
            cursor[0] = 0
            cursor[1] += height
            height = 0
        delta = np.r_[cursor - v[:, :2].min(0), 0]
        cursor[0] += size[0]
        height = max(height, size[1])
        layout[ids] = local[ids] + delta
        shift = p[ids[0]] - local[ids[0]]
        prefix = f"C{k:03}"
        # Одинаковые грани из локальных RGB-D. Различается только перенос для просмотра.
        tri = np.unique(np.sort(tri, axis=1), axis=0)
        rgb = np.maximum(color, 22).astype("u1")
        nearest = cKDTree(local[ids, :2]).query(v[:, :2])[1]
        lower = (v[:, 2] < local[ids[nearest], 2] + 0.8)[tri].all(1)
        for tag, move, faces in [
            ("карта/срез", shift, tri[lower]),
            ("карта/верх", shift, tri[~lower]),
            ("фрагменты", delta, tri[lower]),
        ]:
            if len(faces):
                fixed(
                    tag + "/" + prefix,
                    rr.Mesh3D(
                        vertex_positions=v + move,
                        triangle_indices=faces,
                        vertex_colors=rgb,
                        face_rendering="DoubleSided",
                    ),
                )
        dots(
            "компоненты/" + prefix,
            p[ids],
            REGIONS[k % len(REGIONS)],
            0.2,
            id=ids,
            component=C[ids],
        )
        dots(
            "местные/" + prefix,
            layout[ids],
            REGIONS[k % len(REGIONS)],
            0.23,
            id=ids,
            local_x=local[ids, 0],
            local_y=local[ids, 1],
            local_z=local[ids, 2],
        )
    fixed(
        "номера",
        rr.Points3D(
            layout[np.unique(C, return_index=True)[1]],
            radii=0.1,
            colors=WHITE,
            labels=[f"C{k:03}" for k in range(C.max() + 1)],
            show_labels=True,
        ),
    )
    a, b = m["edges"].T
    lines("регистрация", p[m["edges"]], BLUE, 0.036, station_a=a, station_b=b)
    lines("связи_внутри", layout[m["edges"]], MINT, 0.036)
    points = np.load(CACHE / "points.npz")
    off = points["off"]
    idx = np.arange(0, off[-1], 11)
    view = np.searchsorted(off, idx, side="right") - 1
    xyz = points["xyz"][idx]
    dots("ориентиры/RootSIFT", xyz + p[view // 6], GOLD, 0.027, view=view)
    dots("локальные_точки", xyz + layout[view // 6], GOLD, 0.03, view=view)
    s = np.load(ROOT / "support.npz")
    # Палитра редактора ROOM. Область колёс шириной 47 см на предполагаемой опоре.
    for category, code in [
        ("ok", 0),
        ("missing", 1),
        ("slope", 2),
        ("rough", 3),
        ("step", 3),
        ("obstacle", 4),
    ]:
        a, b = s["pairs"].T
        keep = (s["reasons"] == category) & (C[a] == C[b])
        if not keep.any():
            continue
        ends = p[s["pairs"][keep]] - [0, 0, 0.49]
        name = REASONS[code].replace(" ", "_") + "/" + category
        lines(
            "допуск/" + name, ends, PALETTE[code], 0.075, from_id=a[keep], to_id=b[keep]
        )
        if category == "ok":
            d = ends[:, 1] - ends[:, 0]
            cross = np.c_[-d[:, 1], d[:, 0], np.zeros(len(d))]
            cross *= 0.235 / np.linalg.norm(cross, axis=1, keepdims=True).clip(0.01)
            quads = np.stack(
                [
                    ends[:, 0] - cross,
                    ends[:, 1] - cross,
                    ends[:, 1] + cross,
                    ends[:, 0] + cross,
                ],
                axis=1,
            )
            fixed(
                "опора/полосы",
                rr.Mesh3D(
                    vertex_positions=quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3),
                    albedo_factor=PALETTE[0],
                    face_rendering="DoubleSided",
                ),
            )
    return layout


def record():
    data = np.load(ROOT / "eval/input.npz")
    q = data["q"]
    result = json.loads((OUT / "wheel_survey.json").read_text())
    rows = json.loads((ROOT / "answers.json").read_text())["rows"]
    info = np.load(ROOT / "eval/display.npz")
    p = info["aligned"]
    nodes, near, pred = info["nodes"], info["near"], info["pred"]
    m = geometry("checked")
    C = m["C"]
    fresh = list(map(json.loads, (CACHE / "predictions.jsonl").open()))
    top = np.load(CACHE / "pairs.npz")["view"]
    stable = np.load(ROOT / "stable.npy")
    route = result["physics"]["checked"]
    path = route["trip"]["path"]
    overview = "оригинал/срез "
    scan = "карта/срез "

    extent = p.mean(0) + 1.35 * (p - p.mean(0))

    def compare(title, layers, centers=extent):
        if centers is not extent:
            centers = centers.mean(0) + 1.25 * (centers - centers.mean(0))
        return H(
            world("Сцена · контроль", overview + layers, centers, True),
            world("RGB-D · размещение по контролю", scan + layers, centers, True),
            name=title,
        )

    viewer.start(
        TAG,
        Tabs(
            H(
                world(
                    "Контрольное размещение · Dust II",
                    overview + "сейчас",
                    extent,
                    True,
                ),
                V(
                    img("Запрос", "rgb"),
                    img("Опорный вид Relay", "опора"),
                    doc("Кадр", "разбор"),
                ),
                column_shares=[2.6, 1],
                name="01 · RGB",
            ),
            compare("02 · Гипотезы", "кандидаты сейчас"),
            compare("Станции", "компоненты регистрация сейчас"),
            compare("03 · Обзор", "обзор сейчас"),
            compare("04 · Точки", "ориентиры сейчас"),
            compare("05 · Опора", "опора допуск сейчас"),
            compare("06 · Рёбра", "проходы сейчас"),
            compare("07 · Путь", "маршрут сейчас", p[path]),
            compare("08 · Уровни", "уровни сейчас", q[q[:, 5] == 1, :3]),
            world(
                "09 · Без привязки · условная раскладка",
                "фрагменты местные номера связи_внутри локальные_точки локализация",
                np.array([[0, 0, 0], [204, 275, 1]]),
            ),
            compare("10 · Движение", "траектории сейчас"),
            H(
                world("Оригинал", "оригинал сейчас", extent, True),
                world("Реконструкция", "карта сейчас", extent, True),
                name="11 · С верхом",
            ),
            world(
                "12 · Слои вместе",
                "оригинал/срез карта/срез сейчас кандидаты компоненты проходы маршрут траектории регистрация обзор ориентиры опора допуск уровни",
                extent,
                True,
            ),
            doc("Справка", "справка"),
            active_tab=int(sys.argv[2])
            if "preview" in sys.argv and len(sys.argv) > 2
            else 0,
        ),
        "кадр",
    )
    layout = geometry_layers(p, C)
    print("layout", layout.min(0), layout.max(0), flush=True)
    for k in np.unique(q[:, 5])[2:]:
        lines(
            f"траектории/путь_{int(k - 1):02}",
            [q[q[:, 5] == k, :3]],
            REGIONS[int(k) % len(REGIONS)],
            0.065,
        )
    note(
        "справка",
        """## Dust II · сенсорная карта

Геометрия станций совмещена с контролем отдельно в каждой компоненте. Положение разных компонент относительно друг друга неизвестно роботу.

* Малая камера показывает эталон, большая — принятый ответ. Зелёная точка отмечает адрес при верной позе, красная при ошибке. Золотая стрелка над камерой показывает контроль. Ошибка в карточке учитывает деформацию карты. При переносе опорный вид иллюстрирует курс, при отказе показан первый результат поиска.
* Вкладка 02 показывает все кандидаты Relay голубыми стрелками и Joint сиреневыми. Щелчок открывает число инлайеров и оценку. На вкладке 10 видны принятые участки треков Relay и Joint. Отказы разрывают линию.
* Слева в Blueprint раскройте сцену и переключайте видимость слоёв значком глаза. На вкладке 09 фрагменты разнесены по сетке только для осмотра, камера Relay стоит в собственном базисе фрагмента. На остальных вкладках каждый фрагмент сдвинут по эталону. Вкладка 12 совмещает обе поверхности.
* Полосы на вкладке 05 показывают ширину корпуса. Цвета редактора обозначают допуск, пропуски опоры, уклон, неровность и препятствие.
* Проходы Wheel проверены в Blender после планирования. Красные рёбра пересекают препятствия или не проходят контроль опоры. Синие проходят. Узлы длинного плана показаны белым. Зелёным выделен пример успешного пути из той же начальной станции, подобранный после контроля.
* На вкладке 03 красным отмечены направления с менее чем 12 подтверждёнными ориентирами, золотым от 12 до 31. На вкладке 08 красные вертикальные линии соединяют парные запросы. Прохода вдоль этих линий нет.
* Перейдите к кадру 8 для начала маршрута, 968 для парных поз, 1224 для движущейся камеры.""",
        True,
    )
    dots("станции", p, BLUE, 0.14, id=np.arange(len(p)), component=C)
    control = np.load(ROOT / "eval/controls.npz")
    check = {
        tuple(pair): reason
        for pair, reason in zip(control["pairs"], control["reasons"], strict=True)
    }

    def edges(name, pairs, width):
        for good, color in [(True, BLUE), (False, RED)]:
            group = np.array(
                [
                    (a, b)
                    for a, b in pairs
                    if (check[min(a, b), max(a, b)] == "ok") == good
                ]
            )
            if len(group):
                lines(
                    name + ("/верно" if good else "/ошибка"),
                    p[group],
                    color,
                    width,
                    reason=[check[min(a, b), max(a, b)] for a, b in group],
                )

    edges("проходы", list(network("checked").edges), 0.045)
    lines("маршрут/план", [p[path]], WHITE, 0.09)
    edges("маршрут/контроль", list(itertools.pairwise(path)), 0.105)
    lines("маршрут/пример", [p[route["example"]["path"]] + [0, 0, 0.24]], MINT, 0.1)
    dots("маршрут/узлы", p[path], WHITE, 0.14, id=path)
    pair = q[q[:, 5] == 1, :3].reshape(-1, 2, 3)
    lines("уровни/разделение", pair, RED, 0.028)
    dots("уровни/низ", pair[:, 0], MINT, 0.2)
    dots("уровни/верх", pair[:, 1], GOLD, 0.2)
    for name, color, mask in [
        ("дефицит", RED, stable < 12),
        ("проверить", GOLD, (stable >= 12) & (stable < 32)),
        ("есть", MINT, stable >= 32),
    ]:
        ids = np.flatnonzero(mask)
        yaw = ids % 6 * np.pi / 3
        start = p[ids // 6]
        end = start + 0.75 * np.c_[np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))]
        lines(
            "обзор/" + name,
            np.stack([start, end], axis=1),
            color,
            0.047,
            view=ids,
            stable=stable[ids],
        )
    f, test = Wheel(), Wheel(True)

    def place(h, centers=p):
        j = h["j"]
        W = np.eye(4)
        W[:3] = f.rots[j % 6].T @ np.array(h["T"])[:3]
        W[:3, 3] += centers[j // 6]
        return W

    predicted = np.array(
        [place(row["fresh"])[:3, 3] if row["fresh"] else [np.nan] * 3 for row in fresh]
    )
    for name, points, color in [("Relay", predicted, MINT), ("Joint", pred, PURPLE)]:
        pairs = np.stack([points[:-1], points[1:]], axis=1)
        use = (q[1:, 5] >= 2) & (q[1:, 5] == q[:-1, 5]) & np.isfinite(pairs).all((1, 2))
        lines(
            "траектории/" + name,
            pairs[use],
            color,
            0.045,
            frame=np.flatnonzero(use) + 1,
        )
    for i, (r, row, relay) in enumerate(zip(q, rows, fresh, strict=True)):
        if "preview" in sys.argv and i >= 12:
            break
        rr.set_time("кадр", sequence=i)
        rr.log("зал/сейчас", rr.Clear(recursive=True))
        rr.log("зал/кандидаты", rr.Clear(recursive=True))
        rr.log("зал/локализация", rr.Clear(recursive=True))
        h = relay["fresh"]
        j = h["j"] if h else int(top[i, 0])
        if relay["reason"] == "transport":
            # Перенос не выбирает изображение. Для показа берём ближайший курс станции.
            j += int((f.rots[:6, 2] @ place(h)[:3, 2]).argmax())
        photo("rgb", test.rgb(i)[:, :, ::-1])
        photo("опора", f.rgb(j)[:, :, ::-1])
        T = np.eye(4)
        T[:3, 3] = r[:3]
        T[:3, :3] = rig(*r[3:5]).T
        frustum("зал/сейчас/эталон", T, f.K, 1.25, GOLD)
        rr.log(
            "зал/сейчас/контроль",
            rr.Arrows3D(
                origins=[r[:3] + [0, 0, 1.3]],
                vectors=[T[:3, 2] * 3],
                radii=0.25,
                colors=GOLD,
            ),
        )
        rr.log(
            "зал/сейчас/метка",
            rr.Points3D(
                [r[:3] + [0, 0, 2.5]],
                radii=0.65,
                colors=GOLD,
                labels=[f"Q{i}"],
                show_labels=True,
            ),
        )
        if r[5] >= 2:
            k = np.arange(max(0, i - 24), i + 1)
            k = k[q[k, 5] == r[5]]
            if len(k) > 1:
                rr.log(
                    "зал/сейчас/след",
                    rr.LineStrips3D([q[k, :3]], colors=GOLD, radii=0.13),
                )
        for name, candidates, col in [
            ("Relay", relay["h"], BLUE),
            ("Joint", row["h"], PURPLE),
        ]:
            if not candidates:
                continue
            transforms = np.stack([place(a) for a in candidates])
            rr.log(
                "зал/кандидаты/" + name,
                rr.Arrows3D(
                    origins=transforms[:, :3, 3],
                    vectors=transforms[:, :3, 2] * 1.6,
                    radii=0.08,
                    colors=col,
                ),
                rr.AnyValues(
                    view=[a["j"] for a in candidates],
                    inliers=[a["n"] for a in candidates],
                    score=[a["score"] for a in candidates],
                ),
            )
        if row["fresh"]:
            frustum("зал/кандидаты/выбор_Joint", place(row["fresh"]), f.K, 1.7, PURPLE)
        text = "Отказ"
        if h:
            W = place(h)
            node = address(h, m)
            d = np.linalg.norm(W[:3, 3] - r[:3])
            a = np.rad2deg(
                np.arccos(np.clip((np.trace(T[:3, :3].T @ W[:3, :3]) - 1) / 2, -1, 1))
            )
            color = MINT if d <= 0.5 and a <= 20 else RED
            frustum("зал/сейчас/ответ", W, f.K, 2.0, color)
            frustum("зал/локализация/Relay", place(h, layout), f.K, 2.0, BLUE)
            rr.log("зал/сейчас/адрес", rr.Points3D([p[node]], colors=color, radii=0.52))
            rr.log(
                "зал/сейчас/ошибка",
                rr.LineStrips3D([[r[:3], W[:3, 3]]], colors=color, radii=0.12),
            )
            rr.log(
                "зал/сейчас/направление",
                rr.Arrows3D(
                    origins=[W[:3, 3]],
                    vectors=[W[:3, 2] * 2.5],
                    colors=color,
                    radii=0.22,
                ),
            )
            text = f"Станция {node} · на карте {d:.2f} м и {a:.1f}°"
        group = (
            "случайный вид"
            if r[5] == 0
            else "пара уровней"
            if r[5] == 1
            else f"путь {int(r[5] - 1)}"
        )
        joint = (
            "отказ"
            if nodes[i] < 0
            else f"{nodes[i]} · {np.linalg.norm(pred[i] - r[:3]):.2f} м"
        )
        note(
            "разбор",
            f"### Q{i} · {group}\n\n**Relay** · {text} · {relay['reason']}\n\n**Joint** · {joint} · {row['reason']}\n\nКонтроль {near[i]} · Z {r[2]:.2f} м · вид {j} / C{C[j // 6]:03}\n\nГипотезы на вкладке 02 · Relay {len(relay['h'])} · Joint {len(row['h'])}",
        )
    viewer.finish(TAG)


def verify():
    from rerun.experimental import RrdReader

    ids = {key: set() for key in ["/rgb", "/опора", "/разбор", "/зал/сейчас/эталон"]}
    paths = set()
    for chunk in RrdReader(str(ROOT / (TAG + ".rrd"))).store().stream():
        key = str(chunk.entity_path)
        paths.add(key)
        if key in ids:
            ids[key].update(chunk.to_record_batch().column("кадр").to_numpy())
    assert all(seq == set(range(4580)) for seq in ids.values())
    assert {
        "/зал/проходы/ошибка",
        "/зал/маршрут/план",
        "/зал/уровни/верх",
        "/зал/обзор/дефицит",
    } <= paths
    for key in [
        "оригинал/срез",
        "оригинал/верх",
        "карта/срез",
        "фрагменты",
        "местные",
        "компоненты",
        "кандидаты/Relay",
        "кандидаты/Joint",
        "опора/полосы",
        "траектории/Relay",
        "локализация/Relay",
        "ориентиры/RootSIFT",
    ]:
        assert any(
            p == "/зал/" + key or p.startswith("/зал/" + key + "/") for p in paths
        ), key
    assert len([p for p in paths if p.startswith("/зал/местные/C")]) == 144
    print("Проверены 4580 тактов и слои карты")


if __name__ == "__main__":
    verify() if "check" in sys.argv else record()
