"""Полная запись сенсорного опыта. Контрольные данные появляются только после оценки."""

import itertools
import json
import sys

import numpy as np
import viewer
from score import OUT
from spatial import dots, lines
from viewer import (
    BLUE,
    GOLD,
    MINT,
    RED,
    WHITE,
    H,
    Tabs,
    V,
    camera,
    doc,
    img,
    note,
    photo,
    rr,
    world,
)
from wheel_map import ROOT, Wheel, geometry, network, rig

viewer.DEST = ROOT
TAG = "wheel-survey"


def record():
    data = np.load(ROOT / "eval/input.npz")
    q = data["q"]
    result = json.loads((OUT / "wheel_survey.json").read_text())
    rows = json.loads((ROOT / "answers.json").read_text())["rows"]
    info = np.load(ROOT / "eval/display.npz")
    p = info["aligned"]
    nodes, near, pred = info["nodes"], info["near"], info["pred"]
    C = geometry("checked")["C"]
    stable = np.load(ROOT / "stable.npy")
    route = result["physics"]["checked"]
    path = route["trip"]["path"]
    viewer.start(
        TAG,
        Tabs(
            H(
                world("01 · Локализация", "станции сейчас", p, True),
                V(
                    img("Запрос", "rgb"),
                    img("Выбранный вид или первый по VLAD", "опора"),
                    doc("Измерения", "разбор"),
                ),
                column_shares=[2, 1],
            ),
            H(
                world("02 · Опора колёс", "проходы переходы сейчас", p, True),
                world("План и независимая проверка", "маршрут сейчас", p[path], True),
            ),
            H(
                world("03 · Обследование", "обзор сейчас", p, True),
                world(
                    "Два уровня одного XY", "уровни сейчас", q[q[:, 5] == 1, :3], True
                ),
            ),
            doc("Условные обозначения", "справка"),
        ),
        "кадр",
    )
    note(
        "справка",
        """## Dust II · сенсорная карта

Геометрия станций совмещена с контролем отдельно в каждой компоненте. Положение разных компонент относительно друг друга неизвестно роботу.

* Малая камера показывает эталон, большая — принятый ответ. Зелёная точка отмечает адрес при верной позе, красная при ошибке. При отказе виден только эталон.
* Проходы Wheel проверены в Blender после планирования. Красные рёбра пересекают препятствия или не проходят контроль опоры. Синие проходят. Узлы длинного плана показаны белым. Зелёным выделен пример успешного пути из той же начальной станции, подобранный после контроля.
* На третьей вкладке красным отмечены направления с менее чем 12 подтверждёнными ориентирами, золотым от 12 до 31. Справа красные вертикальные линии соединяют парные запросы. Прохода вдоль этих линий нет.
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
    for i, (r, row) in enumerate(zip(q, rows, strict=True)):
        rr.set_time("кадр", sequence=i)
        rr.log("зал/сейчас", rr.Clear(recursive=True))
        h = row["fresh"]
        j = h["j"] if h else row["top"][0]
        photo("rgb", test.rgb(i)[:, :, ::-1])
        photo("опора", f.rgb(j)[:, :, ::-1])
        T = np.eye(4)
        T[:3, 3] = r[:3]
        T[:3, :3] = rig(*r[3:5]).T
        camera("зал/сейчас/эталон", T, f.K, 1.25)
        text = "Отказ"
        if h:
            W = np.eye(4)
            W[:3, :3] = f.rots[j % 6].T @ np.array(h["T"])[:3, :3]
            W[:3, 3] = pred[i]
            d = np.linalg.norm(pred[i] - r[:3])
            a = np.rad2deg(
                np.arccos(np.clip((np.trace(T[:3, :3].T @ W[:3, :3]) - 1) / 2, -1, 1))
            )
            color = MINT if d <= 0.5 and a <= 20 else RED
            camera("зал/сейчас/ответ", W, f.K, 2.0)
            rr.log(
                "зал/сейчас/адрес", rr.Points3D([p[nodes[i]]], colors=color, radii=0.48)
            )
            rr.log(
                "зал/сейчас/ошибка",
                rr.LineStrips3D([[r[:3], pred[i]]], colors=color, radii=0.12),
            )
            text = f"Станция {nodes[i]} · ошибка {d:.2f} м и {a:.1f}°"
        group = (
            "случайный вид"
            if r[5] == 0
            else "пара уровней"
            if r[5] == 1
            else f"путь {int(r[5] - 1)}"
        )
        note(
            "разбор",
            f"### Q{i} · {group}\n\n{text}\n\nБлижайшая по контролю {near[i]} · Z камеры {r[2]:.2f} м\n\nВид {j} · станция {j // 6} · компонента {C[j // 6]} · подтверждено {stable[j]} ориентиров\n\nГипотез {len(row['h'])} · решение {row['reason']}",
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
    print("Проверены 4580 тактов и слои карты")


if __name__ == "__main__":
    verify() if "check" in sys.argv else record()
