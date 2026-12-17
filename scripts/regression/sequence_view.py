"""Два пространственных контроля. Геометрия симуляции доступна только при просмотре."""

import numpy as np
import viewer
from desk_view import CELL, Desk, link
from levels import graph
from sequence import OUT, read, stream
from sequence_score import targets
from spatial import dots, lines, mapping
from transfer_score import world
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
)

viewer.DEST = OUT


def levels():
    g, cols, _ = graph()
    multiple = [
        sorted(ids, key=lambda i: g.nodes[i]["p"][2])
        for ids in cols.values()
        if len(ids) > 1
    ]
    pts = np.array([[g.nodes[i]["p"] for i in ids] for ids in multiple])
    view = viewer.world
    viewer.start(
        "wheel-levels",
        H(
            view(
                "Dust II · проходы Wheel", "переходы уровни", pts.reshape(-1, 3), True
            ),
            view(
                "Одинаковые XY · разные поверхности", "уровни", pts.reshape(-1, 3), True
            ),
        ),
    )
    lines("переходы", [e["xyz"] for _, _, e in g.edges(data=True)], BLUE, 0.035)
    for k, (name, col) in enumerate([("низ", MINT), ("верх", GOLD)]):
        dots(
            "уровни/" + name,
            pts[:, k],
            col,
            0.21,
            node=[ids[k] for ids in multiple],
            z=pts[:, k, 2],
        )
    lines("уровни/запрещённая_склейка", pts, RED, 0.02, gap=pts[:, 1, 2] - pts[:, 0, 2])
    viewer.finish("wheel-levels")


def office():
    d = Desk("office")
    data = read("new")
    m = read("office-bank")
    P = np.asarray(m["P"])
    Q = np.linalg.inv(world("joint-office")[0]) @ targets("new", data, m)[1]
    q = stream("new")
    d.test = "passive"
    d.begin(
        "office",
        Tabs(
            H(
                d.view(
                    "Проверка позы · история и текущие измерения", "комната/срез сейчас"
                ),
                V(img("Запрос", "rgb"), doc("Решение и конкуренты", "разбор")),
                column_shares=[0.65, 0.35],
                name="01 · Выбор",
            ),
            H(
                d.view(
                    "Дефицит и 40 обратных направлений",
                    "комната/срез съёмка сейчас/ответ",
                ),
                d.view("Связи опор и ошибки", "станции связи след сейчас"),
                name="02 · Обследование",
            ),
            H(
                d.view("M106 → M170 · запрос 11", "места путь сейчас/ответ"),
                d.view("Габарит и опора", "допуск путь сейчас/ответ"),
                name="03 · Проезд",
            ),
        ),
        "кадр",
    )
    mapping("joint-office", "base")
    n = len(m["ids"])
    xyz = P[:n, :3, 3]
    axes = P[:n, :3, 2]
    gap = np.min(
        np.linalg.norm(xyz[:, None] - xyz, axis=2) + 3 * (1 + axes @ axes.T), axis=1
    )
    dots(
        "съёмка/дефицит",
        xyz,
        np.where((gap > 2)[:, None], RED, BLUE),
        0.06,
        deficit=gap,
    )
    ends = P[n:, :3, 3]
    lines(
        "съёмка/досъёмка",
        np.stack([ends, ends + P[n:, :3, 2]], 1),
        GOLD,
        0.07,
        id=np.arange(n, len(P)),
    )
    auto = np.load(d.p / "auto.npz")
    cells = np.array(read("live")["rows"][11]["ij"])
    lines(
        "путь",
        [np.c_[cells * CELL + auto["origin"], auto["floor"][tuple(cells.T)] + 0.65]],
        GOLD,
        0.08,
    )
    labels = {
        "single": "новый PnP",
        "linked": "связь с предыдущей позой",
        "flow": "повторный PnP по LK",
        "weak": "недостаточно данных",
        "ambiguous": "конфликт",
    }
    colors = []
    for i, r in enumerate(data["rows"]):
        rr.set_time("кадр", sequence=i)
        rr.log("зал/сейчас", rr.Clear(recursive=True))
        photo("rgb", q.rgb(i)[:, :, ::-1])
        camera("зал/сейчас/эталон", Q[i], q.K, 0.55)
        trace = r["trace"]
        prev = trace["previous"]

        def pose(h, P=P):
            return P[h["j"]] @ h["T"]

        a = r["answers"]["fresh"]
        colors.append(
            GOLD
            if not a
            else (MINT if np.linalg.norm(pose(a)[:3, 3] - Q[i, :3, 3]) <= 0.5 else RED)
        )
        if a:
            camera("зал/сейчас/ответ", pose(a), q.K, 0.83)
        if prev:
            camera("зал/сейчас/прошлая", pose(prev), q.K, 0.32)
        table = []
        for h in r["h"]:
            j = h["j"]
            point = pose(h)[:3, 3]
            linked = j in trace["near"]
            if prev:
                link(
                    "зал/сейчас/связь/" + str(j),
                    [[pose(prev)[:3, 3], point]],
                    MINT if linked else RED,
                )
            F = np.zeros((6, 6))
            F[np.triu_indices(6)] = h["F"]
            C = np.linalg.pinv(F + np.triu(F, 1).T)[:3, :3]
            val, V0 = np.linalg.eigh(C)
            axis = pose(h)[:3, :3] @ V0 * np.sqrt(val.clip(0))
            rr.log(
                f"зал/сейчас/возможные/{j}",
                rr.Points3D([point], radii=0.09, colors=BLUE, labels=[str(j)]),
                rr.AnyValues(
                    logit=h["logit"],
                    photo=h["photo"],
                    sigma=np.sqrt(val.clip(0)).tolist(),
                ),
            )
            rr.log(
                f"зал/сейчас/оси/{j}",
                rr.LineStrips3D(
                    [[point - v, point + v] for v in axis.T], colors=WHITE, radii=0.018
                ),
            )
            table.append(
                f"{j} | {h['n']} | {h['photo']:.2f} | {h['logit']:.2f} | {'да' if linked else '—'}"
            )
        note(
            "разбор",
            f"**Q{i} · {labels[trace['reason']]}** · опора {a['j'] if a else '—'} · подтверждение до кадра {int(trace['confirmed'])}\n\nОпора | n | NCC | логит | связь\n---|---|---|---|---\n"
            + "\n".join(table)
            + "\n\nЗелёный отрезок допускает переход, красный запрещает. Белые оси — локальная σ без поправки на смещение. Большая камера — ответ, средняя — эталон. Вкладка 02 показывает ошибку центра, золотым отмечен отказ.",
        )
    dots("след", Q[:, :3, 3], colors, 0.075, frame=np.arange(len(Q)))
    viewer.finish(d.tag)


def verify():
    from rerun.experimental import RrdReader

    expected = {"/rgb", "/разбор", "/зал/сейчас/эталон"}
    frames = {name: set() for name in expected}
    for chunk in RrdReader(str(OUT / "passive-office.rrd")).store().stream():
        key = str(chunk.entity_path)
        if key in expected:
            batch = chunk.to_record_batch()
            frames[key].update(batch.column("кадр").to_numpy())
    assert all(ids == set(range(450)) for ids in frames.values())
    paths = {
        str(c.entity_path)
        for c in RrdReader(str(OUT / "wheel-levels.rrd")).store().stream()
    }
    assert {"/зал/уровни/низ", "/зал/уровни/верх", "/зал/переходы"} <= paths
    print("Проверены 450 тактов, два уровня Wheel и переходы.")


if __name__ == "__main__":
    import sys

    if "check" in sys.argv:
        verify()
    else:
        office()
        levels()
