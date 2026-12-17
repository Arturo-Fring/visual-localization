"""Два синхронных сравнения по 450 кадров в общей системе координат Joint."""

import json

import numpy as np
import viewer
from acquire import O
from desk_view import Desk, scalar
from paired import sensors, winner
from score import label, truth
from spatial import dots, lines, mapping, mesh
from transfer_audit import drives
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
    bp,
    camera,
    doc,
    img,
    note,
    photo,
    rr,
)

viewer.DEST = O / "rerun"
why = {
    "ok": "точно",
    "direction": "нет ракурса",
    "unseen": "вне съёмки",
    "bank": "нет в банке",
    "retrieval": "поиск",
    "gate": "порог",
    "ranking": "выбор",
    "fit": "PnP",
    "matches": "мало пар",
    "wrong_pose": "нет верной позы",
}


def read(name):
    return json.loads((O / (name + ".json")).read_text())


def track(x, y):
    # Цвет каждого короткого сегмента относится к его началу.
    colors = [MINT if ok else RED for ok in y[:-1]]
    return np.stack([x[:-1], x[1:]], 1), colors


def begin(d, title, tabs):
    d.test = title
    d.begin("office", tabs, "кадр")
    return d.tag


def records():
    d = Desk("office")
    workspace = d.view
    t, q = truth()
    H0, stations = world("joint-office")
    V0 = np.linalg.inv(H0)
    f, ex, rgb = sensors()
    cases = read("cases")
    trial = read("trials")["rows"]
    sal = read("full-search")
    live = read("live")["rows"]
    method = {
        "joint": "VLAD",
        "target": "+40",
        "balanced": "Встречные",
        "pano": "Панорамы",
        "root": "RootSIFT",
        "graph": "Граф",
    }
    name = begin(
        d,
        "audit",
        Tabs(
            H(
                V(
                    workspace(
                        "Office · где меняется ответ", "комната/срез сравнение сейчас"
                    ),
                    doc("Сравнение одного RGB", "таблица"),
                    row_shares=[0.61, 0.39],
                ),
                V(
                    img("Запрос", "rgb"),
                    img("VLAD · выбор или первый кандидат", "база"),
                    img("После досъёмки", "досъёмка"),
                ),
                column_shares=[0.63, 0.37],
                name="01 · Разбор",
            ),
            H(
                workspace("Один проход", "комната/срез joint сейчас/gt"),
                workspace("Два направления", "комната/срез balanced сейчас/gt"),
                name="02 · Покрытие",
            ),
            H(
                V(
                    workspace("Опоры и гипотезы", "комната/срез сейчас версии"),
                    doc("Попытки PnP", "гипотезы"),
                ),
                V(
                    img("Запрос", "rgb"),
                    img("SALAD · 852", "salad"),
                    img("Геометрическая подсказка", "oracle"),
                ),
                name="03 · Поиск",
            ),
            H(
                workspace("Симулятор · контроль", "оригинал/срез направления"),
                workspace("RGB-D · граф и обход", "комната/срез связи станции обход"),
                name="04 · Карта",
            ),
            H(
                workspace("Места и маршрут · 45 см", "места граф путь сейчас/gt"),
                workspace("Ограничения", "допуск сейчас/gt"),
                name="05 · Проезд",
            ),
            V(
                bp.TimeSeriesView(origin="/доля", name="Доля точных поз от начала, %"),
                bp.TimeSeriesView(
                    origin="/затраты",
                    name="CPU, мс · проверка кандидатов и полный онлайн",
                ),
                doc("Указатель", "указатель"),
                name="06 · Риск и время",
            ),
            H(
                workspace("Итоговые опоры", "комната/срез сейчас локально"),
                V(img("Запрос", "rgb"), doc("Привязка", "стадия")),
                name="07 · Облако",
            ),
        ),
    )
    mapping(d.name, "base")
    mesh(d.p, d.out, True)
    lines("обход", [d.xyz], GOLD, 0.028)
    lines(
        "направления", np.stack([d.xyz, d.xyz + 0.37 * d.P[:, :3, 2]], 1), BLUE, 0.025
    )
    xy = (V0 @ q)[:, :3, 3]
    for key in ["joint", "balanced"]:
        seg, col = track(xy, [c["methods"][key]["ok"] for c in cases])
        lines(key, seg, col, 0.065, frame=np.arange(449))
    left = np.array([c["methods"]["joint"]["ok"] for c in cases])
    right = np.array([c["methods"]["target"]["ok"] for c in cases])
    lines("сравнение/след", [xy], BLUE, 0.03)
    for ids, key, color in [
        (~left & right, "помогло", MINT),
        (left & ~right, "потеря", GOLD),
        (~left & ~right, "оба", RED),
    ]:
        dots("сравнение/" + key, xy[ids], color, 0.10, frame=np.where(ids)[0])

    def list_ids(mask):
        return ", ".join(map(str, np.where(mask)[0][:18])) or "—"

    note(
        "указатель",
        f"""**Выберите номер на шкале кадр.** Зелёный на вкладке 01 — помогли 40 видов ({list_ids(~left & right)}), золотой — потеря ({list_ids(left & ~right)}), красный — оба мимо. На 02 зелёный — верно, красный — ошибка или отказ. При повторном посещении следы накладываются.

Правильная гипотеза проиграла · {list_ids([c["methods"]["joint"]["reason"] == "ranking" for c in cases])}. Порог · {list_ids([c["methods"]["joint"]["reason"] == "gate" for c in cases])}. Сравнение SALAD на полном банке добавлено после вскрытия. Время проверки без извлечения признаков. Онлайн включает чтение RGB и первый запуск модели.""",
        True,
    )
    total = {k: 0 for k in ("joint", "balanced", "target", "SALAD")}
    for k, c in enumerate(cases):
        rr.set_time("кадр", sequence=k)
        camera("зал/сейчас/gt", V0 @ q[k], rgb.K, 0.64)
        photo("rgb", rgb.rgb(k)[:, :, ::-1])
        text = []
        for key in ["joint", "target"]:
            response = winner(trial[k]["trials"][key])
            if response:
                camera(
                    "зал/сейчас/поза_" + key,
                    stations[response["j"]] @ response["T"],
                    f.K,
                    0.53,
                )
            else:
                rr.log("зал/сейчас/поза_" + key, rr.Clear(recursive=True))

        def show(name, i):
            photo(name, (f.rgb(i) if i < 3034 else ex.rgb(i - 3034))[:, :, ::-1])

        show("oracle", c["oracle"][0])
        for key, title in method.items():
            r = c["methods"][key]
            stats = why[r["reason"]]
            if r["error"]:
                stats += f" · {r['error'][0]:.2f} м / {r['error'][1]:.1f}°"
            text.append(
                f"{title} | {r['id'] if r['id'] is not None else '—'} | {stats}"
            )
            if key in ("joint", "target"):
                i = r["id"] if r["id"] is not None else r["top"][0]
                show("база" if key == "joint" else "досъёмка", i)
                camera("зал/сейчас/" + key, stations[i], f.K, 0.38)
            if key in total:
                total[key] += r["ok"]
        attempts = []
        for key, entries in [
            ("VLAD", trial[k]["trials"]["joint"]),
            ("SALAD", sal[k]["salad"]),
        ]:
            answer = winner(entries)
            if key == "SALAD":
                show("salad", answer["j"] if answer else entries[0]["id"])
                total[key] += int(
                    bool(
                        answer
                        and label(np.linalg.inv(q[k]) @ t[answer["j"]] @ answer["T"])[0]
                    )
                )
            for rank, e in enumerate(entries):
                h = e["h"]
                prop = stations[e["id"]]
                if h:
                    correct = label(np.linalg.inv(q[k]) @ t[e["id"]] @ h["T"])[0]
                    camera("зал/версии/" + key + str(rank), prop @ h["T"], f.K, 0.23)
                    verdict = (
                        "✓" if correct else "×"
                    ) + f" · {h['n']} / {h['score']:.1f}"
                else:
                    rr.log("зал/версии/" + key + str(rank), rr.Clear(recursive=True))
                    verdict = "—"
                attempts.append(
                    f"{key} {rank + 1} | {e['id']} | {e['n']} | {verdict}"
                    + (" ★" if h and answer is h else "")
                )
        note(
            "гипотезы",
            "Поиск | ID | пар | верна · инлайеры / балл\n---|---|---|---\n"
            + "\n".join(attempts),
        )
        base = c["methods"]["joint"]
        note(
            "таблица",
            f"**Q{k}** · к ближайшей оси {c['angle']:.0f}° · M{c['M']} → {base.get('predM', '—')}\n\nМетод | ID вида | 0,5 м и 20° · локально\n---|---|---\n"
            + "\n".join(text)
            + "\n\nМята — помогло +40 · красный — обе ошибки · золото — потеря.",
        )
        idx = base["id"] if base["id"] is not None else base["top"][0]
        j = int(np.searchsorted(d.ids, idx))
        _, _, uv, _, xyz = d.refs[j]
        u, v = np.rint(uv).astype(int).T
        col = f.rgb(idx)[v.clip(0, 359), u.clip(0, 479), ::-1]
        rr.log(
            "зал/локально",
            rr.Points3D(xyz @ d.P[j, :3, :3].T + d.xyz[j], colors=col, radii=0.043),
        )
        note(
            "стадия",
            f"**S{j} · вид {idx}** · {len(xyz)} ориентиров. Зелёный цвет следа означает точную локальную позу. Камеры в карте используют дерево Joint.\n\nПравильные опоры VLAD в восьмёрке · {base['correct']}. Дополнительный выбор по GT · {c['oracle']}.\n\nОшибка в общей системе, м · "
            + ", ".join(
                f"{key} {v[0]:.2f}" for key, v in c.get("world_errors", {}).items()
            ),
        )
        for key, value in total.items():
            scalar("доля/" + key, 100 * value / (k + 1))
        scalar("затраты/проверка", base["ms"])
        scalar("затраты/онлайн", live[k]["ms"])
    viewer.finish(name)


def studio():
    d = Desk("office")
    q = drives()["studio"]
    data = np.load(O / "studio-xy.npz")
    labels = {
        "joint_joint-office": "Joint",
        "room_both_office": "XFeat×2",
        "ROOM_office": "ROOM",
        "Relay_fresh": "Relay",
    }
    tag = begin(
        d,
        "legacy",
        H(
            V(
                d.view("Office · те же RGB", "комната/срез ход ответы"),
                bp.TimeSeriesView(
                    origin="/ошибка", name="XY, м · обрезка графика на 3 м"
                ),
                row_shares=[0.72, 0.28],
            ),
            V(img("STUDIO", "rgb"), doc("Общие координаты", "решение")),
            column_shares=[0.6, 0.4],
        ),
    )
    T = world("joint-office")[0]

    def xyz(a):
        return np.c_[(a - T[:2, 3]) @ T[:2, :2], np.full(len(a), 0.7)]

    lines("ход", [xyz(data["truth"])], BLUE, 0.035)
    for k, y in enumerate(data["truth"]):
        rr.set_time("кадр", sequence=k)
        photo("rgb", q.rgb(k * 4)[:, :, ::-1])
        points = [y]
        tags = ["GT"]
        colors = [WHITE]
        info = []
        for key, title in labels.items():
            point = data[key][k]
            err = np.linalg.norm(point - y)
            status = "отказ" if np.isnan(err) else "другая карта"
            if np.isfinite(err):
                points.append(point)
                colors.append(MINT if err <= 0.5 else RED)
                tags.append(title)
                scalar("ошибка/" + title, min(err, 3))
                status = f"{err:.3f} м"
            info.append(f"{title} | {status}")
        rr.log(
            "зал/ответы",
            rr.Points3D(
                xyz(np.array(points)),
                labels=[
                    tag
                    if i == 0
                    or np.min(np.linalg.norm(np.array(points[:i]) - pt, axis=1)) > 0.9
                    else ""
                    for i, (tag, pt) in enumerate(zip(tags, points))
                ],
                colors=colors,
                radii=0.12,
            ),
        )
        note(
            "решение",
            f"""**Q{k} · исходный кадр {4 * k} · M{data["M"][k]}**

Метод | Ошибка XY
---|---
"""
            + "\n".join(info)
            + """

Зелёный ≤ 0,5 м. Отказ не имеет точки. Белый — эталон. У совпадающих точек видна только первая подпись.

Joint · один проход RGB-D, одиночный запрос. XFeat×2 · тот же локализатор и двухпроходная привязка ROOM stereo. ROOM и Relay fresh используют полную историю 8 Гц. Оценка на каждом четвёртом кадре с шагом 0,5 с. Оценочные позы доступны только после локализации.""",
        )
    viewer.finish(tag)


if __name__ == "__main__":
    import sys

    {"audit": records, "legacy": studio}[sys.argv[1]]()
