"""Инженерный разбор полей, планов и срывов на одной шкале записи."""

import colorsys
import json
import sys

import numpy as np
import rerun as rr
import rerun.blueprint as bp
from field_data import BASE, N_DIR, RINGS, ROUND, THIRD, D, H, Map, P

sys.path.append(".lab/envs/local-matching/lib/python3.12/site-packages")
import cv2

ink = (27, 44, 74)
teal = (0, 140, 126)
red = (205, 49, 66)
blue = (43, 98, 220)
amber = (244, 156, 29)
snow = (249, 249, 245)
mist = (201, 213, 224)
start = N_DIR * RINGS
m = Map()
labels = np.load(H / "regions.npz")["labels"]
mask = labels >= 0
xy = m.xy[mask]
lo, hi = xy.min(0), xy.max(0)
aim = np.r_[(lo + hi) / 2, 0]
span = max(hi - lo)
q = dict(np.load(P / "eval/probes.npz"))
err = dict(np.load(P / "eval/errors.npz"))
tab = dict(np.load(P / "features.npz"))
prob = np.load(P / ("forecast3.npz" if THIRD else "forecast2.npz"))["full_trees"]
angles = tab["angles"]
n = int(tab["grid"])
grid = tab["centers"][:n, :2]
areas = dict(np.load(P / "groups.npz"))
stations = dict(np.load(P / "actions.npz"))
received = dict(np.load(P / "received.npz"))
move = "rim_move" if THIRD else "risk"
audit = json.loads((P / "eval/audit.json").read_text())
sequence = json.loads((P / "eval/sequence.json").read_text())
diag = json.loads((P / "eval/diagnostics.json").read_text())


def scene(title, paths):
    eye = bp.EyeControls3D(
        position=aim + [0, 0, 1.35 * span], look_target=aim, eye_up=[0, 1, 0]
    )
    return bp.Spatial3DView(
        name=title,
        origin="/map",
        contents=["+ /map/" + s + "/**" for s in paths.split()],
        eye_controls=eye,
        background=snow,
        line_grid=False,
    )


def layout():
    def panel(root, title):
        return bp.Spatial2DView(origin="/" + root, name=title, background=snow)

    def note(root, title):
        return bp.TextDocumentView(origin="/" + root, name=title)

    def tab(title, main, *side):
        return bp.Horizontal(
            main, bp.Vertical(*side), column_shares=[1.9, 1], name=title
        )

    return bp.Blueprint(
        bp.Tabs(
            tab(
                "01   Направления",
                scene(
                    "Прогноз до съёмки · красный 0  /  охра 0,5  /  бирюза 1",
                    "base field outline compass",
                ),
                scene("Неопределённость · тёмное — выше", "base entropy"),
                note("legend", "Как читать карту"),
            ),
            tab(
                "02   Ракурсы",
                scene(
                    "Средний успех по углам · контрольная позиция",
                    "base mean outline choice",
                ),
                panel("best", "Лучший прогноз"),
                panel("worst", "Худший прогноз"),
                note("choice_note", "Прогноз и эксперимент"),
            ),
            tab(
                "03   Неоднозначность",
                scene(
                    "Сходство с удалённым эталоном · красное выше",
                    "base confusion mistakes",
                ),
                panel("probe", "Запрос"),
                panel("alias", "Ближайший по SALAD"),
                note("alias_note", "Ошибка визуального поиска"),
            ),
            tab(
                "04   Досъёмка",
                scene(
                    "Новые станции · основной и вспомогательный луч",
                    "base new selected",
                ),
                scene("Повороты на старых станциях", "base rotate"),
                panel("survey", "Новый кадр"),
                note("actions", "Исполнение плана"),
            ),
            tab(
                "05   Изменения",
                scene(
                    "Повороты · исправленные и новые грубые ошибки", "base gains_rotate"
                ),
                scene("Перемещение камеры", "base gains_move"),
                note("gain", "Изменение при равной цене"),
            ),
            tab(
                "06   Иерархия",
                scene("Совместное разбиение · рёбра исходного графа", "multi edges"),
                scene("Разбиение по координатам", "geometry"),
                note("groups", "Однородность и независимая проверка"),
            ),
            tab(
                "07   Поток",
                scene(
                    "Причинная оценка без команд роботу",
                    "multi isolated trail truth raw track",
                ),
                panel("stream", "Пассивная RGB-камера"),
                note("tracking", "Восстановление после потери позиции"),
            ),
            tab(
                "08   Ложное совпадение",
                scene(
                    "Ошибки PnP более 2 м · стрелка к принятой позиции",
                    "base isolated error",
                ),
                panel("misplaced", "Запрос"),
                panel("witness", "Ближайший по позе вид к ложному решению"),
                note("incorrect", "Разбор совпадения"),
            ),
            bp.Horizontal(
                note("score", "Надёжность прогноза"),
                note("budget", "Станции и результат"),
                note("places", "Фиксированные мелкие адреса"),
                name="09   Итоги",
            ),
        )
    )


def xyz(a, z):
    return np.c_[a, np.full(len(a), z)]


def points(key, a, c, r, z, static=True):
    rr.log("map/" + key, rr.Points3D(xyz(a, z), colors=c, radii=r), static=static)


def text(path, s, static=True):
    rr.log(path, rr.TextDocument(s), static=static)


def photo(key, path):
    im = cv2.imread(str(path))
    ok, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    rr.log(key, rr.EncodedImage(contents=b.tobytes(), media_type="image/jpeg"))


def arrows(key, loc, yaw, length, colors, static=True):
    rr.log(
        "map/" + key,
        rr.Arrows3D(
            origins=xyz(loc, 0.28),
            vectors=xyz(
                np.c_[np.cos(yaw), np.sin(yaw)] * np.asarray(length).reshape(-1, 1), 0
            ),
            colors=colors,
            radii=0.036 if static else 0.06,
        ),
        static=static,
    )


def ramp(v, palette=(red, (247, 183, 66), teal)):
    return np.column_stack(
        [
            np.interp(v, np.linspace(0, 1, len(palette)), c)
            for c in zip(*palette, strict=True)
        ]
    ).astype("uint8")


def shade(keys):
    return (
        np.array([colorsys.hsv_to_rgb((k * 0.618) % 1, 0.39, 0.91) for k in keys]) * 255
    )


def static_layers():
    rr.log("map", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    points("base", xy, mist, 0.074, 0)
    free = (np.load(H / "eval/physical.npz")["code"] == 4).astype("uint8")
    _, cc = cv2.connectedComponents(free, connectivity=4)
    part = np.bincount(cc.ravel())[1:].argmax() + 1
    isolated = (cc != part) & (cc > 0)
    if isolated.any():
        points("isolated", m.xy[isolated], (236, 177, 150), 0.071, -0.11)
    interior = cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8"))
    points("outline", m.xy[mask & (interior == 0)], ink, 0.047, 0.37)
    points("mean", grid, ramp(prob[:n].mean(1)), 0.27, 0.05)
    a = np.clip(prob[:n], 1e-8, 1 - 1e-8)
    entropy = -(a * np.log2(a) + (1 - a) * np.log2(1 - a)).mean(1)
    points("entropy", grid, ramp(entropy, ((230, 235, 237), blue, ink)), 0.27, 0.05)
    confusion = tab["x"][:n, :, 5].mean(1)
    l, h = np.percentile(confusion, [5, 95])
    points(
        "confusion",
        grid,
        ramp((confusion - l) / (h - l), ((206, 226, 240), amber, red)),
        0.26,
        0.05,
    )
    bad = err["pnp"] > 2
    if bad.any():
        points("mistakes", q["xy"][bad], ink, 0.14, 0.4)
    for name, k in [("multi", "gsvp"), ("geometry", "g")]:
        points(name, xy, shade(areas[k][labels[mask]]).astype("uint8"), 0.074, 0)
    graph = json.loads((H / "graph.json").read_text())
    lines = [xyz(m.xy[tuple(np.array(link["path"]).T)], 0.1) for link in graph["links"]]
    rr.log("map/edges", rr.LineStrips3D(lines, radii=0.029, colors=ink), static=True)
    for k, key in [(move, "new"), ("rotate", "rotate")]:
        act = stations[k]
        seen = received[k][:, 0] >= 0
        ok = np.isin(np.arange(len(act)), np.load(P / f"poses_{k}.npz")["order"])
        loc = tab["centers"][act[:, 0], :2]
        color = np.array(
            [teal if v else amber if t else red for v, t in zip(ok, seen, strict=True)]
        )
        points(key + "/stations", loc, color, 0.135, 0.16)
        arrows(
            key + "/rays",
            np.repeat(loc, 2, axis=0),
            angles[act[:, 1:]].ravel(),
            np.tile([0.93, 0.56], len(act)),
            np.repeat(color, 2, axis=0),
        )
        after = err["pnp_" + k + "_1"]
        miss = np.isnan(err["pnp"])
        for title, sel, c, z in [
            ("unchanged", miss & np.isnan(after), amber, 0.10),
            ("recovered", miss & (after <= 0.25), teal, 0.19),
            ("gross", miss & (after > 2), red, 0.31),
        ]:
            if sel.any():
                points(
                    "gains_" + ("move" if key == "new" else key) + "/" + title,
                    q["xy"][sel],
                    c,
                    0.13 if title != "gross" else 0.2,
                    z,
                )
    text(
        "gain",
        "Только исходные отказы PnP. Бирюза — XY до 25 см, красный — дальше 2 м, охра — отказ сохранился. Несколько углов могут совпасть на плане.\n\nДополнительные точные / грубые ответы\n"
        + "\n".join(
            f"{k}    +{v[-1][3]} / +{v[-1][4]}" for k, v in diag["budgets"].items()
        ),
    )
    text(
        "groups",
        "Оба разбиения связны на сетке. Контраст по соседству Уорда. Слева и справа сравниваются разные границы при равной мощности.\n\nВнутригрупповой разброс\nгеометрия → совместная модель\n"
        + "\n".join(
            f"{k}   {sequence['shape']['g'][k]:.4f} → {sequence['shape']['gsvp'][k]:.4f}"
            for k in ("semantic", "visual", "predict", "chance")
        )
        + "\n\nЛинии показывают пути исходного графа. Цвет обозначает принадлежность области.",
    )
    text(
        "score",
        f"{D.name.upper()}   ·   серия {ROUND}\n\nРазмер / факт / прогноз / Brier\n"
        + "\n".join(
            f"{k}\n{v['n']}   {v['observed']:.1%}   {v['forecast']['full_trees'][0]:.1%}   {v['forecast']['full_trees'][1]:.3f}"
            for k, v in diag.items()
            if k in ("inside", "outside", "all", "long_snap")
        )
        + "\n\nЗдесь показана исходная v2. Вкладки 01 и 02 используют "
        + ("refit." if THIRD else "v2.")
        + ("\nКольца Mid входят в обучение." if D.name == "mid" else ""),
    )
    text(
        "budget",
        "Попытки / регистрация / ориентиры / прирост точных / грубых\n"
        + "\n\n".join(
            k + "\n" + "\n".join("   ".join(map(str, row)) for row in rows)
            for k, rows in diag["budgets"].items()
        ),
    )
    text(
        "places",
        "Правильный ближайший адрес / грубые XY / верный внутри маски с отсечкой 25 см\n"
        + "\n".join(
            f"{k}   {v['place']} / {v['gross']} / {v['strict_inside']}"
            for k, v in sequence["methods"].items()
            if k
            in (
                "salad",
                "xy",
                "fine",
                "g_stay",
                "gsvp_stay",
                "base_single",
                "base_graph",
                "rotate_graph",
                "rotate_speed",
                move + "_graph",
            )
        ),
    )


def show(d):
    return "отказ" if not np.isfinite(d) else f"{d:.2f} м"


def samples():
    # Каждый слой перематывается по своей выборке на общей шкале 0…1199.
    for j, a in enumerate(angles):
        rr.set_time("кадр", sequence=j * 1200 // len(angles))
        points("field", grid, ramp(prob[:n, j]), 0.27, 0.05, False)
        arrows(
            "compass",
            np.array([lo + [0.05 * span, 0.08 * span]]),
            np.array([a]),
            span * 0.10,
            ink,
            False,
        )
        text(
            "legend",
            f"{D.name.upper()}    /    серия {ROUND}\nАзимут {np.degrees(a):.1f}° от оси X против часовой.\n\nЦвет — ожидаемый успех PnP в радиусе 25 см. Контур ограничивает места. Прогноз снаружи не означает доступность для робота.\n\nСправа — средняя бинарная энтропия по 32 направлениям, 0…1 бит. Это неопределённость исхода по модели.\n\nПерематывайте «кадр». Реальный индекс последовательности только во вкладке 07. Остальные вкладки показывают отдельные выборки.",
            False,
        )
    for k in range(RINGS):
        rr.set_time("кадр", sequence=k * 1200 // RINGS)
        pos = q["xy"][k * N_DIR]
        idx = np.argmin(np.linalg.norm(tab["centers"][:, :2] - pos, axis=1))
        ids = np.arange(k * N_DIR, (k + 1) * N_DIR)
        values = prob[
            idx,
            np.rint(q["yaw"][ids] * len(angles) / (2 * np.pi)).astype(int)
            % len(angles),
        ]
        high, low = ids[values.argmax()], ids[values.argmin()]
        arrows(
            "choice",
            np.tile(pos, (2, 1)),
            q["yaw"][[high, low]],
            1.8,
            [blue, ink],
            False,
        )
        for tag, i in [("best", high), ("worst", low)]:
            photo(tag, P / "probes" / f"{i:05}.png")
        text(
            "choice_note",
            f"Позиция {k + 1} / 96   ·   12 направлений\nСиний    {values.max():.0%}    {show(err['pnp'][high])}\nТёмный   {values.min():.0%}    {show(err['pnp'][low])}\nДо центра поля {np.linalg.norm(tab['centers'][idx, :2] - pos):.2f} м. Угол выбран до RGB.",
            False,
        )
    for j, k in enumerate(np.flatnonzero(received[move][:, 0] >= 0)):
        rr.set_time("кадр", sequence=j * 1200 // int((received[move][:, 0] >= 0).sum()))
        i, a, _ = stations[move][k]
        arrows("selected", tab["centers"][[i], :2], angles[[a]], 1.4, blue, False)
        photo("survey", P / "survey" / f"{received[move][k, 0]:05}.png")
        v = audit["survey_checks"][move]
        text(
            "actions",
            f"{move}    ·    станция {k + 1}\nСиний — выбранный кадр. Длинный луч — основной.\n{v['attempts']} попыток, {v['feasible']} доступны, {v['registered']} зарегистрированы.\nБирюза — успех, красный — недоступна, охра — нет регистрации.",
            False,
        )
    sim = np.load(P / "similarity.npy")
    refs = m.ids[m.anchor]
    picks = np.argsort(-err["salad"])[:64]
    for j, i in enumerate(picks):
        rr.set_time("кадр", sequence=j * 1200 // len(picks))
        r = int(sim[i].argmax())
        photo("probe", P / "probes" / f"{i:05}.png")
        photo("alias", D / "rgb" / f"{refs[r]:05}.png")
        arrows(
            "mistakes/link",
            q["xy"][[i]],
            np.array([np.arctan2(*(m.xyz[m.anchor][r, :2] - q["xy"][i])[::-1])]),
            err["salad"][i] / q["scale"],
            ink,
            False,
        )
        text(
            "alias_note",
            f"Пример {j + 1} из 64 наибольших ошибок SALAD. Запрос {i}, эталон {refs[r]}.\nСходство {sim[i, r]:.3f}   ·   {show(err['salad'][i])}\nPnP    {show(err['pnp'][i])}\nСтрелка к найденному эталону. Тёмные точки — ошибки PnP >2 м. Фон — среднее сходство опор с дальними видами, шкала 5…95-го процентиля.",
            False,
        )
    method = "turn_cover" if ROUND > 1 else "rotate"
    rows = json.loads((P / f"rescue_{method}_1.json").read_text())
    losses = err[f"pnp_{method}_1"]
    cases = np.flatnonzero(losses > 2)
    if not len(cases):
        cases = np.array([np.nanargmax(losses)])
    ref = m.xyz[m.anchor, :2]
    for j, i in enumerate(cases):
        rr.set_time("кадр", sequence=j * 1200 // len(cases))
        row = rows[i]
        est = m.metric(row["center"])[:2]
        delta = est - q["xy"][i]
        direction = m.basis.T @ np.array(row["R"])[2]
        cost = np.linalg.norm(ref - est, axis=1) + 2 * (
            1 - np.cos(m.angle()[m.anchor] - np.arctan2(direction[1], direction[0]))
        )
        near = refs[cost.argmin()]
        photo("misplaced", P / "probes" / f"{i:05}.png")
        photo("witness", D / "rgb" / f"{near:05}.png")
        arrows(
            "error",
            q["xy"][[i]],
            np.array([np.arctan2(delta[1], delta[0])]),
            np.linalg.norm(delta),
            red,
            False,
        )
        source = "резерв" if np.isnan(err["pnp"][i]) else "основная карта"
        text(
            "incorrect",
            f"{method}   ·   пример {j + 1} / {len(cases)}\nЗапрос {i}, {source}\nОшибка {show(losses[i])}    ·    {row['n']} инлайеров\nИсходный PnP    {show(err['pnp'][i])}\nrotate    {show(err['pnp_rotate_1'][i])}\n\nЭталон {near} подобран по позиции и направлению оценки для объяснения, верификация им не проводилась. При отсутствии грубых ошибок показана максимальная.",
            False,
        )
    pred = dict(np.load(P / "sequences.npz"))
    old = np.load(BASE / D.name / "features.npz")["centers"][:, :2]
    former = np.load(BASE / D.name / "forecast2.npz")["full_trees"]
    extended = BASE.with_name("field-third") / D.name
    new = np.load(extended / "features.npz")["centers"][:, :2]
    later = np.load(extended / "forecast3.npz")["full_trees"]
    for i in range(1200):
        j, k = divmod(i, 150)
        if k % 8 and k != 149 and not (j in (2, 7) and 71 <= k <= 83):
            continue
        rr.set_time("кадр", sequence=i)
        ix = i + start
        pos = q["xy"][ix]
        begin = ix - k + (75 if j in (2, 7) and k >= 75 else 0)
        points("trail", q["xy"][begin : ix + 1], ink, 0.079, 0.13, False)
        arrows("truth", pos[None], q["yaw"][[ix]], 1.15, blue, False)
        photo("stream", P / "probes" / f"{ix:05}.png")
        rows = []
        for path, method, c, r, z in [
            ("raw", "base_single", red, 0.26, 0.27),
            ("track", "rotate_graph", teal, 0.16, 0.51),
        ]:
            value = pred[method][i]
            if np.isfinite(value).all():
                points(path, value[None], c, r, z, False)
            else:
                rr.log("map/" + path, rr.Clear(recursive=True))
            rows.append(show(np.linalg.norm(pos - value) * q["scale"]))
        # Для прежних серий это разбор ошибки задним числом, не вход в фильтр.
        d0 = np.linalg.norm(old - pos, axis=1)
        d1 = np.linalg.norm(new - pos, axis=1)
        a = int(np.rint(q["yaw"][ix] * len(angles) / (2 * np.pi))) % len(angles)
        msg = f"\n\nДиагностика по контрольной позе\nv2    {former[d0.argmin(), a]:.0%}    узел в {d0.min():.2f} м\nrefit    {later[d1.argmin(), a]:.0%}    узел в {d1.min():.2f} м"
        text(
            "tracking",
            f"Проход {j}    /    кадр {k}    /    RGB {ix}\nСиняя стрелка — контрольная поза\nКрасный — исходный PnP    {rows[0]}\nБирюза — повороты + граф    {rows[1]}\n\nПодмена пути на кадре 75 в проходах 2 и 7. Фильтр не предупреждён. Горячие точки шкалы — 375 и 1125.\n\nПерсиковый фон — изолированные клетки контроля. След после перестановки.{msg}",
            False,
        )


if __name__ == "__main__":
    rr.init(f"field_{D.name}_{ROUND}", strict=True)
    rr.save(P / "localizability.tmp.rrd", default_blueprint=layout())
    static_layers()
    samples()
    rr.disconnect()
    (P / "localizability.tmp.rrd").replace(P / "localizability.rrd")
