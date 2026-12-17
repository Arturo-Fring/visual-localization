"""Единая карта, станция, спорное ребро и локализация в общей системе координат."""

import json
import sys

import numpy as np
import viewer
from catalog import paths
from control import align
from infer import Policy
from measure import actual, error
from profiles import CELL, read
from rigid import check, image
from route import Planner
from sensors import REPORT, B, Sensor, bank, folder
from spatial import dots, lines, mapping, mesh
from viewer import (
    BG,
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
    paired,
    photo,
    rr,
    world,
)
from vision import angle, features, lift, match, move

viewer.DEST = B / "rerun"


def load(path):
    return json.loads(path.read_text())


def scalar(name, v):
    rr.log(name, rr.Scalars(float(v)))


def link(path, points, color):
    rr.log(path, rr.LineStrips3D(points, colors=color, radii=0.035))


class Desk:
    def __init__(self, test):
        self.test = test
        self.site = "office" if test == "office2" else test
        self.name = "joint-office" if self.site == "office" else "joint"
        self.root = B / self.site
        self.p, self.out, _, _ = paths(self.name)
        self.policy = Policy(self.root)
        self.m = self.policy.map
        self.P = Planner(key=self.name).poses
        self.xyz = self.P[:, :3, 3]
        self.ids = self.m["ids"]
        self.f = Sensor(self.site)
        self.refs = bank(self.f, self.ids)
        self.q = Sensor(test, True)
        self.edges = load(self.root / "links.json")
        self.rows = load(B / (test + "-decisions.json"))["rows"]

    def view(self, title, layers, tilt=False):
        return world(title, layers, self.xyz, tilt)

    def begin(self, name, tabs, axis=None, full=False):
        self.tag = self.test + "-" + name
        viewer.start(self.tag, tabs, axis)
        with np.load(self.p / "surface.npz") as data:
            xyz, rgb = data["v"], data["color"]
        for key, mask in [("срез", xyz[:, 2] < 0.85), ("верх", xyz[:, 2] >= 0.85)]:
            if key == "верх" and not full:
                continue
            sel = np.flatnonzero(mask)[:: 1 if full else 3]
            dots("комната/" + key, xyz[sel], rgb[sel], 0.023 if full else 0.032)
        dots(
            "станции",
            self.xyz,
            WHITE,
            0.046,
            id=np.arange(len(self.ids)),
            frame=self.ids,
        )
        for group, col in [("chain", BLUE), ("sparse", MINT), ("loop", GOLD)]:
            selected = [(k, e) for k, e in enumerate(self.edges) if e["kind"] == group]
            if not selected:
                continue
            ij = np.array([[e["i"], e["j"]] for k, e in selected])
            lines(
                "связи/" + group,
                self.xyz[ij],
                col,
                0.014,
                edge=[k for k, e in selected],
                i=ij[:, 0],
                j=ij[:, 1],
                inliers=[e["inliers"] for k, e in selected],
            )

    def overview(self, profile="base", index=None, goal=None):
        folder, c, g = read(self.name, profile)
        stats = load(REPORT / ("scores-" + self.test + ".json"))
        request = stats["route"]
        if index is None:
            index = request["query"]
        if goal is None:
            goal = request["target"]
        h = self.rows[index]["choices"]["pnp"]
        plan = Planner(profile, key=self.name)
        status, ij = plan.plan(h, goal)
        tabs = Tabs(
            H(
                self.view("Метрическая карта", "комната/срез станции связи/chain план"),
                V(img("Кадр локализации", "кадр"), doc("Как читать карту", "итог")),
                column_shares=[0.7, 0.3],
                name="01 · Обследование",
            ),
            H(
                self.view("Места и маршрут", "места граф план"),
                self.view("Причины отказов", "допуск правка план"),
                name="02 · Проезд",
            ),
            Tabs(
                self.view("Восстановленные поверхности", "комната станции связи", True),
                self.view("Граф преобразований", "комната/срез станции связи"),
                self.view("Габарит и правки", "база разница правка"),
                self.view("Профиль пола", "метры"),
                self.view("Уклон, °", "градусы"),
                self.view("Неровность, мм", "мм"),
                name="03 · Слои",
            ),
            H(
                self.view("Симулятор · контроль", "оригинал/срез станции"),
                self.view("Только RGB-D", "комната/срез станции"),
                name="04 · Источник",
            ),
            H(
                bp.GraphView(origin="/места", name="Физическая смежность"),
                doc("Проверка", "результат"),
                column_shares=[0.66, 0.34],
                name="05 · Граф M",
            ),
        )
        self.begin("map-" + profile, tabs, full=True)
        mapping(self.name, profile)
        mesh(self.p, self.out, True)
        photo("кадр", self.q.rgb(self.rows[index]["i"])[:, :, ::-1])
        a = np.load(self.p / "auto.npz")
        auto = np.load(folder / "automatic.npz")
        ok = auto["known"]
        points = np.c_[np.argwhere(ok) * CELL + a["origin"], a["floor"][ok] + 0.04]
        for k, v, l, u in [
            ("метры", a["floor"], -0.12, 0.12),
            ("градусы", auto["slope"], 0, c["parameters"]["slope"]),
            ("мм", auto["residual"] * 1000, 0, c["parameters"]["step"] * 1000),
        ]:
            t = ((v[ok, None] - l) / (u - l)).clip(0, 1)
            dots(
                k,
                points,
                ((1 - t) * np.array(BLUE) + t * np.array(RED)).astype("u1"),
                0.032,
                value=v[ok],
            )
        if ij:
            xy = np.asarray(ij) * CELL + a["origin"]
            lines(
                "план/путь",
                [np.c_[xy, a["floor"][tuple(np.array(ij).T)] + 0.64]],
                GOLD,
                0.067,
            )
            rr.log(
                "зал/план/цель",
                rr.Points3D(
                    np.c_[xy[[0, -1]], [0.78, 0.78]],
                    colors=[MINT, GOLD],
                    labels=["RGB", f"M{goal}"],
                    radii=0.16,
                ),
                static=True,
            )
        labels = [f"M{k}" for k in range(len(g["centers"]))]
        rr.log(
            "места",
            rr.GraphNodes(
                labels,
                labels=labels,
                positions=g["centers"] * [4, -4],
                colors=BLUE,
                radii=6,
                show_labels=True,
            ),
            rr.GraphEdges(
                [[labels[i], labels[j]] for i, j in g["edges"]], graph_type="undirected"
            ),
            static=True,
        )
        s = c["stats"]
        detail = f"{(len(ij) - 1) * CELL:.2f} м" if ij else status
        note(
            "итог",
            f"""## {self.test} · RGB {index} → M{goal}
**{detail}** · сторона {c["parameters"]["side"]} м · {s["area"]:.1f} м²

Белые S — {len(self.ids)} станций. Голубая цепь задаёт преобразования. Золотой маршрут идёт по проверенным клеткам. Выбор точки показывает ID и номер RGB-D. Выбор линии показывает номер ребра.

**Проезд** · {s["places"]} мест M и {s["edges"]} контактов. Зелёный — допуск, серый — нет опоры, жёлтый — уклон, оранжевый — перепад, красный — препятствие, сиреневый — габарит.

В слоях значение клетки доступно при выборе. Верх помещения и эталон вынесены отдельно. Меняйте профиль через STUDIO.""",
            True,
        )
        note(
            "результат",
            f"""## Адрес S · {stats["known"]} известных запросов
"""
            + "\n\n".join(
                f"{k} · {stats['addresses'][k]}"
                for k in ("anchor", "nearest", "local", "global_map")
            )
            + f"""

## Проекция в места M на базовом профиле
{stats["addresses"]["projection_M"]["correct"]} из {stats["addresses"]["projection_M"]["eligible"]} запросов на опоре. Критерии S и M отличаются.

Граф показывает только смежность проходимых областей. Рёбра S и общие ориентиры не разрешают движение.""",
            True,
        )
        viewer.finish(self.tag)
        print(index, goal, detail)

    def stations(self, only=None):
        panels = Tabs(
            H(
                self.view("Область на карте", "комната/срез станции выбор"),
                V(img("Исходное RGB", "кадр"), doc("Соседи в базисе S", "свойства")),
                column_shares=[0.6, 0.4],
                name="01 · Станция",
            ),
            H(
                bp.Spatial3DView(
                    origin="/локально",
                    name="Локальная карта",
                    background=BG,
                    line_grid=False,
                ),
                V(
                    img("Глубина, м", "дальность"),
                    bp.GraphView(origin="/окружение", name="Общие ориентиры"),
                ),
                name="02 · Измерения",
            ),
        )
        self.begin("stations" if only is None else "S" + str(only), panels, "станция")
        rr.log("локально", rr.ViewCoordinates.RDF, static=True)
        y, x = np.mgrid[0:360:6, 0:480:6]
        uv = np.c_[x.ravel(), y.ravel()]
        for j in range(len(self.P)) if only is None else [only]:
            rr.set_time("станция", sequence=int(j))
            i = self.ids[j]
            rgb = self.f.rgb(i)[:, :, ::-1]
            z = self.f.depth(i)
            photo("кадр", rgb)
            rr.log(
                "дальность",
                rr.DepthImage(np.rint(z.clip(0, 30) * 1000).astype("u2"), meter=1000),
            )
            camera("зал/выбор/камера", self.P[j], self.f.K, 0.7)
            camera("локально/камера", np.eye(4), self.f.K)
            p = lift(uv, z, self.f.K)
            ok = (p[:, 2] > 0.25) & (p[:, 2] < 6)
            rr.log(
                "локально/поверхности",
                rr.Points3D(p[ok], colors=rgb[y, x].reshape(-1, 3)[ok], radii=0.023),
            )
            rr.log(
                "локально/точки",
                rr.Points3D(self.refs[j][4], colors=GOLD, radii=0.012),
                rr.AnyValues(index=np.arange(len(self.refs[j][4]))),
            )
            near = sorted(self.policy.links[j])
            link("зал/выбор/рёбра", [self.xyz[[j, k]] for k in near], GOLD)
            rr.log(
                "зал/выбор/узлы",
                rr.Points3D(
                    self.xyz[[j] + near],
                    labels=[f"S{k}" for k in [j] + near],
                    colors=[GOLD] + [BLUE] * len(near),
                    radii=0.1,
                ),
            )
            table = [
                f"## S{j} · RGB-D {i} · {len(self.refs[j][4])} точек",
                "| S | тип | пар | Δ XYZ, м | угол |",
                "|---|---|---|---|---|",
            ]
            pairs = []
            for k in near:
                e = self.policy.links[j][k]
                T = self.policy.transform[j, k]
                if e["inliers"] >= 8:
                    pairs.append([f"S{j}", f"S{k}"])
                table.append(
                    f"| {k} | {e['kind']} | {e['inliers']} | {T[:3, 3].round(2)} | {angle(T):.1f}° |"
                )
            labels = [f"S{j}"] + [b for a, b in pairs]
            rr.log(
                "окружение",
                rr.GraphNodes(
                    labels, labels=labels, colors=[GOLD] + [BLUE] * len(pairs)
                ),
                rr.GraphEdges(pairs, graph_type="undirected"),
            )
            note(
                "свойства",
                table[0]
                + "\n\n"
                + "\n".join(table[1:])
                + "\n\nГраф наблюдений показывает соседей с ≥8 общими 3D-парами. Выберите номер S на шкале.",
            )
        viewer.finish(self.tag)

    def edges_view(self, only=None):
        old = Policy(folder(self.site))
        rejected = [
            h for h in load(self.root / "review.json") if h["reason"] != "accepted"
        ]
        # Для ложных замыканий показываем именно исходное преобразование.
        rejected.sort(key=lambda e: ((e["i"], e["j"]) != (103, 845), not e["loop"]))
        records = self.edges + rejected
        ids = (
            [only]
            if only is not None
            else list(range(len(self.edges), len(records)))
            + list(range(0, len(self.edges), max(1, len(self.edges) // 60)))
        )
        self.begin(
            "edges" if only is None else "E" + str(only),
            H(
                self.view("Пара в помещении", "комната/срез станции пара"),
                V(
                    img("Взаимные пары и согласованные точки", "пара"),
                    doc("Основание связи", "замер"),
                ),
                column_shares=[0.52, 0.48],
            ),
            "пример",
        )
        for k, r in enumerate(ids):
            row = records[r]
            i, j = row["i"], row["j"]
            accepted = r < len(self.edges)
            e = row if accepted else old.links[i][j]
            T = np.array(e["T"])
            rr.set_time("пример", sequence=k)
            x, y = [image(self.f, self.ids[a]) for a in (i, j)]
            d = check(T, x, y, self.f.K)
            _, _, a, u, _ = self.refs[i]
            _, _, b, v, _ = self.refs[j]
            pairs = match(u, v)
            ones = set(map(tuple, e["matches"]))
            ok = np.array([tuple(t) in ones for t in pairs], bool)
            photo(
                "пара",
                paired(
                    *[self.f.rgb(self.ids[h])[:, :, ::-1] for h in (i, j)],
                    a[pairs[:, 0]],
                    b[pairs[:, 1]],
                    ok,
                ),
            )
            col = MINT if accepted else RED
            link("зал/пара/связь", [self.xyz[[i, j]]], col)
            rr.log(
                "зал/пара/узлы",
                rr.Points3D(
                    self.xyz[[i, j]], labels=[f"S{i}", f"S{j}"], colors=col, radii=0.13
                ),
            )
            camera("зал/пара/измерение", self.P[i] @ T, self.f.K, 0.7)
            E = np.linalg.inv(self.P[j]) @ self.P[i] @ T
            verdict = (
                "принято · " + e["kind"] if accepted else "отклонено · " + row["reason"]
            )
            detail = ""
            if accepted:
                C = np.asarray(e["cov"])
                detail = f"σ переноса {100 * np.sqrt(np.trace(C[:3, :3])):.1f} см, вращения {np.degrees(np.sqrt(np.trace(C[3:, 3:]))):.2f}°. Модель первого порядка."
            elif row.get("loop"):
                detail = "Исходная проверка циклом прошла. Порог противоречий для петли 5%, минимум 200 лучей."
            note(
                "замер",
                f"""## E{r} · S{i} → S{j} · {verdict}
Согласовано **{e["inliers"]}** из {len(pairs)}. Медиана {1000 * e["residual"]:.1f} мм. Зелёные линии — согласие по парам, красные — исключены.

Противоречия **{d["conflict"]:.1%}** из {d["rays"]} лучей, согласие глубин {d["hit"]:.1%}. Здесь пересчитано на концах ребра. Для chain решение принималось по промежуточным кадрам.

T из S{j} в S{i} · {T[:3, 3].round(3)} м, {angle(T):.1f}°. Расхождение с деревом {np.linalg.norm(E[:3, 3]):.2f} м, {angle(E):.1f}°.

{detail}

Введите номер примера на шкале. Любое E доступно через команду edge.""",
            )
        viewer.finish(self.tag)

    def queries(self, only=None):
        tabs = Tabs(
            H(
                self.view("Карта и ответ", "комната/срез станции текущий"),
                V(
                    img("Запрос слева · опора справа", "пары"),
                    doc("Проверка позы", "ответ"),
                ),
                column_shares=[0.54, 0.46],
                name="01 · Локализация",
            ),
            H(
                V(img("RGB камеры", "запрос"), img("Снимок станции", "опора")),
                V(
                    self.view("Альтернативы и связи", "комната/срез текущий версии"),
                    doc("Кандидаты", "оценки"),
                ),
                name="02 · Конкуренты",
            ),
            V(
                bp.TimeSeriesView(origin="/ошибка", name="Привязка в базисе опоры, м"),
                bp.TimeSeriesView(origin="/поддержка", name="Число точек"),
                doc("Указатель", "индекс"),
                name="03 · Переход к ошибке",
            ),
        )
        self.begin("queries" if only is None else "Q" + str(only), tabs, "запрос")
        r, t, _ = align("joint", self.site)
        A = np.eye(4)
        A[:3, :3] = r.T
        A[:3, 3] = t
        # fit использует векторы-строки, здесь преобразования работают со столбцами.
        actual_q = actual(self.q, self.q.queries())
        actual_ref = actual(self.f, self.ids)
        cases = load(B / (self.test + "-cases.json"))
        bad = [a["index"] for a in cases if a["gross"]]
        note(
            "индекс",
            f"""## {self.test} · введите номер запроса на шкале
Грубые ошибки на всех запросах (>2 м либо >60°) · {bad or "нет"}. Пропуск оценки означает отказ. Смещение и угол оцениваются в базисе опоры. На плане показана поза с учётом реконструкции.

Мятный — контроль, золотой — ответ, красный — грубая ошибка. На фотографии зелёные линии показывают инлайеры. Цвет не гарантирует правильное место.""",
            True,
        )
        for k in range(len(self.rows)) if only is None else [only]:
            row = self.rows[k]
            ans = row["choices"]["pnp"]
            rr.set_time("запрос", sequence=k)
            if k and only is None and not ans and self.rows[k - 1]["choices"]["pnp"]:
                for key in ("оценка", "лидер", "ошибка", "точки"):
                    rr.log("зал/текущий/" + key, rr.Clear(recursive=True))
            if k and only is None:
                expired = {h["j"] for h in self.rows[k - 1]["h"]} - {
                    h["j"] for h in row["h"]
                }
                for i in expired:
                    rr.log("зал/версии/S" + str(i), rr.Clear(recursive=True))
                if not ans:
                    rr.log("зал/версии/граф", rr.Clear(recursive=True))
            truth = np.linalg.inv(A) @ actual_q[k]
            camera("зал/текущий/истина", truth, self.q.K, 0.6)
            rr.log(
                "зал/текущий/эталон",
                rr.Points3D([truth[:3, 3]], colors=MINT, radii=0.14, labels=["GT"]),
            )
            j = ans["j"] if ans else row["attempts"][0]
            rgb = self.q.rgb(row["i"])[:, :, ::-1]
            ref = self.f.rgb(self.ids[j])[:, :, ::-1]
            photo("запрос", rgb)
            photo("опора", ref)
            _, _, uv, d, x = self.refs[j]
            p, e, _ = features(self.q, row["i"], "xfeat")
            pairs = match(d, e)
            h = next((v for v in row["h"] if v["j"] == j), None)
            approved = set(map(tuple, h["matches"])) if h else set()
            ok = np.array([tuple(t) in approved for t in pairs], bool)
            photo("пары", paired(rgb, ref, p[pairs[:, 1]], uv[pairs[:, 0]], ok))
            scalar("поддержка/инлайеры", ok.sum())
            desc = "Отказ. Не прошли одновременно пороги 9 точек, площади 2,5% и балла 9. Показан первый кандидат поиска."
            if ans:
                T = self.P[j] @ ans["T"]
                delta, rot = error(
                    np.linalg.inv(actual_q[k]) @ actual_ref[j] @ ans["T"]
                )
                scalar("ошибка/метры", delta)
                col = RED if k in bad else GOLD
                camera("зал/текущий/оценка", T, self.q.K, 0.6)
                rr.log(
                    "зал/текущий/лидер",
                    rr.Points3D(
                        [T[:3, 3]], labels=[f"PnP · S{j}"], colors=col, radii=0.13
                    ),
                )
                link("зал/текущий/ошибка", [np.stack([truth[:3, 3], T[:3, 3]])], col)
                rr.log(
                    "зал/текущий/точки",
                    rr.Points3D(
                        move(x[pairs[ok, 0]], self.P[j]), colors=GOLD, radii=0.032
                    ),
                )
                link(
                    "зал/версии/граф",
                    [self.xyz[[j, v]] for v in self.policy.links[j]],
                    BLUE,
                )
                addr = row["address"]
                desc = f"""**S{j}** · {h["n"]} из {h["total"]} · репроекция {h["err"]:.2f} px. Максимум допустимых баллов {h["score"]:.1f}.

Ошибка **{delta:.3f} м · {rot:.1f}°**. Адрес через соседей S{addr["local"]}, через дерево S{addr["global_map"]}. Физическая проверка · {h["physical"]}.

Ожидается {h["expected"]} ячеек ориентиров, найдено {len(h["additional"])} новых пар. Добавлено {h["extra"]} областей экрана, конфликтов {h["conflicts"]}. Отсутствие точки само по себе не считается конфликтом."""
            note(
                "ответ",
                f"## RGB {k} · опора S{j} · кадр {self.ids[j]}\n\n"
                + desc
                + "\n\nМятный — GT. Жёлтый — ответ, красный — грубая ошибка. Вкладка 03 содержит номера ошибок.",
            )
            table = [
                "| S | балл | пар | px | потери 1 / 3 вида |",
                "|---|---|---|---|---|",
            ]
            for v in sorted(row["h"], key=lambda x: -x["score"]):
                z = v["j"]
                loss = (
                    f"{v['single'][0]:.2f} / {v['multi'][0]:.2f}"
                    if "multi" in v
                    else "—"
                )
                table.append(
                    f"| {z} | {v['score']:.1f} | {v['n']} | {v['err']:.2f} | {loss} |"
                )
                camera("зал/версии/S" + str(z), self.P[z] @ v["T"], self.q.K, 0.37)
            note(
                "оценки",
                "\n".join(table)
                + "\n\nМеньшая потеря по яркости лучше. Тестируется до трёх лидеров. Пирамида показывает гипотезу камеры.",
            )
        viewer.finish(self.tag)


if __name__ == "__main__":
    d = Desk(sys.argv[1])
    mode = sys.argv[2]
    args = sys.argv[3:]
    if mode == "map":
        d.overview(*(args[:1] + list(map(int, args[1:]))))
    else:
        {"stations": d.stations, "edge": d.edges_view, "case": d.queries}[mode](
            *map(int, args)
        )
