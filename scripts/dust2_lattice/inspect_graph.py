"""Декодируемый разбор гипотез в Rerun. Координаты контроля видит только диагност."""

import json
import sys

import numpy as np
import rerun as rr
import rerun.blueprint as bp

sys.path.extend(
    [
        ".lab/envs/cpu-geometry/lib/python3.12/site-packages",
        ".lab/envs/local-matching/lib/python3.12/site-packages",
    ]
)
import cv2
from geometry import MAPS, ROOT, Scene, Z
from inference import data
from sequence_graph import rgbfile, schedule

ink = (36, 50, 73)
blue = (43, 105, 225)
red = (217, 58, 43)
teal = (0, 160, 119)
amber = (249, 155, 27)
gray = (194, 208, 223)
paper = (248, 249, 245)


def xyz(p, z):
    return np.c_[p, np.full(len(p), z)]


def view(s, m):
    points = np.argwhere(m.lab >= 0) * 0.1 + m.f["origin"]
    mid = np.r_[points.mean(0), 0]
    eye = bp.EyeControls3D(
        position=mid + [0, 0, np.ptp(points, axis=0).max() * 1.35],
        look_target=mid,
        eye_up=[0, 1, 0],
    )
    return bp.Spatial3DView(
        origin="/" + s,
        name=s.upper() + " · места и совместная видимость",
        eye_controls=eye,
        background=paper,
        line_grid=False,
    )


def layout(maps):
    def note(s, title):
        return bp.TextDocumentView(origin="/" + s, name=title)

    def plot():
        return bp.TimeSeriesView(
            origin="/mass", name="Масса карты и отказа · до калибровки"
        )

    def image():
        return bp.Spatial2DView(
            origin="/matches",
            name="Текущий RGB и опора · проверенные проекции",
            background=paper,
        )

    def sides():
        return bp.Horizontal(*[view(s, m) for s, m in maps.items()])

    return bp.Blueprint(
        bp.Tabs(
            bp.Vertical(
                bp.Horizontal(sides(), note("why", "Решение"), column_shares=[2.6, 1]),
                plot(),
                row_shares=[3, 1],
                name="01   Карты и потеря позиции",
            ),
            bp.Horizontal(
                bp.Vertical(image(), plot(), row_shares=[2.4, 1]),
                bp.Vertical(
                    note("ranking", "Конкуренция решений"),
                    note("support", "Происхождение соответствий"),
                ),
                column_shares=[1.8, 1],
                name="02   Проверка PnP",
            ),
            bp.Vertical(
                bp.Horizontal(
                    bp.Spatial2DView(
                        origin="/chain",
                        name="Связи 3D-треков во времени",
                        background=paper,
                    ),
                    note("links", "Как читать граф"),
                    column_shares=[2.3, 1],
                ),
                bp.TimeSeriesView(
                    origin="/confidence", name="Уверенность и ошибки адреса"
                ),
                row_shares=[3, 1],
                name="03   Временной граф",
            ),
            bp.Horizontal(
                note("guide", "Навигация по записи"),
                note("stats", "Проверка решений"),
                name="04   События",
            ),
        )
    )


def text(path, s, static=False):
    rr.log(path, rr.TextDocument(s), static=static)


def frame(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 84])
    assert ok
    rr.log(
        "matches/pair",
        rr.EncodedImage(contents=encoded.tobytes(), media_type="image/jpeg"),
    )


def overview(maps, summary):
    for s, m in maps.items():
        rr.log(s, rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        a = np.argwhere(m.lab >= 0)
        coords = a * 0.1 + m.f["origin"]
        colors = np.array([[208, 220, 234], [222, 227, 209], [236, 221, 210]])[
            m.lab[tuple(a.T)] % 3
        ]
        rr.log(
            s + "/areas",
            rr.Points3D(xyz(coords, 0), colors=colors, radii=0.073),
            static=True,
        )
        graph = json.loads((ROOT / "topology" / s / "graph.json").read_text())
        paths = [
            xyz(np.array(e["path"]) * 0.1 + m.f["origin"], 0.1) for e in graph["links"]
        ]
        rr.log(
            s + "/routes", rr.LineStrips3D(paths, colors=ink, radii=0.022), static=True
        )
    for k, color in [("court", blue), ("vault", teal), ("null", red)]:
        rr.log("mass/" + k, rr.SeriesLines(colors=color, widths=2), static=True)
    text(
        "guide",
        "Кадры 0–3599. Каждые 150 кадров новый холодный старт. Шкала «секунды» показывает суммарное время симуляции.\n\nСиние точки в картах — текущие гипотезы, площадь отражает массу. Бирюза — принято, красный — отклонённый лидер. Оранжевый — контрольная позиция. Тёмные линии — пути физического графа, синие лучи — камеры с общими ориентирами.\n\nПереносы между картами начинаются на 51, 201 и 351. Закрытие камеры на 510–524. В первой серии рассмотрите 134, 2784–2794 и 2901. Во второй — 633–639 и 1277–1307.\n\nНа третьей вкладке decision — основной метод, single — покадровый, hard — одна ветвь на исходный кадр, error — ошибочный адрес основного метода, accepted — выдан ответ. В первой серии массы до маски, во второй оценки после проверки центра.",
        True,
    )
    text(
        "stats",
        "Верных адресов / грубых ошибок / выдано вне маски\n\n"
        + "\n".join(
            f"{k}    {v['0.8']['correct']} / {v['0.8']['gross']} / {v['0.8']['off']}"
            for k, v in summary["methods"].items()
            if k
            in (
                "strict",
                "neg_flow",
                "neg_path",
                "risk_soft",
                "risk_single",
                "risk_hard",
                "risk_sequential",
            )
        ),
        True,
    )


def matching(file, row, scene, root=ROOT):
    rgb = cv2.imread(str(file))
    if row is None:
        frame(np.hstack([rgb, np.zeros_like(rgb)]))
        rr.log("matches/rays", rr.Clear(recursive=True))
        text("support", "Нет геометрического решения. Справа нет опорного кадра.")
        return
    reserve = row["kind"] == "reserve"
    bank = scene.e if reserve else scene.b
    ids = np.array(row["idx"])
    refs = bank["ids"][ids] if reserve else bank["ids"][bank["view"][ids]]
    r = int(np.bincount(refs.astype(int)).argmax())
    folder = (
        root / "field" / scene.site / "survey"
        if reserve
        else root / "atlas" / scene.site / "rgb"
    )
    other = cv2.imread(str(folder / f"{r:05}.png"))
    use = np.flatnonzero(refs == r)
    frame(np.hstack([rgb, other]))
    pairs = np.stack(
        [np.array(row["uv"])[use], bank["uv"][ids[use]] + [480, 0]], axis=1
    )
    rr.log("matches/rays", rr.LineStrips2D(pairs, colors=amber, radii=0.9))
    text(
        "support",
        f"Карта {scene.site}, опора {r}. Наиболее частый источник среди инлайеров. Показано {len(use)} из {len(ids)} связей.\nМедиана ошибки репроекции {row['err']:.2f} px. Поле в оценённой позе {row['prior']:.2f}. Сходство SALAD {row['salad']:.2f}. Близость семантики {row['hist']:.2f}.\n\nДля перенесённых треков слева текущие координаты после оптического потока. Номер ориентира сохранён.",
    )


def graph(history, names=MAPS):
    # Верхние две строки принадлежат разным картам. Показываем реальную генеалогию,
    # в том числе ветви, которые так и не стали победителями.
    coords = []
    colors = []
    sizes = []
    lines = []
    prev = {}
    for col, (nodes, weights) in enumerate(history):
        nxt = {}
        counts = [0, 0]
        for j, h in enumerate(nodes):
            s = names.index(h["site"])
            pos = [(col + 4 - len(history)) * 195 + 70, 35 + s * 270 + counts[s] * 10]
            counts[s] += 1
            coords.append(pos)
            sizes.append(3 + 8 * np.sqrt(weights[j]))
            colors.append(blue if s == 0 else teal)
            if h.get("parent") in prev:
                lines.append([prev[h["parent"]], pos])
            if h["age"] < 3:
                nxt[len(nxt)] = pos
        prev = nxt
    if lines:
        rr.log("chain/links", rr.LineStrips2D(lines, colors=gray, radii=1.5))
    else:
        rr.log("chain/links", rr.Clear(recursive=True))
    if coords:
        rr.log("chain/nodes", rr.Points2D(coords, colors=colors, radii=sizes))
    else:
        rr.log("chain/nodes", rr.Clear(recursive=True))


def run(split, limit=None):
    p = Z / split
    maps = {s: Scene(s) for s in MAPS}
    summary = json.loads((p / "summary.json").read_text())
    _, m, dt = data(split)
    y = np.load(p / "truth.npy")
    raw = np.load(p / "paths_output.npz")
    out = np.load(p / "reliability.npz")["soft"] if split == "repeat" else raw["flow"]
    controls = np.load(p / "reliability.npz") if split == "repeat" else raw
    single = controls["single" if split == "repeat" else "flat"]
    hard = controls["hard" if split == "repeat" else "one"]
    w = raw["flow_weights"]
    times = np.cumsum(dt)
    j = out[:, 0].astype(int)
    selected = m[np.arange(len(y)), j]
    accepted = (out[:, 1] >= 0.8) & (selected[:, 9] >= 0) & (selected[:, 0] > 0)
    wrong = accepted & ((selected[:, 1] != y[:, 0]) | (selected[:, 4] != y[:, 3]))
    rr.init("atlas_graph_" + split, strict=True)
    rr.save(p / "graph.tmp.rrd", default_blueprint=layout(maps))
    overview(maps, summary)
    for key, color in (
        ("decision", teal),
        ("single", blue),
        ("hard", amber),
        ("error", red),
        ("accepted", gray),
    ):
        rr.log("confidence/" + key, rr.SeriesLines(colors=color, widths=2), static=True)
    for a, clip in enumerate(schedule(split)):
        if limit and a >= limit:
            break
        layers = json.loads((Z / f"{split}{a:02}.json").read_text())
        history = []
        for t, (tag, k) in enumerate(clip):
            i = a * 150 + t
            rr.set_time("кадр", sequence=i)
            rr.set_time("секунды", duration=float(times[i]))
            nodes = layers[t]["h"]
            history = (history + [(nodes, w[i])])[-4:]
            for site, s in enumerate(MAPS):
                mass = w[i, m[i, :, 1] == site].sum()
                rr.log("mass/" + s, rr.Scalars(mass))
            rr.log("mass/null", rr.Scalars(raw["flow_null"][i]))
            rr.log("confidence/decision", rr.Scalars(out[i, 1]))
            rr.log("confidence/error", rr.Scalars(float(wrong[i])))
            rr.log("confidence/single", rr.Scalars(single[i, 1]))
            rr.log("confidence/hard", rr.Scalars(hard[i, 1]))
            rr.log("confidence/accepted", rr.Scalars(float(accepted[i])))
            if (
                t % 5
                and not (split == "repeat" and 1277 <= i <= 1308)
                and accepted[i] == accepted[i - 1]
                and not wrong[i]
                and not (
                    t in (149, 60, 74, 75)
                    or 48 <= t <= 54
                    or 89 <= t <= 95
                    or 73 <= t <= 79
                    or 101 <= t <= 107
                )
            ):
                continue
            lead = nodes[j[i]] if nodes else None
            for site, s in enumerate(MAPS):
                scene = maps[s]
                ix = np.flatnonzero((m[i, :, 1] == site) & (m[i, :, 0] > 0))
                if len(ix):
                    rr.log(
                        s + "/hyp",
                        rr.Points3D(
                            xyz(m[i, ix, 2:4], 0.24),
                            radii=0.09 + 0.46 * np.sqrt(w[i, ix]),
                            colors=blue,
                        ),
                    )
                    r = nodes[ix[w[i, ix].argmax()]]["ref"]
                    links = scene.cov[scene.refids[r], scene.refids]
                    chosen = np.argsort(-links)[1:9]
                    strips = [
                        xyz(scene.refs[[r, b]], 0.15) for b in chosen if links[b] > 0
                    ]
                    if strips:
                        rr.log(
                            s + "/cov",
                            rr.LineStrips3D(strips, colors=blue, radii=0.037),
                        )
                    else:
                        rr.log(s + "/cov", rr.Clear(recursive=True))
                else:
                    for part in ("hyp", "cov"):
                        rr.log(s + "/" + part, rr.Clear(recursive=True))
                if lead and lead["site"] == s:
                    rr.log(
                        s + "/leader",
                        rr.Points3D(
                            xyz([lead["xy"]], 0.65),
                            colors=teal if accepted[i] else red,
                            radii=0.25,
                        ),
                    )
                else:
                    rr.log(s + "/leader", rr.Clear(recursive=True))
                if y[i, 0] == site:
                    rr.log(
                        s + "/check",
                        rr.Points3D(xyz([y[i, 1:3]], 0.91), colors=amber, radii=0.15),
                    )
                else:
                    rr.log(s + "/check", rr.Clear(recursive=True))
            matching(rgbfile(tag, k), lead, maps[lead["site"]] if lead else None)
            graph(history)
            reason = (
                "нет решения PnP"
                if not lead
                else "центр за маской"
                if selected[i, 9] < 0
                else "оценка ниже 0,80"
                if not accepted[i]
                else "ошибка адреса"
                if wrong[i]
                else "верный адрес"
            )
            actual = (
                "неизвестная зона"
                if y[i, 0] < 0
                else MAPS[int(y[i, 0])]
                + " / "
                + (str(int(y[i, 3])) if y[i, 3] >= 0 else "за маской")
            )
            text(
                "why",
                f"Кадр {i}    ·    Δt {dt[i]:.2f} с\nКонтроль    {actual}\nРешение    {reason}\nЛидер    "
                + (f"{lead['site']} / {lead['place']}" if lead else "—")
                + f"\nОценка {out[i, 1]:.3f}    ·    отказ {raw['flow_null'][i]:.3f}\n\nМасса отказа относится к первому этапу. Оценка решения во второй серии учитывает калибровку. Изображения и графы выборочно, кривые на каждом кадре.\n\nОранжевый — контроль. Синий — гипотезы. Бирюзовый — принято. Красный — отказ.",
            )
            text(
                "ranking",
                "Масса   Карта / адрес   Источник   Инлайеры   Возраст\n"
                + "\n".join(
                    f"{w[i, b]:.3f}    {nodes[b]['site']} / {nodes[b]['place']}   {nodes[b]['kind']}    {nodes[b]['n']}    {nodes[b]['age']}"
                    for b in np.argsort(-w[i, : len(nodes)])[:10]
                ),
            )
            text(
                "links",
                f"Кадр {i}. До четырёх столбцов, справа текущий кадр. Синий — Court. Бирюза — Vault. Рёбра — перенос идентификаторов 3D-ориентиров между изображениями с новой проверкой PnP.\n\nРазмер узла растёт с массой. Ветвь прерывается при нехватке инлайеров, геометрическом отказе или после трёх переносов.\n\nПрямых решений {sum(h['age'] == 0 for h in nodes)}, перенесённых {sum(h['age'] > 0 for h in nodes)}.",
            )
    rr.disconnect()
    if not limit:
        (p / "graph.tmp.rrd").replace(p / "graph.rrd")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
