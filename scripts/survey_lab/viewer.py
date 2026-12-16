"""Rerun workbench. Reference geometry and truth enter only here, after scoring."""

import sys

sys.path.extend(
    [
        f".lab/envs/{name}/lib/python3.12/site-packages"
        for name in ("cpu-geometry", "local-matching", "da3-small-cpu")
    ]
)
import argparse
import json

import numpy as np
import rerun as rr
import rerun.blueprint as bp
from bank import load
from build import register
from catalog import paths
from display import BG, BLUE, GOLD, GREY, MINT, RED, WHITE, font
from infer import Policy
from inputs import ROOT, Frames
from palette import REGIONS
from PIL import Image, ImageDraw
from profiles import CELL, read
from scipy import ndimage as nd
from spatial import dots, lines, mapping, mesh
from vision import features, match

DEST = ROOT / "rerun"
V = bp.Vertical
H = bp.Horizontal
Tabs = bp.Tabs


def doc(title, key):
    return bp.TextDocumentView(name=title, origin="/" + key)


def note(key, text, static=False):
    rr.log(key, rr.TextDocument(text, media_type="text/markdown"), static=static)


def img(title, key):
    return bp.Spatial2DView(name=title, origin="/" + key, background=BG)


def world(title, layers, centers, tilt=False):
    mid = (centers.min(0) + centers.max(0)) / 2
    span = max(3, np.ptp(centers, axis=0).max() + 3)
    eye = bp.EyeControls3D(
        position=mid
        + span * np.array([0.3, -0.67, 1.08] if tilt else [0, -0.0001, 1.12]),
        look_target=mid,
        eye_up=[0, 0, 1] if tilt else [0, 1, 0],
    )
    return bp.Spatial3DView(
        name=title,
        origin="/зал",
        contents=["+ /зал/" + k + "/**" for k in layers.split()],
        eye_controls=eye,
        background=BG,
        line_grid=False,
    )


def start(name, view, timeline=None):
    DEST.mkdir(parents=True, exist_ok=True)
    rr.init("Survey_" + name, strict=True)
    panel = (
        bp.TimePanel(timeline=timeline, expanded=True, fps=2, play_state="Paused")
        if timeline
        else bp.TimePanel(expanded=False)
    )
    rr.save(
        DEST / (name + ".tmp.rrd"),
        default_blueprint=bp.Blueprint(
            view, panel, bp.SelectionPanel(expanded=False), collapse_panels=False
        ),
    )
    rr.log("зал", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)


def finish(name):
    rr.disconnect()
    dest = DEST / (name + ".rrd")
    (DEST / (name + ".tmp.rrd")).replace(dest)
    print(dest, dest.stat().st_size, flush=True)


def camera(key, T, K, length=0.23):
    rr.log(key, rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
    rr.log(
        key + "/обзор",
        rr.Pinhole(
            image_from_camera=K, resolution=[480, 360], image_plane_distance=length
        ),
    )


def photo(key, rgb):
    rr.log(key, rr.Image(np.ascontiguousarray(rgb)).compress(jpeg_quality=92))


def overview(profile):
    p, out, _, _ = paths("survey")
    folder, c, g = read("survey", profile)
    a = np.load(p / "auto.npz")
    auto = np.load(folder / "automatic.npz")
    b = np.load(p / "bank.npz")
    cloud = np.load(p / "surface.npz")

    def w(name, layers, tilt=False):
        return world(name, layers, b["cams"], tilt)

    tabs = Tabs(
        H(
            w("Маршрут и смежность", "карта/срез места граф путь запрос контроль_пути"),
            doc("Модель и ограничения", "guide"),
            column_shares=[0.72, 0.28],
            name="01 · До места",
        ),
        H(
            w("Симулятор · контроль", "оригинал/срез станции"),
            w("RGB-D · измерения", "карта/срез станции"),
            name="02 · Срез",
        ),
        Tabs(
            w("Поверхности до 6 м", "карта", True),
            w("Симулятор", "оригинал", True),
            w("Все опоры XFeat", "признаки станции", True),
            w("Граф преобразований", "станции ближние замыкания", True),
            name="03 · Объём",
        ),
        Tabs(
            w("Измерения и пробелы", "опора"),
            w("Занятость", "занятость"),
            w("Высота ±15 см", "высота"),
            w("Уклон до порога", "уклон"),
            w("Неровность до порога", "остаток"),
            w("Габарит и отказы", "допуск"),
            w("Компоненты", "компоненты"),
            w("Области", "области"),
            w("Версии", "база правка разница"),
            name="04 · Слои",
        ),
        doc(
            "Как читать слои",
            "layers",
        ),
        name="Обследование",
    )
    name = "map-" + profile
    start(name, tabs)
    mapping("survey", profile)
    mesh(p, out, True)
    xyz = cloud["v"]
    for k, take in [("срез", xyz[:, 2] < 0.82), ("верх", xyz[:, 2] >= 0.82)]:
        dots("карта/" + k, xyz[take], cloud["color"][take], 0.012)
    dots(
        "признаки",
        b["xyz"],
        REGIONS[b["view"] % len(REGIONS)],
        0.014,
        station=b["view"],
        track=b["track"],
    )
    dots(
        "станции", b["cams"], WHITE, 0.047, id=np.arange(len(b["ids"])), source=b["ids"]
    )
    links = json.loads((ROOT / "apartment_0/full/links.json").read_text())
    for loop in [False, True]:
        selected = [e for e in links if e["loop"] == loop]
        ij = np.array([[e["i"], e["j"]] for e in selected])
        lines(
            "замыкания" if loop else "ближние",
            b["cams"][ij],
            GOLD if loop else BLUE,
            0.009,
            i=ij[:, 0],
            j=ij[:, 1],
            inliers=[e["inliers"] for e in selected],
            median_m=[e["residual"] for e in selected],
        )

    def points(key, mask, col, **attrs):
        ij = np.argwhere(mask)
        dots(
            key,
            np.c_[ij * CELL + a["origin"], a["floor"][mask] + 0.06],
            col,
            0.029,
            i=ij[:, 0],
            j=ij[:, 1],
            **attrs,
        )

    known = auto["known"]
    obs = g.get("obstacle", auto["obstacle"])
    points("опора/видно", known & np.isfinite(a["raw"]), MINT)
    points("опора/вставка", known & ~np.isfinite(a["raw"]), GOLD)
    points("опора/нет", ~known, GREY)
    points("занятость/пусто", known & ~obs, BLUE)
    points("занятость/занято", obs, RED)
    points("занятость/нет", ~known & ~obs, GREY)
    labels, _ = nd.label(g["mask"])
    points(
        "компоненты",
        g["mask"],
        REGIONS[labels[g["mask"]] % len(REGIONS)],
        component=labels[g["mask"]],
    )
    for key, v, lo, hi in [
        ("высота", a["floor"], -0.15, 0.15),
        ("уклон", auto["slope"], 0, c["parameters"]["slope"]),
        ("остаток", auto["residual"] * 1000, 0, 1000 * c["parameters"]["step"]),
    ]:
        f = np.clip((v[known, None] - lo) / max(0.00001, hi - lo), 0, 1)
        points(key, known, ((1 - f) * BLUE + f * RED).astype("u1"), value=v[known])
    request = folder / "request.json"
    detail = "Для нового запроса используйте route.py."
    if request.exists():
        r = json.loads(request.read_text())
        ij = np.array(r["ij"])
        detail = f"Кадр {r['frame']} → M{r['goal']} · {r['status']}"
        if len(ij):
            lines(
                "запрос",
                [np.c_[ij * CELL + a["origin"], a["floor"][tuple(ij.T)] + 0.45]],
                GOLD,
                0.04,
            )
            detail += f" · {(len(ij) - 1) * CELL:.2f} м"
    s = c["stats"]
    note(
        "guide",
        f"""# Replica · один проход
**{detail}**

Золотой путь начинается в оценённой позе RGB. Мятный A–B задан в редакторе. Красные точки контроля A–B относятся к старому запасу 45 см.

**{s["area"]:.2f} м²** · {s["parts"]} компонент · {s["places"]} мест · {s["edges"]} контактов. Связь M означает общую границу допустимых клеток.

Профиль **{profile}** · сторона {c["parameters"]["side"]} м · эффективный полугабарит {s["radius"]} м. Это план по наблюдениям. Перед движением требуется проверка текущих препятствий.

**Станции S** хранят признаки, одна станция не обязана совпадать с одним местом M. Откройте stations.rrd и query.rrd для разбора.""",
        True,
    )
    note(
        "layers",
        f"""# Сетка 5 см
Опора — мятная измеренная, жёлтая интерполированная, серая неизвестная. Занятость — красные возвраты на высоте корпуса, голубой наблюдаемый пол без такого возврата. Это не гарантия свободного объёма.

Шкала от голубого к красному. Высота −15…+15 см, уклон 0…{c["parameters"]["slope"]}°, остаток плоскости 0…{1000 * c["parameters"]["step"]:.0f} мм. Выберите точку для **i, j, value**.

Допуск — зелёный свободно, серый нет опоры, жёлтый уклон, оранжевый неровность, красный препятствие, сиреневый габарит. В редакторе щелчок по клетке покажет конкретные препятствия и соседей. Скрывайте слои в дереве вида.

Срез ниже 82 см. Все {len(xyz):,} измерений после выборки каждого четвёртого пикселя по обеим осям и все {len(b["xyz"]):,} опор локализации доступны раздельно. Граф станций — голубые ближние связи и золотые замыкания. Они не разрешают проезд.""",
        True,
    )
    finish(name)


def paired(left, right, a, b, ok):
    im = Image.fromarray(np.hstack([left, right]))
    draw = ImageDraw.Draw(im, "RGBA")
    for approved in (False, True):
        color = MINT if approved else RED
        for i, j in zip(a[ok == approved], b[ok == approved]):
            x, y = i
            u, v = j
            draw.line(
                (x, y, u + 480, v), fill=(*color, 95 if approved else 35), width=1
            )
            for s, t in ((x, y), (480 + u, v)):
                draw.ellipse((s - 1, t - 1, s + 1, t + 1), fill=(*color, 220))
    return np.asarray(im)


def stations():
    f, m, refs, _ = load("apartment_0", "full", "base")
    folder = ROOT / "apartment_0/full"
    p = paths("survey")[0]
    poses = np.load(p / "frame.npz")["T"] @ m["poses"]
    policy = Policy(folder)
    _, _, virtual, _ = load("apartment_0", "full", "hybrid")
    synth = {r[0] for r in virtual if r[1]}
    w = world("Станция и соседи", "станции выбрано", poses[:, :3, 3], True)
    local = bp.Spatial3DView(
        name="Локальные XYZ · RDF", origin="/локально", line_grid=False, background=BG
    )
    start(
        "stations",
        Tabs(
            H(
                V(img("Реальная опора", "station"), img("Глубина сенсора", "depth")),
                V(w, doc("Рёбра в базисе станции", "info")),
                name="01 · Станция",
            ),
            H(
                local,
                V(
                    img("Сохранённые признаки", "kp"),
                    img("Виртуальный вид", "virtual"),
                    img("Опора проекции", "votes"),
                ),
                name="02 · Покрытие",
            ),
        ),
        "станция",
    )
    dots("станции", poses[:, :3, 3], GREY, 0.055, station=np.arange(len(poses)))
    rr.log("локально", rr.ViewCoordinates.RDF, static=True)
    queries = json.loads((folder / "base.scored.json").read_text())["rows"]
    for j, _, uv, d, x in refs:
        rr.set_time("станция", sequence=j)
        i = m["ids"][j]
        rgb = f.rgb(i)[:, :, ::-1].copy()
        photo("station", rgb)
        rr.log("depth", rr.DepthImage(f.depth(i), meter=1))
        photo("kp", rgb)
        rr.log(
            "kp/опоры",
            rr.Points2D(uv, colors=GOLD, radii=1.6),
            rr.AnyValues(index=np.arange(len(uv)), norm=np.linalg.norm(d, axis=1)),
        )
        camera("зал/выбрано/камера", poses[j], m["K"], 0.55)
        cols = rgb[tuple(np.rint(uv).astype(int).T[::-1])]
        rr.log(
            "локально/опоры",
            rr.Points3D(x, colors=cols, radii=0.023),
            rr.AnyValues(index=np.arange(len(uv))),
        )
        camera("локально/центр", np.eye(4), m["K"])
        others = sorted(policy.links[j])
        rr.log(
            "зал/выбрано/связи",
            rr.LineStrips3D(
                [poses[[j, k], :3, 3] for k in others], colors=BLUE, radii=0.021
            ),
        )
        a = min(j // 3 * 3, 120)
        synth_data = np.load(folder / f"virtual/{a}-{a + 3}.npz")
        photo("virtual", synth_data["image"][:, :, ::-1])
        votes = synth_data["votes"]
        photo("votes", np.array([BG, BLUE, MINT], "u1")[votes])
        camera("зал/выбрано/синтез", poses[a] @ synth_data["half"], m["K"], 0.35)
        used = [
            t
            for t, q in enumerate(queries)
            if q["decisions"].get("stream", {}).get("j") == j
        ]
        text = [
            f"### S{j} · RGB {i} · {len(x)} признаков",
            f"Опора решений {used or '—'}. Виртуальный вид S{a}–S{a + 3} · {'в hybrid' if a in synth else 'отклонён'}. Голубой — один источник, мятный — два, тёмный — нет данных.",
            "| сосед | тип | inliers | мм | сдвиг XYZ, м |",
            "|---|---|---:|---:|---|",
        ]
        for k in others:
            e = policy.links[j][k]
            t = policy.transform[j, k][:3, 3].round(2)
            text.append(
                f"| S{k} | {'петля' if e['loop'] else 'ближняя'} | {e['inliers']} | {e['residual'] * 1000:.1f} | {t} |"
            )
        note("info", "\n\n".join(text[:2]) + "\n\n" + "\n".join(text[2:]))
    finish("stations")


def status(row):
    decision = row["decisions"].get("stream")
    if not decision:
        return "отказ"
    if row["known"] == -1:
        return "вне карты"
    if row["known"] == 0:
        return "граница"
    d, a = decision["local"]
    if d > 2 or a > 60:
        return "грубая"
    if d > 0.5 or a > 20:
        return "поза"
    if decision["address"] != row["truth"]:
        return "адрес"
    return "верно"


def query(job, frame=None):
    site, variant, mode = job.split("/")
    if mode not in (
        "base",
        "door",
        "chair",
        "new",
        "sparse",
        "hybrid",
        "extra",
        "budget",
    ):
        raise ValueError("Разбор только сохранённых RGB без модификации на лету")
    folder = ROOT / site / variant
    report = json.loads((folder / (mode + ".scored.json")).read_text())
    rows = report["rows"]
    f, m, refs, _ = load(site, variant, mode)
    policy = Policy(folder)
    q = Frames(site, True, mode if mode in ("new", "door", "chair") else None)
    if [(j, v) for j, v, *_ in refs] != [tuple(z) for z in report["refs"]]:
        raise ValueError("Банк изменился")
    name = "query" if job == "apartment_0/full/base" else job.replace("/", "-")
    if frame is not None:
        name += f"-{frame}"
    start(
        name,
        Tabs(
            H(
                V(
                    img(
                        "Запрос RGB → выбранная опора · мятные согласованы, красные отброшены",
                        "matches",
                    ),
                    img("Кандидаты поиска слева направо", "candidates"),
                    row_shares=[0.65, 0.35],
                ),
                doc("Решение и контроль", "decision"),
                column_shares=[0.63, 0.37],
                name="01 · Ответ",
            ),
            H(
                V(
                    img("Вход · только RGB", "rgb"),
                    img("Опора · обследование", "chosen"),
                ),
                V(
                    bp.Spatial3DView(
                        origin="/local",
                        name="Базис лучшей опоры · XYZ",
                        line_grid=False,
                        background=BG,
                    ),
                    doc("Соседи и история", "history"),
                ),
                name="02 · Свидетельства",
            ),
            doc("Номера кадров для перехода", "index"),
        ),
        "запрос",
    )
    rr.log("local", rr.ViewCoordinates.RDF, static=True)
    cases = {
        key: [i for i, r in enumerate(rows) if status(r) == key]
        for key in ["грубая", "вне карты", "поза", "адрес", "отказ", "граница", "верно"]
    }
    note(
        "index",
        f"## {job}\n\nВведите номер в поле времени «запрос». Точные числа соответствуют cases.json.\n\n"
        + "\n\n".join(
            f"**{k} · {len(v)}** {', '.join(map(str, v))}" for k, v in cases.items()
        ),
        True,
    )
    if frame is None:
        (DEST / (name + ".cases.json")).write_text(
            json.dumps(cases, ensure_ascii=False, indent=2)
        )

    def picture(k):
        j, v, *_ = refs[k]
        if v:
            step = 1 if mode == "extra" else 3
            return np.load(folder / f"virtual/{j}-{j + step}.npz")["image"][:, :, ::-1]
        return f.rgb(m["ids"][j])[:, :, ::-1]

    for t in range(len(rows)) if frame is None else [frame]:
        row = rows[t]
        rr.set_time("запрос", sequence=t)
        hs = sorted(row["h"], key=lambda h: -h["time"])
        decision = row["decisions"].get("stream")
        top = hs[0] if hs else None
        ref = top["ref"] if top else row["attempts"][0]
        j, v, uv, desc, xyz = refs[ref]
        rgb = q.rgb(row["i"])[:, :, ::-1]
        refpic = picture(ref)
        photo("rgb", rgb)
        photo("chosen", refpic)
        p, d, _ = features(q, row["i"], "xfeat")
        pairs = match(desc, d)
        good = {tuple(pair) for pair in top["matches"]} if top else set()
        mask = np.array([tuple(pair) in good for pair in pairs], bool)
        photo("matches", paired(rgb, refpic, p[pairs[:, 1]], uv[pairs[:, 0]], mask))
        board = Image.new("RGB", (880, 336), BG)
        for k, rid in enumerate(row["attempts"][:8]):
            x = 220 * (k % 4)
            y = 168 * (k // 4)
            board.paste(Image.fromarray(picture(rid)).resize((216, 138)), (x, y))
            idx, is_virtual = refs[rid][:2]
            count = next((str(h["n"]) for h in hs if h["ref"] == rid), "—")
            ImageDraw.Draw(board).text(
                (x + 4, y + 139),
                f"{k + 1}  {'V' if is_virtual else 'S'}{idx}   ·   {count}",
                font=font(18),
                fill=GOLD if rid == ref else WHITE,
            )
        photo("candidates", np.asarray(board))
        verdict = status(row)
        if decision:
            err = decision["local"]
            reason = f"Адрес **S{decision['address']}** через S{j}. Ошибка в базисе опоры {err[0]:.3f} м, {err[1]:.1f}°."
        elif top:
            reason = "Отказ · " + ", ".join(
                [
                    msg
                    for flag, msg in [
                        (top["time"] < 9, "балл < 9"),
                        (top["n"] < 9, "inliers < 9"),
                        (top["area"] < 0.025, "площадь < 2,5%"),
                    ]
                    if flag
                ]
            )
        else:
            reason = "Никто не прошёл PnP. Показан первый кандидат поиска."
        table = [
            "| опора | n / M | px | балл | граф | время |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for h in hs:
            table.append(
                f"| {'V' if h['v'] else 'S'}{h['j']} | {h['n']} / {h['total']} | {h['err']:.2f} | {h['score']:.1f} | {h['graph']:.1f} | {h['time']:.1f} |"
            )
        note(
            "decision",
            f"""## {t} · {verdict}
RGB {row["i"]} · клип {row["clip"]}. {reason}

Контроль после ответа · ближайшая S{row["truth"]}, статус { {1: "известно", 0: "граница", -1: "вне карты"}[row["known"]] }.

"""
            + "\n".join(table)
            + "\n\nn / M — согласованные из взаимных, px — медиана репроекции. Балл до и после поддержки соседями и предыдущей позой. S — фото, V — проекция. Прочерк — PnP не прошёл.",
        )
        last = (
            rows[t - 1]["decisions"].get("stream")
            if t and row["clip"] == rows[t - 1]["clip"]
            else None
        )
        near = policy.neighbors(j)
        rr.log("local/опоры", rr.Points3D(xyz, colors=GREY, radii=0.012))
        rr.log(
            "local/inliers", rr.Points3D(xyz[pairs[mask, 0]], colors=MINT, radii=0.029)
        )
        rr.log(
            "local/соседи",
            rr.Points3D([z[:3, 3] for z in near.values()], colors=BLUE, radii=0.042),
            rr.AnyValues(station=list(near)),
        )
        camera("local/станция", np.eye(4), m["K"])
        rr.log("local/гипотеза", rr.Clear(recursive=True))
        if top:
            camera("local/гипотеза", np.array(top["T"]), q.K, 0.44)
        support = top["support"] if top else []
        path = []
        if decision:
            import networkx as nx

            path = nx.shortest_path(policy.links, j, decision["address"], weight="cost")
        note(
            "history",
            f"""### S{j} · {"виртуальная" if v else "реальная"} опора
Серые — все {len(xyz)} XYZ. Мятные — {len(good)} инлайеров. Голубые — {len(near)} центров в локальном графе. Большая камера — гипотеза до принятия решения.

Поддержка S{support} · согласие до 18 см и 9°. Путь к адресу {path or "—"}.

Предыдущая опора {last["j"] if last else "—"}. Множитель 1,6 {"применён" if top and top["time"] > top["graph"] else "не применён"}. История сброшена при отказе или новом клипе. Темп не задаётся.""",
        )
    finish(name)


def edges(job):
    site, variant = job.split("/")
    folder = ROOT / site / variant
    f, m, refs, _ = load(site, variant, "base")
    policy = Policy(folder)
    measurements = json.loads(
        (ROOT / (site + "-" + variant + "-conflicts.json")).read_text()
    )
    pairs = {(r["i"], r["j"]): r for r in measurements}
    if site == "office":
        pairs = {key: v for key, v in pairs.items() if v["loop"]}
    else:
        means = np.array([r[3].mean(0) for r in refs])
        means -= means.mean(0)
        means /= np.linalg.norm(means, axis=1, keepdims=True).clip(0.0001)
        for i, scores in enumerate(means @ means.T):
            for j in np.argsort(-scores)[:9]:
                if abs(j - i) > 4:
                    pairs.setdefault(tuple(sorted((i, int(j)))), None)
    name = "edges-" + site
    start(
        name,
        V(
            img("Согласованные точки · мятные, отклонённые · красные", "pair"),
            doc("Проверка T и независимое свидетельство", "test"),
            row_shares=[0.53, 0.47],
        ),
        "ребро",
    )
    index = []
    for t, ((i, j), r) in enumerate(sorted(pairs.items())):
        rr.set_time("ребро", sequence=t)
        a, b = refs[i], refs[j]
        ij = match(a[3], b[3])
        result = register((a[4], a[3]), (b[4], b[3]), m["K"])
        accepted = None
        if r:
            e = policy.links[i][j]
            accepted = e["matches"]
            T = policy.transform[i, j]
            err = e["residual"]
            outcome = "замыкание" if e["loop"] else "ближняя"
            if r["ratio"] > 0.05 or r["n"] < 200:
                outcome += " · конфликт глубины"
        elif not result:
            outcome = "нет устойчивой регистрации RGB-D"
        else:
            T, n, err, accepted = result
            outcome = "менее 15 инлайеров" if n < 15 else "нет подтверждающего цикла"
        index.append({"t": t, "i": i, "j": j, "status": outcome})
        good = set(map(tuple, accepted)) if accepted is not None else set()
        photo(
            "pair",
            paired(
                f.rgb(m["ids"][i])[:, :, ::-1],
                f.rgb(m["ids"][j])[:, :, ::-1],
                a[2][ij[:, 0]],
                b[2][ij[:, 1]],
                np.array([tuple(z) in good for z in ij], bool),
            ),
        )
        note(
            "test",
            f"## {t} · S{i} ← S{j} · {outcome}\n\n{len(good)} из {len(ij)} взаимных соответствий. "
            + (
                f"Остаток {1000 * err:.1f} мм. Локальное преобразование справа налево\n\n```\n{np.array2string(T, precision=3)}\n```\n"
                if accepted is not None
                else ""
            )
            + (
                f"\n{r['n']} пар лучей, противоречий {r['ratio']:.1%}. Согласованные треугольники через ближние связи {r['agree']} / {r['cycles']}. Порог противоречий 5% — отдельная проверка, базовый граф не изменён."
                if r
                else ""
            ),
        )
    (DEST / (name + ".json")).write_text(json.dumps(index, ensure_ascii=False))
    finish(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["map", "stations", "edges", "query"])
    parser.add_argument("arg", nargs="?")
    parser.add_argument("--frame", type=int)
    args = parser.parse_args()
    if args.kind == "map":
        overview(args.arg or "base")
    if args.kind == "stations":
        stations()
    if args.kind == "edges":
        edges(args.arg or "apartment_0/full")
    if args.kind == "query":
        query(args.arg or "apartment_0/full/base", args.frame)
