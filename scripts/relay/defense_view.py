"""Демонстрационная запись STUDIO. Контроль читается после фиксации ответов."""

import sys

import exhibit

# isort: split
import json
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as bp
from catalog import BASE, paths
from control import align
from defense import Planner, records
from display import BG, BLUE, GOLD, MINT, PURPLE, RED, WHITE, legends, strip
from profiles import read
from roads import control
from room_data import ROOT as ROOM
from room_data import depth, source, survey
from scipy import sparse
from spatial import cameras, dots, fixed, lines, mapping, mesh
from transport import orientation
from visual import ROOT

TABS = [
    "live",
    "layers",
    "survey",
    "surface",
    "points",
    "edges",
    "floor",
    "places",
    "match",
    "track",
    "route",
]
REPORT = Path("docs/lab_evidence/relay/defense.json")


def layout(xyz, key, tab, route, focus, clean):
    def world(label, layers, *, center=xyz, tilt=False, pair=False, hidden=""):
        mid = (center.max(0) + center.min(0)) / 2
        span = max(
            3.2,
            np.ptp(center[:, 1]) + 1,
            (np.ptp(center[:, 0]) + 1) * (1.26 if pair else 0.83),
        )
        shift = np.array([0.24, -0.58, 1.3] if tilt else [0, -0.0001, 1.25])
        return bp.Spatial3DView(
            origin="/зал",
            name=label,
            contents=["+ /зал/" + k + "/**" for k in layers.split()],
            overrides={
                "/зал/" + k: bp.EntityBehavior(visible=False) for k in hidden.split()
            },
            eye_controls=bp.EyeControls3D(
                position=mid + span * shift,
                look_target=mid,
                eye_up=[0, 0, 1] if tilt else [0, 1, 0],
            ),
            background=BG,
            line_grid=False,
        )

    def image(label, path):
        return bp.Spatial2DView(origin="/" + path, name=label, background=BG)

    def band(label, content, legend):
        return bp.Vertical(
            content,
            image("Обозначения", "ключ/" + legend),
            row_shares=[0.91, 0.09],
            name=label,
        )

    def twin(label, left, right, legend, tilt=False, hide_l="", hide_r=""):
        return band(
            label,
            bp.Horizontal(
                world(
                    "Симулятор  /  контроль",
                    "оригинал/срез " + left,
                    pair=True,
                    tilt=tilt,
                    hidden=hide_l,
                ),
                world(
                    "Стерео  /  восстановлено",
                    "карта/срез " + right,
                    pair=True,
                    tilt=tilt,
                    hidden=hide_r,
                ),
            ),
            legend,
        )

    def doc(label, path):
        return bp.TextDocumentView(origin="/" + path, name=label)

    name = "Office" if key == "office" else "Replica  /  квартира"
    small = focus if tab == "match" else xyz
    layers = "оригинал карта плотность сбор покрытие ориентиры граф допуск места области решение след план контроль"
    hidden = "оригинал карта/верх плотность сбор покрытие ориентиры граф допуск места области решение/ветви решение/лучи решение/точки план контроль"
    views = [
        bp.Horizontal(
            bp.Vertical(
                world(
                    name + "   ·   Relay Fresh",
                    "карта/срез решение/камера решение/эталон след",
                    tilt=True,
                ),
                image("Результат  /  метры", "статус"),
                row_shares=[0.8, 0.2],
            ),
            bp.Vertical(
                image("RGB  /  вход", "запрос"),
                image("Опорная камера", "опора"),
                doc("Выбор и поддержка", "ответ"),
                row_shares=[0.36, 0.36, 0.28],
            ),
            name="01  Проезд",
            column_shares=[0.67, 0.33],
        ),
        band(
            "02  Слои",
            world(
                "Общая сцена  /  переключение в Blueprint",
                layers,
                tilt=True,
                hidden=hidden,
            ),
            "проезд",
        ),
        bp.Horizontal(
            band(
                "Два обхода",
                world(
                    "Восстановленные камеры  /  оси и покрытие",
                    "оригинал/срез сбор покрытие",
                    tilt=True,
                ),
                "камеры",
            ),
            bp.Vertical(
                image("Левая камера", "левая"),
                image("Правая камера", "правая"),
                image("SGBM  /  до 7 м", "глубина"),
            ),
            column_shares=[0.67, 0.33],
            name="03  Обследование",
        ),
        twin("04  Геометрия", "", "", "поверхность", True),
        twin("05  Ориентиры", "ориентиры", "плотность", "точки", True),
        twin(
            "06  Связи",
            "граф/отбор граф/позы",
            "граф/видимость",
            "проверка",
            hide_l="граф/отбор/отклонены",
            hide_r="граф/видимость/слабые",
        ),
        twin("07  Допуск", "допуск", "допуск", "опора"),
        twin("08  Места", "области", "места граф/переходы", "места"),
        bp.Horizontal(
            band(
                "Наблюдения",
                world(
                    "Проверка позы  /  лучи к опорам",
                    "карта/срез решение",
                    center=small,
                    tilt=True,
                ),
                "ветви",
            ),
            bp.Vertical(
                image("RGB  /  пиксели PnP", "пиксели"),
                doc("Гипотезы по полезности U", "таблица"),
                row_shares=[0.48, 0.52],
            ),
            column_shares=[0.6, 0.4],
            name="09  Гипотезы",
        ),
        twin(
            "10  Траектории",
            "контроль/проезд решение/эталон",
            "контроль/выдачи решение/камера",
            "проезд",
        ),
        band(
            "11  Маршрут",
            bp.Horizontal(
                world(
                    f"Q0   /   M{route['places'][0]} → M{route['goal']}   /   {route['meters']:.2f} м",
                    "карта/срез план места/границы",
                    center=xyz if key == "office" else focus,
                ),
                bp.Vertical(
                    world(
                        "Контроль  /  красным отмечены нарушения",
                        "оригинал/срез план контроль/план",
                        pair=True,
                        center=focus,
                    ),
                    doc("Граф допустимых центров", "маршрут"),
                    row_shares=[0.69, 0.31],
                ),
                column_shares=[0.61, 0.39],
            ),
            "план",
        ),
    ]
    return bp.Blueprint(
        bp.Tabs(*views, active_tab=TABS.index(tab)),
        bp.TimePanel(expanded=not clean, timeline="кадр", fps=8, play_state="Paused"),
        bp.SelectionPanel(expanded=False),
        bp.BlueprintPanel(expanded=not clean),
        auto_layout=False,
        auto_views=False,
    )


def graphs(key, rad, b):
    p, _, mode, site = paths(key)
    folder = survey(mode, site) / "metric"
    z = np.load(folder / "measured.npz")["edges"]
    hits, total = np.load(folder / "verify.npz")["stats"].T
    sync = np.load(folder / "sync.npz")
    centers = sync["step1"][:, :2] - np.load(p / "frame.npz")["center"][:2]
    centers = np.c_[centers, np.zeros(len(centers))]
    i, j = z[:, :2].T.astype(int)

    def diff(x):
        c = x[:, 0] + 1j * x[:, 1]
        return abs((c[j] - c[i]) * np.exp(-1j * x[i, 2]) - (z[:, 2] + 1j * z[:, 3]))

    step = np.median(np.linalg.norm(z[j == i + 1, 2:4], axis=1))
    neighbor = (j == i + 1) & (j != len(centers) // 2)
    direct = neighbor & np.isin(i, i[neighbor & (diff(sync["initial"]) < step / 2)])
    x = sync["step5"]
    angle = abs(np.angle(np.exp(1j * (x[j, 2] - x[i, 2] - z[:, 4]))))
    kept = direct | ((2 * hits > total) & (diff(x) < 1) & (angle < np.pi / 8))
    # Маски последней итерации sync. Отбор и внешняя оценка разделены.
    from control import survey_truth

    truth = survey_truth(site)
    true_xy = truth[:, 0] + 1j * truth[:, 1]
    err = abs(
        (true_xy[j] - true_xy[i]) * np.exp(-1j * truth[i, 3]) - (z[:, 2] + 1j * z[:, 3])
    )
    for tag, use, col, size in [
        ("шаг", direct & (err <= 0.5), BLUE, 1.3),
        ("приняты", kept & ~direct & (err <= 0.5), MINT, 0.65),
        ("ошибка", kept & (err > 0.5), RED, 1.5),
        ("отклонены", ~kept, GOLD, 0.42),
    ]:
        lines(
            "граф/отбор/" + tag,
            centers[np.c_[i[use], j[use]]],
            col,
            rad * size,
            first=i[use],
            second=j[use],
            matches=z[use, 5],
            sigma=z[use, 6].clip(0.01) / np.sqrt(z[use, 5]),
            hits=hits[use],
            total=total[use],
            error_m=err[use],
        )
    # Реальные рёбра совместной видимости, объединение двух направленных списков.
    src = np.load(ROOT / "room_rooms.npz")
    offset = np.flatnonzero(src["site"] == int(key == "replica"))[0]
    edges = src["edges"]
    edges = edges[src["site"][edges[:, 0]] == int(key == "replica")] - offset
    u, v = np.unique(np.sort(edges, axis=1), axis=0).T
    inc = sparse.csr_matrix(
        (np.ones(len(b["track"])), (b["view"], b["track"])),
        shape=(len(b["ids"]), b["track"].max() + 1),
    )
    common = inc @ inc.T
    shared = np.asarray(common[u, v]).ravel()
    weight = shared / np.sqrt(common.diagonal()[u] * common.diagonal()[v])
    for tag, mask in [("основные", weight >= 0.25), ("слабые", weight < 0.25)]:
        lines(
            "граф/видимость/" + tag,
            b["cams"][np.c_[u[mask], v[mask]]],
            PURPLE,
            rad * (0.8 if tag == "основные" else 0.28),
            first=b["ids"][u[mask]],
            second=b["ids"][v[mask]],
            common=shared[mask],
            weight=weight[mask],
        )
    count = np.diff(src["off"])[offset : offset + len(b["ids"])]
    view = np.repeat(np.arange(len(count)), count)
    ids = np.arange(0, len(view), 4)
    k = view[ids]
    pts = src["xyz"][src["off"][offset] + ids] + b["cams"][k]
    dots(
        "ориентиры/RootSIFT",
        pts,
        GOLD,
        rad * 1.1,
        frame=b["ids"][k],
        point=src["off"][offset] + ids,
    )
    rays = np.stack([b["cams"][k], pts], axis=1)
    lines("покрытие/лучи", rays[::36], MINT, rad * 0.48, frame=b["ids"][k[::36]])
    dots("покрытие/наблюдения", b["cams"], BLUE, rad * 2, frame=b["ids"], count=count)
    print(
        "pairs",
        len(z),
        direct.sum(),
        kept.sum(),
        (kept & (err > 0.5)).sum(),
        "cov",
        len(u),
        "points",
        len(view),
        flush=True,
    )


def text(path, s, static=False):
    rr.log(path, rr.TextDocument(s, media_type="text/markdown"), static=static)


def photo(path, file, static=False):
    im = cv2.imread(str(file))
    if im is None:
        raise OSError(file)
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    rr.log(path, rr.Image(rgb).compress(jpeg_quality=92), static=static)
    return rgb


def planning(p, route, stats, rad):
    x = np.array(route["cells"])
    a = np.load(paths("office" if p.site == "office" else "replica")[0] / "auto.npz")
    z = a["floor"][tuple(x.T)]
    xyz = np.c_[p.origin + 0.05 * x, z + 0.35]
    lines("план/Дейкстра", [xyz], MINT, rad * 5)
    fixed(
        "план/концы",
        rr.Points3D(
            xyz[[0, -1]],
            radii=rad * 10,
            colors=[MINT, GOLD],
            labels=[
                "Старт  M" + str(route["places"][0]),
                "Цель  M" + str(route["goal"]),
            ],
            show_labels=True,
        ),
    )
    rot, t, _ = align("stereo", p.site)
    samples = np.vstack([xyz, (xyz[1:] + xyz[:-1]) / 2])
    bad = ~control(p.site)(samples[:, :2] @ rot[:2, :2] + t[:2])
    assert bad.sum() == stats["bad_samples"]
    dots("контроль/план/нарушения", samples[bad] + [0, 0, 0.06], RED, rad * 6)
    points = p.road.ij
    ok = control(p.site)((points * 0.05 + p.origin) @ rot[:2, :2] + t[:2])
    cells = points[~ok]
    dots(
        "контроль/спорные_клетки",
        np.c_[p.origin + 0.05 * cells, a["floor"][tuple(cells.T)] + 0.16],
        RED,
        0.037,
    )
    text(
        "маршрут",
        f"### План из первого RGB  ·  {len(x) - 1} шагов по 5 см\n\n"
        + " → ".join(f"M{j}" for j in route["places"])
        + f"\n\nВне допуска симулятора **{bad.sum()} из {len(bad)}** проб. Проверены центры и середины шагов. Приводы не моделировались.",
        True,
    )


def dynamic(row, i, q, truth, site, rad, src):
    h = row["h"]
    variants = row["variants"]
    winner = row["winner"]
    rr.set_time("кадр", sequence=i)
    rr.log("зал/решение", rr.Clear(recursive=True))
    rgb = photo("запрос", BASE / "drives" / site / "rgb" / f"{i:05}.png")
    support = row["support"]
    j = support["j"] if support else row["top"]
    ref = int(src["ids"][j])
    ref_site = ["office", "apartment_0"][int(src["site"][j])]
    photo("опора", source(ref_site) / "rgb" / f"{ref:05}.png")
    pred = h["place"] if h and h["place"] is not None else -1
    error = np.linalg.norm(q[:2] - h["xyz"][:2]) if h else np.inf
    lead = {"n": h["inliers"]} if h else None
    status = exhibit.panel(
        h is not None, pred, truth, lead, error, i, False, ref, count_label="ИНЛАЙЕРЫ"
    )
    rr.log("статус", rr.Image(status))

    def camera(tag, xyz, direction, color, size):
        xyz = np.asarray(xyz)
        rr.log(
            "зал/решение/" + tag,
            rr.Arrows3D(
                origins=[xyz],
                vectors=[direction * rad * size],
                colors=color,
                radii=rad * 5,
            ),
        )
        rr.log(
            "зал/решение/" + tag + "/центр",
            rr.Points3D([xyz], colors=color, radii=rad * 6),
        )

    camera("эталон", q[:3] + [0, 0, 0.24], orientation(*q[3:])[2], BLUE, 65)
    if h:
        camera(
            "камера", h["xyz"], np.array(row["R"])[2], MINT if error <= 0.5 else RED, 51
        )
        rr.log(
            "зал/решение/камера/отклонение",
            rr.LineStrips3D(
                [[q[:3], h["xyz"]]],
                colors=RED if error > 0.5 else WHITE,
                radii=rad * 1.6,
            ),
        )
    order = sorted(range(len(variants)), key=lambda k: -variants[k]["u"])
    visible = [k for k in order if k != winner and variants[k]["site"] == site]
    if visible:
        vs = [variants[k] for k in visible]
        rr.log(
            "зал/решение/ветви",
            rr.Arrows3D(
                origins=[a["p"] for a in vs],
                vectors=[np.array(a["R"])[2] * rad * 39 for a in vs],
                colors=GOLD,
                radii=rad * 2.7,
            ),
            rr.AnyValues(
                candidate=visible,
                station=[a["j"] for a in vs],
                utility=[a["u"] for a in vs],
                inliers=[a["n"] for a in vs],
                age=[a["age"] for a in vs],
            ),
        )
    if support:
        pts = np.asarray(support["xyz"])
        uv = np.array(support["uv"])
        take = np.linspace(0, len(pts) - 1, min(len(pts), 48), dtype=int)
        col = MINT if h else GOLD
        for x, y in np.rint(uv[take]).astype(int):
            cv2.circle(rgb, (x, y), 5, BG, 2, cv2.LINE_AA)
            cv2.circle(rgb, (x, y), 3, col, -1, cv2.LINE_AA)
        if ref_site == site:
            start = h["xyz"] if h else variants[order[0]]["p"]
            rr.log(
                "зал/решение/лучи",
                rr.LineStrips3D(
                    [[start, pt] for pt in pts[take]], colors=col, radii=rad * 0.55
                ),
            )
            rr.log(
                "зал/решение/точки",
                rr.Points3D(pts[take], colors=col, radii=rad * 2.4),
                rr.AnyValues(u=uv[take, 0], v=uv[take, 1], pair=take),
            )
    exhibit.image("пиксели", rgb)
    mode = (
        {
            "transport": "Новые пары по потоку",
            "alternative": "Смена лидера",
            "registration": "Регистрация",
        }[h["source"]]
        if h
        else "Отказ"
    )
    status = f"### Q{i}  ·  {mode}\n\n"
    if h:
        status += f"Инлайеры **{h['inliers']}**  ·  опор {h['support']}  ·  XY **{error:.2f} м**"
    else:
        status += "Поза не опубликована"
    text(
        "ответ",
        status
        + f"\n\nГипотез {len(order)}  ·  {ref_site} / {ref}\n\n"
        + (
            "Камера базиса переноса"
            if h and winner is None
            else "Опора выбранной ветви"
            if h
            else "Кандидат для проверки"
        ),
    )
    table = [status, "| № | Станция | Ветвь | n | U |", "|---|---|---|---:|---:|"]
    for k in order:
        a = variants[k]
        label = "LK" if a["age"] else "Общая" if a["union"] else "Прямая"
        place = str(a["j"]) if a["site"] == site else "другая"
        table.append(
            f"| {'✓ ' if k == winner else ''}{k} | {place} | {label} | {a['n']} | {a['u']:.2f} |"
        )
    table.append("\nU ≥ 0 допускает выбор. Для новой ветви потока U не вычисляется.")
    text("таблица", "\n".join(table))


def record(key, tab, start, limit):
    p, out, _, site = paths(key)
    folder, _, _ = read(key, "base")
    stats = json.loads(REPORT.read_text())[key]
    rows = list(records(key))
    planner = Planner(key)
    route = planner.route(rows[0]["h"], stats["control_goal"])
    assert route["places"] == stats["route"]["places"]
    gt = np.load(folder / "audit.npz")
    q, truth = gt["gt"], gt["truth"]
    xyz = np.load(p / "frame.npz")["xyz"]
    focus = xyz
    if key == "replica" or tab == "route":
        focus = np.c_[
            planner.origin + 0.05 * np.array(route["cells"]),
            np.zeros(len(route["cells"])),
        ]
    if tab == "match":
        pts = [q[start, :3]] + [
            a["p"] for a in rows[start]["variants"] if a["site"] == site
        ]
        focus = np.vstack([pts, q[start, :3] + [3, 3, 0], q[start, :3] - [3, 3, 0]])
    stem = f"demo-{tab}-{start}" if limit else "defense"
    rr.init(f"STUDIO_{key}_{stem}", strict=True)
    tmp = out / (stem + ".tmp.rrd")
    rr.save(tmp, default_blueprint=layout(xyz, key, tab, route, focus, bool(limit)))
    rr.log("зал", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    legends()
    strip(
        "камеры",
        [(BLUE, "обходы"), (GOLD, "оси камер"), (MINT, "лучи к видимым точкам")],
    )
    strip(
        "поверхность",
        [
            (BLUE, "Слева — контроль"),
            (MINT, "Справа — TSDF из стереопар, воксель 5 см"),
        ],
    )
    strip(
        "проверка",
        [
            (BLUE, "шаг"),
            (MINT, "допущены"),
            (GOLD, "отсев"),
            (RED, "ошибка сдвига > 0,5 м"),
            (PURPLE, "общие треки"),
        ],
    )
    strip(
        "ветви",
        [
            (BLUE, "эталон"),
            (MINT, "решение"),
            (GOLD, "остальные"),
            (RED, "ошибка XY > 0,5 м"),
        ],
    )
    strip(
        "план",
        [(MINT, "путь от старта"), (GOLD, "цель"), (RED, "вне допуска симулятора")],
    )
    rad = mapping(key, "base", studio_paths=False)
    mesh(p, out, True)
    mesh(p, out, False)
    b = cameras(key, rad, survey_only=True)
    graphs(key, rad, b)
    planning(planner, route, stats, rad)
    src = dict(np.load(ROOT / "room_rooms.npz"))
    idx = int(src["ids"][rows[0]["h"]["station"]])
    photo("левая", source(site) / "rgb" / f"{idx:05}.png", True)
    photo("правая", ROOM / "pairs" / site / f"{idx:05}.png", True)
    z = depth("stereo", site, idx)
    im = cv2.applyColorMap(np.uint8(z.clip(0, 7) * 255 / 7), cv2.COLORMAP_TURBO)
    im[z <= 0] = BG[::-1]
    rr.log("глубина", rr.Image(im[:, :, ::-1].copy()), static=True)
    lines("контроль/проезд", [q[:, :3]], BLUE, rad * 2)
    pred = np.array([r["h"]["xyz"] if r["h"] else [np.nan] * 3 for r in rows])
    err = np.linalg.norm(pred[:, :2] - q[:, :2], axis=1)
    pairs = np.stack([pred[:-1], pred[1:]], 1)
    ok = np.isfinite(pairs).all((1, 2))
    wrong = (err[:-1] > 0.5) | (err[1:] > 0.5)
    for name, color, mask in [("верно", MINT, ~wrong), ("ошибка", RED, wrong)]:
        lines(
            "контроль/выдачи/" + name,
            pairs[ok & mask],
            color,
            rad * 2,
            frame=np.flatnonzero(ok & mask) + 1,
        )
    for i in range(start, min(start + limit, len(rows)) if limit else len(rows)):
        dynamic(rows[i], i, q[i], truth[i], site, rad, src)
        rr.log("зал/след", rr.Clear(recursive=True))
        ix = np.arange(max(0, i - 26), i)
        if len(ix):
            rr.log(
                "зал/след/контроль",
                rr.LineStrips3D(
                    [q[ix[0] : i + 1, :3] + [0, 0, 0.24]], colors=BLUE, radii=rad * 1.7
                ),
            )
            if ok[ix].any():
                rr.log(
                    "зал/след/выдача",
                    rr.LineStrips3D(pairs[ix[ok[ix]]], colors=MINT, radii=rad * 2.3),
                )
    rr.disconnect()
    dest = out / (stem + ".rrd")
    tmp.replace(dest)
    print(dest, dest.stat().st_size, flush=True)


def verify(key):
    from rerun.experimental import RrdReader

    _, out, _, site = paths(key)
    rows = list(records(key))
    gt = np.load(read(key, "base")[0] / "audit.npz")["gt"]
    entities = set()
    times = {
        p: set()
        for p in (
            "/запрос",
            "/пиксели",
            "/статус",
            "/опора",
            "/таблица",
            "/ответ",
            "/зал/решение",
            "/зал/решение/камера",
            "/зал/решение/эталон",
            "/зал/решение/ветви",
            "/зал/решение/лучи",
        )
    }
    for chunk in RrdReader(str(out / "defense.rrd")).store().stream():
        path = str(chunk.entity_path)
        entities.add(path)
        if path not in times:
            continue
        batch = chunk.to_record_batch()
        ix = batch.column("кадр").to_numpy()
        times[path].update(ix)
        if path == "/зал/решение/камера":
            pos = np.array(batch.column("Arrows3D:origins").to_pylist())[:, 0]
            np.testing.assert_allclose(
                pos, [rows[i]["h"]["xyz"] for i in ix], atol=1e-5
            )
        if path == "/зал/решение/эталон":
            pos = np.array(batch.column("Arrows3D:origins").to_pylist())[:, 0]
            np.testing.assert_allclose(pos, gt[ix, :3] + [0, 0, 0.24], atol=1e-5)
    for path, t in times.items():
        valid = set(range(1800))
        if path.endswith("/камера"):
            valid = {i for i, r in enumerate(rows) if r["h"]}
        elif path.endswith("/ветви"):
            valid = {
                i
                for i, r in enumerate(rows)
                if any(
                    v["site"] == site and k != r["winner"]
                    for k, v in enumerate(r["variants"])
                )
            }
        elif path.endswith("/лучи"):
            src = np.load(ROOT / "room_rooms.npz")["site"]
            valid = {
                i
                for i, r in enumerate(rows)
                if r["support"] and src[r["support"]["j"]] == int(key == "replica")
            }
        assert t == valid, (path, len(t), len(valid))
    for k in [
        "карта/срез",
        "оригинал/срез",
        "плотность",
        "сбор/оси",
        "покрытие",
        "ориентиры",
        "граф/отбор/приняты",
        "граф/отбор/ошибка",
        "граф/отбор/отклонены",
        "граф/видимость",
        "граф/переходы",
        "места",
        "области",
        "допуск",
        "план/Дейкстра",
        "план/концы",
        "контроль/выдачи",
    ]:
        assert any(p.startswith("/зал/" + k) for p in entities), k
    assert ("/зал/контроль/план/нарушения" in entities) == (key == "replica")
    print(key, len(entities), "сущностей, проверены все 1800 кадров")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        for key in ["office", "replica"]:
            verify(key)
    else:
        record(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
