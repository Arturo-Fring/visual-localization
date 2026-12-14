"""Как новая опора меняет решение. Повтор из измерений с обратной сверкой гипотез."""

import sys

import show

# isort: split
import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as bp
from consensus import nearest
from decide import utility
from display import BG, BLUE, GOLD, GREY, MINT, PURPLE, RED, WHITE, font, strip
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from transport import Transport, distance
from transport_run import inputs, scenario
from visual import ROOT, rotation

TITLES = ["Отказ", "Регистрация", "Другая гипотеза", "Новая поза по трекам"]
RANGES = {"test": (2960, 3040), "repeat": (4960, 5040), "blind": (8256, 8352)}


def layout(tab):
    def img(label, p):
        return bp.Spatial2DView(name=label, origin="/" + p, background=BG)

    def plan():
        return bp.Spatial3DView(
            name="Вид сверху   /   контрольная разметка",
            origin="/зал",
            background=BG,
            line_grid=False,
            eye_controls=bp.EyeControls3D(
                position=[0, -0.001, 11], look_target=[0, 0, 0], eye_up=[0, 1, 0]
            ),
        )

    def card():
        return img("Решение на текущем кадре", "итог")

    def key():
        return img("Условные обозначения", "ключ/поток")

    def rgb():
        return img("Точки прошлого кадра    →    текущий RGB", "пара")

    def err():
        return bp.TimeSeriesView(origin="/ошибка", name="Ошибка XYZ, м")

    def risk():
        return bp.TimeSeriesView(
            origin="/оценка", name="Оценка попадания в 0,5 м   /   до переноса"
        )

    return bp.Blueprint(
        bp.Tabs(
            bp.Vertical(
                bp.Horizontal(
                    bp.Vertical(plan(), err(), row_shares=[0.73, 0.27]),
                    bp.Vertical(rgb(), card(), risk(), row_shares=[0.43, 0.30, 0.27]),
                    column_shares=[0.48, 0.52],
                ),
                key(),
                row_shares=[0.92, 0.08],
                name="Решение",
            ),
            bp.Vertical(
                rgb(),
                bp.Horizontal(card(), err()),
                key(),
                row_shares=[0.62, 0.30, 0.08],
                name="Связи",
            ),
            active_tab=tab,
        ),
        bp.TimePanel(expanded=False, timeline="секунды", play_state="Playing"),
        bp.BlueprintPanel(expanded=False),
        bp.SelectionPanel(expanded=False),
        auto_layout=False,
        auto_views=False,
    )


def card(i, reason, prior, addr, gt, stats, ready, err, old):
    im = Image.new("RGB", (1080, 287), BG)
    d = ImageDraw.Draw(im)
    col = [RED, WHITE, GOLD, MINT][reason]

    def label(j):
        return "—" if j < 0 else f"S{j}"

    def value(x):
        return "—" if x is None else f"{x:.2f} м"

    d.text((24, 12), f"{i:04d}   /   " + TITLES[reason], fill=col, font=font(36, True))
    d.text(
        (1050, 22),
        "Опора подтверждена" if ready else "Без опоры",
        anchor="ra",
        font=font(23),
        fill=MINT if ready else GREY,
    )
    d.line((24, 72, 1050, 72), fill=GREY)
    for x, k, v, c in [
        (24, "ЭТАЛОН", label(gt), BLUE),
        (215, "БЫЛО", label(prior), PURPLE),
        (415, "СТАЛО", label(addr), MINT if gt == addr else RED),
        (614, "ОШИБКА ДО", value(old), PURPLE),
        (860, "ПОСЛЕ", value(err), MINT if err is not None and err <= 0.5 else RED),
    ]:
        d.text((x, 87), k, font=font(22), fill=GREY)
        d.text((x, 125), v, font=font(34, True), fill=c)
    d.line((24, 184, 1050, 184), fill=GREY)
    if stats[2] and stats[7] > 1.5:
        txt = f"Горизонт исчерпан   ·   {stats[7]:.2f} с с момента сверки с картой"
    elif stats[2]:
        txt = f"Инлайеры  {int(stats[1])} / {int(stats[2])}    ·    станций  {int(stats[6])}    ·    медиана  {stats[3]:.2f} px"
    elif reason == 0:
        txt = "Нет подтверждения на текущем RGB. Поза скрыта."
    elif stats[0]:
        txt = "Треки не дали проверенной 3D-позы. Выбор по карте."
    else:
        txt = "Верхняя гипотеза прошла проверку без новых треков."
    d.text((24, 215), txt, font=font(27), fill=WHITE)
    return np.asarray(im)


def record(name, tab=0):
    first, end = RANGES[name]
    seq, edges = inputs(name)
    surf, base = scenario(name)
    model = Transport(surf, base, mode="fresh")
    off = np.r_[0, np.cumsum(seq["lengths"])]
    probs = np.load(ROOT / f"scores_{name}_both.npz")["time"].mean(0)
    scores = utility(probs)
    final = dict(np.load(ROOT / f"transport_{name}_fresh.npz"))
    before = dict(np.load(ROOT / f"consensus_{name}.npz"))
    oldaddr = np.full(end, -1)
    for k in range(first, end):
        if before["idx"][k] >= 0:
            previous = before["h"][k]
            oldaddr[k] = nearest(surf.adj, int(previous[0]), previous[3:6])
    # Системы координат симулятора используются лишь для отображения и оценки.
    cams = np.load(ROOT / "eval/world.npz")["poses"][::6]
    truth = np.load(ROOT / "eval" / f"{name}.npz")["poses"]
    labels = cKDTree(cams[:, :3]).query(truth[:, :3])[1]
    rot = np.stack([rotation(p) for p in cams[:, 3]])

    def world(row):
        k = int(row[0])
        return cams[k, :3] + rot[k] @ row[3:6]

    def fetch(i):
        return cv2.imread(str(ROOT / name / f"{i:05}.png"), 0)

    def rgb(i):
        return show.frame(ROOT / name / f"{i:05}.png")

    rr.init(f"relay_flow_{name}", strict=True)
    rr.save(ROOT / f"flow-{name}.tmp.rrd", default_blueprint=layout(tab))
    rr.log("зал", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    strip(
        "поток",
        [
            (BLUE, "эталон"),
            (PURPLE, "прежде"),
            (MINT, "сейчас"),
            (WHITE, "станции"),
            (GOLD, "треки и варианты"),
            (RED, "выбросы"),
        ],
    )
    for key, col in [
        ("ошибка/Relay", PURPLE),
        ("ошибка/Перенос", MINT),
        ("оценка/лидер", PURPLE),
        ("оценка/конкурент", GOLD),
    ]:
        rr.log(key, rr.SeriesLines(colors=col, widths=2), static=True)
    tiles = np.load(ROOT / "tiles.npz")
    color = tiles["l"].reshape(len(cams), -1)
    # Облако поверхностей окрестности неизменно во времени.
    mid = truth[first:end, :3].mean(0)
    mid[2] = truth[first, 2]
    near = np.flatnonzero(np.linalg.norm(cams[:, :3] - mid, axis=1) < 10)
    xyz = surf.probes[near] @ rot[near].transpose(0, 2, 1) + cams[near, None, :3] - mid
    ok = (
        (xyz[:, :, 2] < 0.42)
        & (xyz[:, :, 2] > -1.6)
        & (np.linalg.norm(xyz, axis=2) < 10)
    )
    rr.log(
        "зал/поверхность",
        rr.Points3D(
            xyz[ok],
            colors=np.uint8(color[near][ok, None] * np.array([0.56, 0.55, 0.53])),
            radii=0.047,
        ),
        static=True,
    )
    pts = cams[near, :3] - mid
    pts[:, 2] = 0.45
    rr.log(
        "зал/станции",
        rr.Points3D(
            pts,
            radii=0.066,
            colors=WHITE,
            labels=[f"S{k}" for k in near],
            show_labels=True,
        ),
        rr.AnyValues(id_station=near),
        static=True,
    )
    secs = 0.0
    for i in range(first if name == "test" else 0, end):
        t = seq["dt"][i]
        flow = edges["edges"][edges["off"][i] : edges["off"][i + 1]]
        h = seq["h"][off[i] : off[i + 1]]
        prior = model.prev
        old = model.frame
        certified = model.confirmed
        row = model.step(h, scores[i, : len(h)], t, flow, fetch=fetch, frame=i)
        if i < first:
            continue
        reason = model.reason
        assert reason == final["reason"][i] and model.index == final["winner"][i]
        if row is not None:
            # Между средами OpenCV и NumPy допускаем 0,1 мм и 0,0001 пикселя.
            np.testing.assert_allclose(row, final["h"][i], rtol=0, atol=1e-4)
            row = final["h"][i]
        if i > first:
            secs += t
        rr.set_time("кадр", sequence=i)
        rr.set_time("секунды", duration=secs)
        at = truth[i, :3]

        def marker(key, p, col, z, at=at):
            if p is None:
                rr.log("зал/" + key, rr.Clear(recursive=True))
                return None
            delta = p - mid
            delta[2] = z
            rr.log(
                "зал/" + key,
                rr.Points3D([delta], colors=col, radii=0.13 if z > 0.7 else 0.18),
            )
            return np.linalg.norm(p - at)

        marker("контроль", at, BLUE, 0.66)
        a = marker(
            "прежде",
            world(before["h"][i]) if before["idx"][i] >= 0 else None,
            PURPLE,
            0.76,
        )
        b = marker("ответ", world(row) if row is not None else None, MINT, 0.9)
        for k, v in [("Relay", a), ("Перенос", b)]:
            rr.log("ошибка/" + k, rr.Scalars([] if v is None else v))
        leader = before["idx"][i]
        pos = np.asarray([world(x) for x in h]).reshape(-1, 3)
        idx = np.flatnonzero(np.arange(len(h)) != leader)
        alt = (
            np.array([j for j in idx if distance(surf.adj, h[j], h[leader]) > 0.5], int)
            if leader >= 0
            else idx
        )
        rr.log("оценка/лидер", rr.Scalars(probs[i, leader, 0] if leader >= 0 else []))
        rr.log("оценка/конкурент", rr.Scalars(probs[i, alt, 0].max(initial=0)))
        shifted = pos - mid
        shifted[:, 2] = 0.55
        rr.log(
            "зал/кандидаты",
            rr.Points3D(shifted, colors=GOLD, radii=0.065),
            rr.AnyValues(
                station=h[:, 0].astype(int),
                score=scores[i, : len(h)],
                confidence=probs[i, : len(h), 0],
            ),
        )
        ref = (
            old if old is not None and model.proposal is not None else max(first, i - 1)
        )
        show.photo("пара", np.hstack([rgb(ref), rgb(i)]))
        if model.proposal is None:
            rr.log("пара/треки", rr.Clear(recursive=True))
            rr.log("зал/рёбра", rr.Clear(recursive=True))
        else:
            p = model.proposal
            good = p.residual < 3
            lines = np.stack([p.src, p.dst + [480, 0]], 1)
            cols = np.where(good[:, None], GOLD, RED)
            rr.log(
                "пара/треки",
                rr.LineStrips2D(lines, colors=cols, radii=0.61),
                rr.AnyValues(residual_px=p.residual, station=p.sources),
            )
            station = int(prior[0])
            x = p.xyz[good] @ rot[station].T + cams[station, :3] - mid
            rr.log(
                "зал/рёбра",
                rr.LineStrips3D(
                    np.stack([np.broadcast_to(world(p.pose) - mid, x.shape), x], 1),
                    colors=GOLD,
                    radii=0.008,
                ),
            )
        addr = int(final["address"][i])
        show.photo(
            "итог",
            card(i, reason, oldaddr[i], addr, labels[i], model.stats, certified, b, a),
        )
        rr.log(
            "решение",
            rr.AnyValues(
                action=int(reason),
                address=addr,
                inliers=int(model.stats[1]),
                reference=int(ref),
                confirmed=bool(certified),
            ),
        )
    rr.disconnect()
    (ROOT / f"flow-{name}.tmp.rrd").replace(ROOT / f"flow-{name}.rrd")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    record(sys.argv[1], *map(int, sys.argv[2:]))
