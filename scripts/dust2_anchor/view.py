"""Диагностическая запись Rerun. Геометрия опор, случаи отказа и проходы."""

import io
import sys
from collections import Counter
from functools import lru_cache

import numpy as np
import rerun as rr
import rerun.blueprint as bp
from PIL import Image, ImageDraw, ImageFont
from score import OUT, load

BG = (16, 25, 38)
FG = (238, 244, 249)
MUTED = (166, 184, 199)
MINT = (67, 226, 183)
GOLD = (255, 194, 88)
RED = (255, 109, 99)
BLUE = (101, 174, 255)
SLATE = (44, 61, 79)
M = load("map")
XYZ = np.array(M["xyz"])
LABELS = np.array(M["labels"])
REPORT = load("report")


@lru_cache
def font(size, bold):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def text(draw, x, y, value, color=FG, size=22, bold=False, anchor="lt"):
    draw.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)


def node(n):
    return f"P{n:02}" if n >= 0 else "отказ"


def xy(pos):
    return (int(48 + (pos[0] + 16) * 14), int(120 + (12.3 - pos[1]) * 14))


def dot(draw, pt, r, color, outline=BG):
    x, y = pt
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=outline, width=2)


def base():
    im = Image.new("RGB", (740, 620), BG)
    d = ImageDraw.Draw(im)
    text(d, 30, 26, "OUTSIDE LONG   /   MID", MUTED, 19, True)
    text(d, 710, 26, "56 мест", FG, 19, True, "rt")
    for u, v in M["edges"]:
        d.line((xy(XYZ[u]), xy(XYZ[v])), fill=SLATE, width=5)
    for i, pt in enumerate(XYZ):
        x, y = xy(pt)
        d.rectangle(
            (x - 3, y - 3, x + 3, y + 3),
            fill=[(57, 79, 103), (76, 100, 124), (53, 92, 102)][LABELS[i] % 3],
        )
    for i, u in enumerate(M["centers"]):
        x, y = xy(XYZ[u])
        d.rounded_rectangle((x - 11, y - 9, x + 11, y + 9), 4, fill=BG)
        text(d, x, y, f"{i:02}", MUTED, 13, True, "mm")
    d.line((45, 581, 115, 581), fill=FG, width=3)
    text(d, 126, 572, "5 м", FG, 17)
    for x, label, col in [
        (250, "истина", GOLD),
        (410, "оценка", MINT),
        (575, "ошибка", RED),
    ]:
        dot(d, (x, 582), 7, col)
        text(d, x + 16, 572, label, col, 18)
    return im


def arrow(d, pos, yaw, col, r):
    x, y = xy(pos)
    a = np.deg2rad(yaw)
    tip = (x + 32 * np.cos(a), y - 32 * np.sin(a))
    d.line([(x, y), tip], fill=col, width=4)
    dot(d, (x, y), r, col)


def plan(bg, truth, pred, trail):
    im = bg.copy()
    d = ImageDraw.Draw(im)
    good = truth["node"] == pred["node"]
    if len(trail) > 1:
        d.line(list(map(xy, trail)), fill=GOLD, width=3)
    if pred["n"] and not good:
        d.line([xy(truth["center"]), xy(pred["center"])], fill=RED, width=3)
    arrow(d, truth["center"], truth["yaw"], GOLD, 12)
    if pred["n"]:
        arrow(d, pred["center"], pred["yaw"], MINT if good else RED, 7)
    return im


def card(split, i, t, a):
    matches = np.asarray(a.get("matches", []))
    chosen = Counter(int(p[5]) for p in matches).most_common(1)
    view = chosen[0][0] if chosen else a["ref"]
    decision = {
        "volume": "объёмные опоры",
        "agreement": "согласие с XFeat",
        "ambiguous": "неоднозначно",
        "no_pose": "нет позы",
    }[a["decision"]]
    status = MINT if a["node"] == t["node"] else RED if a["n"] else GOLD
    im = Image.new("RGB", (1040, 620), BG)
    d = ImageDraw.Draw(im)
    name = {
        "test": "КОНТРОЛЬ",
        "test_stress": "ИСКАЖЕНИЯ",
        "drive": "ПРОХОД",
        "extra": "НОВЫЙ ПРОХОД",
    }[split]
    if "route" in t:
        name += f" {1 + t['route']}"
    text(d, 26, 23, f"{name}   /   {i:04}", BLUE, 19, True)
    text(d, 26, 59, f"Место  {node(a['node'])}", status, 34, True)
    text(d, 1014, 34, f"Разметка   {node(t['node'])}", GOLD, 24, True, "rt")
    text(d, 1014, 73, f"EigenPlaces   {node(a['eigen'][0])}", MUTED, 20, False, "rt")
    text(d, 26, 120, "Текущий RGB", FG, 19, True)
    text(
        d,
        534,
        120,
        f"Эталон {view:03}   /   станция {view // 12:02}   /   {view % 12 * 30}°",
        FG,
        19,
        True,
    )
    for x, f in [
        (26, OUT / split / f"{i:04}.png"),
        (534, OUT / "survey" / f"{view:04}.png"),
    ]:
        with Image.open(f) as photo:
            im.paste(photo.convert("RGB"), (x, 155))
    if chosen:
        pairs = matches[matches[:, 5] == view]
        overlay = Image.new("RGBA", im.size)
        pen = ImageDraw.Draw(overlay)
        for j, (u, v, _, _, _, _, s, h) in enumerate(pairs):
            col = MINT if j % 2 == 0 else GOLD
            left = (26 + u, 155 + v)
            right = (534 + s, 155 + h)
            if j < 12:
                pen.line((left, right), fill=(*col, 150), width=2)
            for pt in [left, right]:
                dot(pen, pt, 4, (*col, 245))
        im.paste(overlay, mask=overlay)
    err = (
        np.linalg.norm(np.subtract(t["center"][:2], a["center"][:2]))
        if a["n"]
        else None
    )
    text(d, 26, 539, f"{a['n']} опор   /   {decision}", status, 22, True)
    text(
        d,
        1014,
        539,
        "XY  —" if err is None else f"Δ XY   {err:.3f} м",
        status,
        22,
        True,
        "rt",
    )
    text(
        d,
        26,
        583,
        f"В паре {len(pairs)} совпадений, показано до 12 линий"
        if chosen
        else "Справа кандидат по голосам, поза не принята",
        MUTED,
        17,
    )
    return im


def summary():
    im = Image.new("RGB", (1380, 800), BG)
    d = ImageDraw.Draw(im)
    text(d, 54, 49, "Как меняется точность локализации", FG, 36, True)
    text(
        d,
        54,
        116,
        "640 новых поз   /   отказ считается ошибкой   /   справа — принятые ошибки дальше 2 м",
        MUTED,
        23,
    )
    rows = [
        ("EigenPlaces", "final_full", "eigen1"),
        ("Голоса RootSIFT", "final_full", "vote1"),
        ("Все опоры", "v1_full", "correct"),
        ("Опоры выше 35 см", "v2_full", "correct"),
        ("Проверка · 36 × 12", "final_dense", "correct"),
        ("Проверка · 72 × 6", "final_wide", "correct"),
        ("Проверка · 72 × 12", "final_full", "correct"),
        ("Погрешности карты", "noisy_full", "correct"),
    ]
    text(d, 405, 171, "RGB", BLUE, 20, True)
    text(d, 563, 171, "RGB после искажений", MINT, 20, True)
    text(d, 1300, 171, "> 2 м", GOLD, 20, True, "rt")
    for i, (label, key, metric) in enumerate(rows):
        y = 234 + 67 * i
        text(d, 54, y + 3, label, FG, 23, i == 6)
        for j, (suffix, col) in enumerate([("_test", BLUE), ("_test_stress", MINT)]):
            row = REPORT["metrics"][key + suffix]
            v = row[metric] / 640
            y0 = y + 25 * j
            d.rounded_rectangle((405, y0, 1085, y0 + 15), 5, SLATE)
            d.rounded_rectangle((405, y0, 405 + 680 * v, y0 + 15), 5, col)
            text(d, 1103, y0 - 2, f"{v * 100:.1f}%", col, 19, True)
            text(
                d,
                1290,
                y0 - 2,
                str(row["gross"]) if metric == "correct" else "—",
                GOLD,
                19,
                True,
                "rt",
            )
    return im


def log_image(path, im, static=False):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92, subsampling=0)
    rr.log(
        path,
        rr.EncodedImage(contents=buf.getvalue(), media_type="image/jpeg"),
        static=static,
    )


def world():
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    with np.load(OUT / "sift_landmarks.npz") as data:
        xyz, uv, views = data["xyz"], data["uv"], data["view"]
    rgb = np.zeros_like(xyz, dtype=np.uint8)
    for v in np.unique(views):
        a, b = np.searchsorted(views, [v, v + 1])
        x, y = uv[a:b].round().astype(int).T
        with Image.open(OUT / "survey" / f"{v:04}.png") as photo:
            rgb[a:b] = np.asarray(photo)[y, x]
    rr.log("world/landmarks", rr.Points3D(xyz, colors=rgb, radii=0.035), static=True)
    rr.log(
        "world/network",
        rr.LineStrips3D(XYZ[M["edges"]], colors=BLUE, radii=0.022),
        static=True,
    )
    rr.log(
        "world/survey",
        rr.Points3D(XYZ[M["stations"]] + [0, 0, 0.1], colors=BLUE, radii=0.12),
        static=True,
    )


def main(preview):
    bg = base()
    app = "dust2_anchor_localization"

    def panel(root, name):
        return bp.Spatial2DView(name=name, origin="/" + root, background=BG)

    eye = bp.EyeControls3D(
        position=[11, -37, 43], look_target=[7, -3, 1], eye_up=[0, 0, 1]
    )
    tabs = bp.Tabs(
        bp.Horizontal(
            panel("pair", "RGB и проверка опор"),
            panel("plan", "Решение на сети"),
            column_shares=[104, 74],
            name="Кадр и место",
        ),
        bp.Horizontal(
            bp.Spatial3DView(
                name="Карта RGB-D",
                origin="/world",
                eye_controls=eye,
                background=BG,
                line_grid=False,
            ),
            panel("pair", "Сопоставление"),
            column_shares=[1.6, 1],
            name="Опоры в 3D",
        ),
        panel("results", "Сравнение"),
        bp.TextDocumentView(name="Навигация по записи", origin="/notes"),
        active_tab=0,
    )
    if not preview:
        rr.init(app, strict=True)
        rr.save(OUT / "localization.rrd", default_blueprint=bp.Blueprint(tabs))
        world()
        log_image("results", summary(), True)
        rr.log(
            "notes",
            rr.TextDocument(
                """# Как читать запись
Первые пять позиций показывают расхождение поиска и геометрии, дальнюю ошибку, отказ, границу и искажения.
Далее идут три прохода (6–927), затем все 640 независимых RGB (928–1567).
На проходах кадры коррелированы. Решения однокадровые.
Золотой круг обозначает разметку, малый круг — оценку. Линия между ними показывает ошибку.
В 3D голубым показана проверенная сеть и станции. Точки — карта RootSIFT до фильтра высоты.
Лучи идут от оценённой позы к опорам, прошедшим PnP. При отказе лучей нет.
На графике синим показаны исходные кадры, зелёным — те же позы после искажений.
""",
                media_type=rr.MediaType.MARKDOWN,
            ),
            static=True,
        )
    summary().save(OUT / "comparison.png")
    clock = 0
    for split, indices in [
        ("test", [0, 149, 44, 136]),
        ("test_stress", [0]),
        ("drive", range(922)),
        ("test", range(640)),
    ]:
        truth = load(split.removesuffix("_stress") + "_truth")
        pred = load("final_full_" + split)
        trail = []
        for i in indices:
            clock += 1
            a, t = pred[i], truth[i]
            if t.get("step", 0) == 0:
                trail = []
            trail.append(t["center"])
            left, right = card(split, i, t, a), plan(bg, t, a, trail)
            if clock <= 5:
                im = Image.new("RGB", (1784, 620), SLATE)
                im.paste(left)
                im.paste(right, (1044, 0))
                im.save(OUT / f"case{clock}.jpg", quality=94)
                if preview and clock == 5:
                    return
            rr.set_time("кадр", sequence=clock)
            log_image("pair", left)
            log_image("plan", right)
            rr.log("world/truth", rr.Points3D([t["center"]], radii=0.25, colors=GOLD))
            if a["n"]:
                col = MINT if a["node"] == t["node"] else RED
                xyz = np.array(a["matches"])[:, 2:5]
                rr.log(
                    "world/proof/camera",
                    rr.Points3D([a["center"]], colors=col, radii=0.18),
                )
                rr.log(
                    "world/proof/rays",
                    rr.LineStrips3D(
                        [[a["center"], pt] for pt in xyz], colors=col, radii=0.009
                    ),
                )
                rr.log("world/proof/points", rr.Points3D(xyz, colors=col, radii=0.063))
            else:
                rr.log("world/proof", rr.Clear(recursive=True))
            if clock % 250 == 0:
                print(clock, flush=True)
    rr.disconnect()


if __name__ == "__main__":
    main("preview" in sys.argv)
