"""Общий просмотр траектории, поддерживающих наблюдений и пересчитанной карты."""

import sys

sys.path.extend(
    [
        ".lab/envs/cpu-geometry/lib/python3.12/site-packages",
        ".lab/envs/local-matching/lib/python3.12/site-packages",
        ".lab/envs/da3-small-cpu/lib/python3.12/site-packages",
    ]
)
import argparse

import cv2
import numpy as np
import rerun as rr
from audit_drive import evaluate, records
from catalog import BASE, paths
from display import BG, BLUE, GOLD, GREY, MINT, RED, WHITE, font, layout, legends
from PIL import Image, ImageDraw
from profiles import read
from room_data import source
from spatial import cameras, dots, lines, mapping, mesh


def panel(pose, pred, truth, lead, error, i, other, ref_id, *, count_label="ОПОРЫ"):
    im = Image.new("RGB", (1080, 152), BG)
    draw = ImageDraw.Draw(im)

    def field(x, label, text, color):
        draw.text((x, 14), label, font=font(19), fill=GREY)
        draw.text((x, 44), text, font=font(28, True), fill=color)

    state = (
        "Другая карта"
        if other
        else ("Отказ" if not pose else ("Вне мест" if pred < 0 else f"M{pred}"))
    )
    field(20, "АДРЕС", state, RED if not pose or other else MINT)
    field(243, "КОНТРОЛЬ", f"M{truth}" if truth >= 0 else "Вне мест", BLUE)
    field(
        441,
        "ОШИБКА XY",
        f"{error:.2f} м" if np.isfinite(error) else "—",
        RED if error > 0.5 else WHITE,
    )
    field(673, count_label, str(lead["n"]) if lead else "0", WHITE)
    field(843, "КАДР / ОПОРА", f"{i} / {ref_id if ref_id is not None else '—'}", WHITE)
    draw.line((20, 91, 1060, 91), fill=(54, 72, 93), width=2)
    for x, color, label in [
        (20, MINT, "решение"),
        (238, BLUE, "контроль"),
        (447, GOLD, "альтернатива"),
        (731, RED, "отказ / ошибка"),
    ]:
        draw.ellipse([x, 112, x + 16, 128], fill=color)
        draw.text((x + 28, 120), label, font=font(22), fill=WHITE, anchor="lm")
    return np.asarray(im)


def image(path, rgb):
    rr.log(path, rr.Image(rgb).compress(jpeg_quality=87))


def show_matches(rgb, h, b, site, ok):
    image("запрос", rgb)
    if not h:
        for path in ("опора", "пары", "запрос/трек", "зал/лучи"):
            rr.log(path, rr.Clear(recursive=True))
        return
    idx = np.asarray(h["idx"])
    uv = np.asarray(h["uv"])
    tracks = b["track"][idx]
    col = MINT if ok else RED
    # Для пары выбирается опорная камера с максимальным числом общих треков.
    relevant = np.concatenate([b["rows"][int(t)] for t in np.unique(tracks)])
    j = np.bincount(b["view"][relevant]).argmax()
    obs = relevant[b["view"][relevant] == j]
    _, left, right = np.intersect1d(tracks, b["track"][obs], return_indices=True)
    ref_id = int(b["ids"][j])
    ref = cv2.imread(str(source(site) / "rgb" / f"{ref_id:05}.png"))[:, :, ::-1].copy()
    a = uv[left]
    q = b["uv"][obs[right]]
    colors = np.array([BLUE, GOLD, MINT, (233, 132, 221), WHITE])[tracks[left] % 5]
    image("опора", ref)
    rr.log(
        "опора/трек",
        rr.Points2D(q, colors=colors, radii=3),
        rr.AnyValues(track=tracks[left], frame_id=ref_id),
    )
    rr.log(
        "запрос/трек",
        rr.Points2D(uv, colors=col, radii=2),
        rr.AnyValues(track=tracks, bank_row=idx),
    )
    image("пары", np.hstack([rgb, ref]))
    rr.log(
        "пары/соответствия",
        rr.LineStrips2D(np.stack([a, q + [480, 0]], 1), colors=colors, radii=1.35),
        rr.AnyValues(track=tracks[left], frame_id=ref_id),
    )
    xyz = b["xyz"][idx]
    rr.log(
        "зал/лучи/опоры",
        rr.LineStrips3D(
            np.stack([np.broadcast_to(h["c"], xyz.shape), xyz], 1),
            colors=col,
            radii=0.007,
        ),
        rr.AnyValues(track=tracks),
    )
    rr.log(
        "зал/лучи/точки",
        rr.Points3D(xyz, colors=GOLD, radii=0.032),
        rr.AnyValues(track=tracks),
    )
    return ref_id


def replay(key, folder, bank, rad, limit):
    _p, out, _mode, site = paths(key)
    a = dict(np.load(folder / "audit.npz"))
    gt = a["gt"]
    # Индекс всех наблюдений трека. Не сканируем весь банк на каждом кадре.
    order = np.argsort(bank["track"], kind="stable")
    ids, starts = np.unique(bank["track"][order], return_index=True)
    bank["rows"] = dict(zip(ids, np.split(order, starts[1:]), strict=True))
    valid = a["ok"] & ~a["other"]
    z = 0.34
    estimate = np.c_[a["xy"], np.full(len(gt), z)]
    lines("эталон/контроль", [gt[:, :3]], BLUE, rad * 1.35)
    adj = (
        valid[1:] & valid[:-1] & (np.linalg.norm(np.diff(a["xy"], axis=0), axis=1) < 2)
    )
    lines(
        "оценка/непрерывные_участки",
        np.stack([estimate[:-1][adj], estimate[1:][adj]], 1),
        MINT,
        rad * 1.15,
    )
    dots("оценка/ошибки", estimate[a["error"] > 0.5], RED, rad * 3)
    for name, color in [
        ("лидер", MINT),
        ("альтернатива", GOLD),
        ("порог", RED),
        ("другая_карта", GREY),
    ]:
        rr.log("вес/" + name, rr.SeriesLines(colors=color, widths=1.7), static=True)
    rr.log("ошибка/XY", rr.SeriesLines(colors=BLUE, widths=1.7), static=True)
    seconds = 0.0
    trail = []
    for i, rec in enumerate(records(out)):
        if limit and i >= limit:
            break
        rr.set_time("кадр", sequence=i)
        rr.set_time("секунды", duration=seconds)
        seconds += rec["dt"]
        rgb = cv2.imread(str(BASE / "drives" / site / "rgb" / f"{i:05}.png"))[
            :, :, ::-1
        ].copy()
        candidates = sorted(
            [h for h in rec["h"] if h["site"] == site], key=lambda h: -h["score"]
        )
        lead = candidates[0] if candidates else None
        ref_id = show_matches(rgb, lead, bank, site, valid[i])
        current = panel(
            rec["pose"],
            a["pred"][i],
            a["truth"][i],
            lead,
            a["error"][i],
            i,
            a["other"][i],
            ref_id,
        )
        image("статус", current)
        point = gt[i, :3] + [0, 0, 0.2]
        yaw = gt[i, 3]
        rr.log(
            "зал/истина/камера",
            rr.Arrows3D(
                origins=[point],
                vectors=[[np.cos(yaw) * rad * 46, np.sin(yaw) * rad * 46, 0]],
                radii=3 * rad,
                colors=BLUE,
            ),
        )
        rr.log(
            "зал/след/контроль",
            rr.LineStrips3D(
                [gt[max(0, i - 72) : i + 1, :3]], colors=BLUE, radii=rad * 1.45
            ),
        )
        if valid[i]:
            loc = estimate[i]
            if trail and np.linalg.norm(trail[-1] - loc) > 2:
                trail = []
            trail.append(loc)
            desc = f"M{a['pred'][i]}" if a["pred"][i] >= 0 else "вне мест"
            rr.log(
                "зал/выдача/поза",
                rr.Arrows3D(
                    origins=[loc],
                    vectors=[np.array(lead["r"][2]) * rad * 58],
                    colors=MINT,
                    radii=rad * 4,
                    labels=[desc],
                    show_labels=True,
                ),
                rr.AnyValues(
                    confidence=lead["score"],
                    inliers=lead["n"],
                    age=lead["age"],
                    method=lead["kind"],
                ),
            )
            rr.log("ошибка/XY", rr.Scalars(a["error"][i]))
        else:
            trail = []
            rr.log("зал/выдача", rr.Clear(recursive=True))
            rr.log("ошибка/XY", rr.Scalars([]))
        rr.log(
            "зал/след/оценка",
            rr.LineStrips3D(
                [np.array(trail[-72:])] if len(trail) > 1 else [],
                colors=MINT,
                radii=rad * 1.6,
            ),
        )
        # Убираем совпадающие маркеры только на экране. В журнале остаются все решения.
        shown = []
        for h in candidates:
            if all(np.linalg.norm(np.subtract(h["xy"], q["xy"])) > 0.25 for q in shown):
                shown.append(h)
        alt = shown[1:] if valid[i] else shown
        if alt:
            loc = np.array([h["c"] for h in alt])
            loc[:, 2] = 0.44
            rr.log(
                "зал/варианты/решения",
                rr.Arrows3D(
                    origins=loc,
                    vectors=np.array([h["r"][2] for h in alt]) * rad * 35,
                    radii=rad * 2.7,
                    colors=GOLD,
                    labels=[f"{h['kind']}  {h['score']:.2f}" for h in alt],
                    show_labels=len(alt) <= 3,
                ),
                rr.AnyValues(
                    confidence=[h["score"] for h in alt], inliers=[h["n"] for h in alt]
                ),
            )
        else:
            rr.log("зал/варианты", rr.Clear(recursive=True))
        for name, value in [
            ("лидер", lead["score"] if lead else 0.0),
            ("альтернатива", shown[1]["score"] if len(shown) > 1 else 0.0),
            ("порог", 0.9),
            (
                "другая_карта",
                max((h["score"] for h in rec["h"] if h["site"] != site), default=0.0),
            ),
        ]:
            rr.log("вес/" + name, rr.Scalars(value))


def run(key, name, tab, limit, only_map):
    p, out, mode, site = paths(key)
    folder, c, _g = read(key, name)
    full = not only_map
    if full and not (folder / "audit.npz").exists():
        evaluate(key, name)
    title = (
        {
            "office": "Office",
            "court": "Dust II  /  Court",
            "apartment_0": "Replica  /  Apartment 0",
        }[site]
        + "   ·   "
        + mode
    )
    f = np.load(p / "frame.npz")
    bp = layout(
        f["xyz"],
        title,
        tab,
        full,
        c["stats"],
        read(key, "base")[1]["stats"],
        mode in ("stereo", "sensor"),
    )
    filename = "preview" if limit else "atlas" if only_map else "study"
    rr.init(f"studio_{key}_{name}_{filename}_{tab}", strict=True)
    tmp = folder / (filename + ".tmp.rrd")
    rr.save(tmp, default_blueprint=bp)
    rr.log("зал", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    legends()
    rad = mapping(key, name)
    mesh(p, out, True)
    mesh(p, out, False)
    bank = cameras(key, rad)
    if full:
        replay(key, folder, bank, rad, limit)
    rr.disconnect()
    dest = folder / (filename + ".rrd")
    tmp.replace(dest)
    print(dest, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument("profile", nargs="?", default="base")
    parser.add_argument("--tab", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--map", action="store_true")
    a = parser.parse_args()
    cv2.setNumThreads(1)
    run(a.key, a.profile, a.tab, a.limit, a.map)
