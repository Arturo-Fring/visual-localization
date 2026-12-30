"""Локальная инспекция обработки D435. Временная шкала показывает примеры каждого этапа."""

import sys

import rerun as rr
import rerun.blueprint as bp
from base import E, cv, np, out, read, transform
from benchmark import scaled
from diagnose_v2 import rows
from metrics import cloud, depth
from view import im, log, surface, view
from visibility import clean
from windows import image, root, sites, windows


def show(site):
    p = root / site
    label = sites.index(site)
    n = ["query_01", "stereo_query"][label]
    rr.init("d435_v2_" + site, strict=True)
    tabs = [
        im("report", "Покрытие и отказы"),
        bp.Horizontal(
            view("before", "Пилот"),
            view("after", "Уточнение + фильтр видимости"),
            name="TSDF",
        ),
        view("after", "Траектории и новые связи", "path links"),
        bp.Horizontal(
            view("prior", "Pi3X и D4"),
            view("other", "VGGT и D4"),
            view("sfm", "MASt3R и D4"),
            view("mapk", "MapAnything и D4"),
            name="Окна RGB",
        ),
        bp.Horizontal(
            im("color", "Кадр обследования"),
            im("input", "D4"),
            im("visible", "Подтверждённая глубина"),
            im("mask", "Красный · конфликт, синий · перекрытие"),
            name="Проверка видимости",
        ),
        bp.Vertical(
            bp.Horizontal(
                im("query", "Запрос development"), im("anchor", "Выбранная опора")
            ),
            view("after", "Положение в карте", "model estimate"),
            name="Relay Fresh",
        ),
    ]
    if label:
        tabs.append(
            bp.Horizontal(
                *(im(m, m) for m in ["D4", "LR", "FFS"]), name="Глубина на ходу"
            )
        )
    rr.save(
        root / f"{site}.rrd",
        default_blueprint=bp.Blueprint(
            bp.Tabs(*tabs, active_tab=0),
            bp.TimePanel(expanded=True, timeline="пример", fps=1),
            auto_views=False,
            auto_layout=False,
        ),
    )
    log("report", rr.Image(cv.imread(str(p / "overview.png"))[:, :, ::-1].copy()))
    keys = read(out / site / "keys.json")
    g = dict(np.load(p / "aug.npz"))
    P = np.load(p / "basis.npy") @ g["X"]
    for name in ["before", "after"]:
        log(name, rr.ViewCoordinates.RIGHT_HAND_Z_UP)
    surface("before/model", out / site / "surface.ply", True)
    surface("after/model", p / "stable.ply", True)
    for kind, col in [
        ("near", [180, 196, 217]),
        ("flow", [255, 129, 50]),
        ("loop", [49, 157, 236]),
        ("rgb", [36, 246, 141]),
    ]:
        pairs = g["pairs"][
            g["mask"] & (g["kinds"] == kind) & (g["L"][g["pairs"]] == 0).all(1)
        ]
        if len(pairs):
            log(
                "after/" + ("path/" if kind == "near" else "links/") + kind,
                rr.LineStrips3D(
                    P[pairs, :3, 3],
                    colors=col,
                    radii=0.018 if kind != "loop" else 0.004,
                ),
            )
    for j, (name, s, ids, seq) in enumerate(v for v in windows() if v[1] == site):
        rr.set_time("пример", sequence=j)
        for m, key in [
            ("pix", "prior"),
            ("vggt", "other"),
            ("mast", "sfm"),
            ("mapk", "mapk"),
        ]:
            T, _ = scaled(name, m, ids, seq, s)
            T = np.linalg.inv(T[0]) @ T
            points = []
            colors = []
            for ix in [0, 4, 8]:
                pts = transform(T[ix] @ E, cloud(depth(*seq[ix]), 6))
                points.append(pts)
                colors.extend(
                    [[[238, 166, 45], [55, 204, 217], [216, 100, 168]][ix // 4]]
                    * len(pts)
                )
            rr.log(
                key + "/d4", rr.Points3D(np.vstack(points), colors=colors, radii=0.008)
            )
            rr.log(
                key + "/path",
                rr.LineStrips3D([T[:, :3, 3]], colors=[245, 245, 245], radii=0.015),
            )
        k = min(np.flatnonzero(g["L"] == 0), key=lambda k: abs(k - ids[4]))
        z = depth(*keys[k])
        keep, front, behind = np.unpackbits(np.load(p / "masks" / f"{k}.npy"), axis=2)
        rr.log("color", rr.Image(image(*keys[k])).compress(jpeg_quality=88))
        rr.log("input", rr.DepthImage(np.where(z < 4, z, 0), meter=1))
        rr.log("visible", rr.DepthImage(clean(z) * keep, meter=1))
        rr.log("mask", rr.Image(np.stack([front, keep, behind], axis=2) * 255))
    if label:
        for j, k in enumerate([0, 10, 20]):
            rr.set_time("пример", sequence=j)
            with np.load(p / f"moving{k}.npz") as f:
                for m in ["D4", "LR", "FFS"]:
                    rr.log(
                        m,
                        rr.DepthImage(np.where(f[m] < 4, f[m], 0).astype("f"), meter=1),
                    )

    def stream(name):
        return [r for r in read(root / f"{name}.json") if r["seq"] == n]

    a = stream("rp_all_full")
    b = stream("blend")
    scores = [r for r in rows(root / "blend.csv") if r["seq"] == n]
    for j, i in enumerate(
        [[148, 12, 225, 314, 381, 420], [257, 193, 428, 574, 688, 747]][label]
    ):
        rr.set_time("пример", sequence=j)
        raw = a[i]["answer"]
        ans = b[i]["answer"]
        q = image(n, i).copy()
        ref = np.zeros_like(q)
        if raw:
            cat = raw["map"]
            id = a[i]["ref"]
            ref = image(*read(out / cat / "keys.json")[id]).copy()
            cv.putText(
                ref,
                f"{cat} / {id}",
                (15, 35),
                cv.FONT_HERSHEY_DUPLEX,
                0.8,
                (255, 199, 55),
                2,
            )
        msg = f"{i}   RGB: {raw['map'] if raw else '-'}    RGB-D: " + (
            f"{float(scores[i]['med']) * 100:.1f} cm"
            if ans and scores[i]["med"]
            else "-"
        )
        cv.rectangle(q, (0, 0), (640, 46), (23, 34, 52), -1)
        cv.putText(q, msg, (12, 32), cv.FONT_HERSHEY_DUPLEX, 0.78, (255, 255, 255), 1)
        rr.log("query", rr.Image(q).compress(jpeg_quality=90))
        rr.log("anchor", rr.Image(ref).compress(jpeg_quality=90))
        rr.log("after/estimate", rr.Clear(recursive=True))
        for data, title, col in [
            (a[i], "rgb", [255, 161, 45]),
            (b[i], "rgbd", [36, 246, 141]),
        ]:
            answer = data["answer"]
            if not answer or answer["map"] != site:
                continue
            rr.log(
                "after/estimate/" + title,
                rr.Arrows3D(
                    origins=[answer["xyz"]],
                    vectors=[np.array(data["rotation"])[2] * 0.7],
                    colors=col,
                    radii=0.025,
                ),
            )
    rr.disconnect()


if __name__ == "__main__":
    show(sys.argv[1])
