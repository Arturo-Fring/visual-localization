"""Контроль причинной локализации на четвёртой серии, без интерполяции между кадрами."""

import json
import sys

import numpy as np
import rerun as rr
import rerun.blueprint as bp
from field_data import D, H, Map, N, P
from rerun.experimental import RrdReader

sys.path.append(".lab/envs/local-matching/lib/python3.12/site-packages")
import cv2


def record():
    m = Map()
    labels = np.load(H / "regions.npz")["labels"]
    mask = labels >= 0
    q = np.load(P / "eval/probes.npz")
    gt = q["xy"]
    pred = dict(np.load(P / "sequences.npz"))
    stats = json.loads((P / "eval/stream.json").read_text())["report"]
    board = [
        ("single", "Покадровый", "single", [27, 158, 130]),
        ("graph", "Удержание", "graph", [211, 57, 62]),
        ("veto", "Отказ при конфликте", "veto_graph", [98, 74, 199]),
    ]
    eye = bp.EyeControls3D(position=[0, 0, 9], look_target=[0, 0, 0], eye_up=[0, 1, 0])
    layout = bp.Blueprint(
        bp.Horizontal(
            bp.Spatial3DView(
                name="Карта относительно контрольной позы · метры",
                origin="/map",
                eye_controls=eye,
                line_grid=False,
                background=(250, 250, 247),
            ),
            bp.Vertical(
                bp.Spatial2DView(name="Пассивный RGB", origin="/rgb"),
                bp.TextDocumentView(name="Текущий такт", origin="/details"),
                bp.TextDocumentView(name="Сравнение на 1200 кадрах", origin="/table"),
            ),
            column_shares=[1.6, 1],
        )
    )
    rr.init("passive_" + D.name, strict=True)
    rr.save(P / "passive.tmp.rrd", default_blueprint=layout)
    rr.log("map", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "table",
        rr.TextDocument(
            "Метод     /    верно внутри маски    /    XY >2 м\n"
            + "\n".join(
                f"{key}    {stats['rotate_' + key]['correct']} / {stats['rotate_' + key]['gross']}"
                for key in (
                    "single",
                    "speed",
                    "short",
                    "graph",
                    "gsvp",
                    "veto_graph",
                    "anchored",
                )
            )
            + "\n\nРазрывы на кадрах 75, 225, 375, 525, 675 и 825. Синим показана контрольная поза для анализа. Пустое поле за маской не получает истинного адреса."
        ),
        static=True,
    )
    xy = m.xy[mask]
    colors = np.array(
        [
            [205, 223, 227],
            [236, 215, 179],
            [205, 214, 238],
            [222, 232, 193],
            [237, 204, 205],
        ]
    )[labels[mask] % 5]
    # Сетка неподвижна в мире, в записи двигается система отсчёта.
    rr.log(
        "map/world/places",
        rr.Points3D(np.c_[xy, np.zeros(len(xy))], radii=0.071, colors=colors),
        static=True,
    )
    for i in range(N):
        rr.set_time("кадр", sequence=i)
        rr.log("map/world", rr.Transform3D(translation=[-gt[i, 0], -gt[i, 1], 0]))
        yaw = q["yaw"][i]
        rr.log(
            "map/camera",
            rr.Arrows3D(
                origins=[[0, 0, 0.25]],
                vectors=[[np.cos(yaw), np.sin(yaw), 0]],
                colors=(19, 78, 211),
                radii=0.035,
            ),
        )
        frame = cv2.imread(str(P / "probes" / f"{i:05}.png"))
        ok, b = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 83])
        assert ok
        rr.log("rgb", rr.EncodedImage(contents=b.tobytes(), media_type="image/jpeg"))
        line = [f"{D.name.upper()}   ·   проход {i // 150}   /   кадр {i % 150}"]
        if i < 900 and i % 150 == 75:
            line.append("ПЕРЕНОС БЕЗ СИГНАЛА")
        for j, (path, label, key, color) in enumerate(board):
            pos = pred["rotate_" + key][i]
            dest = "map/world/" + path
            if np.isfinite(pos).all():
                rr.log(
                    dest,
                    rr.Points3D(
                        [[*pos, 0.1 + j * 0.14]], colors=color, radii=0.21 - j * 0.055
                    ),
                )
                line.append(
                    f"{label}     {np.linalg.norm(pos - gt[i]) * q['scale']:.2f} м"
                )
            else:
                rr.log(dest, rr.Clear(recursive=True))
                line.append(label + "     отказ")
        line.append(
            "Бирюза · покадровый    Красный · удержание\nФиолетовый · отказ при конфликте. Оценки дальше границы экрана видны численно."
        )
        rr.log("details", rr.TextDocument("\n".join(line)))
    rr.disconnect()
    (P / "passive.tmp.rrd").replace(P / "passive.rrd")


def check():
    pred = np.load(P / "sequences.npz")
    q = np.load(P / "eval/probes.npz")
    rows = {}
    values = {}
    reader = RrdReader(str(P / "passive.rrd"))
    for c in reader.store().stream():
        key = str(c.entity_path)
        b = c.to_record_batch()
        rows[key] = rows.get(key, 0) + b.num_rows
        if (
            key in ["/map/world/single", "/map/world/graph", "/map/world/veto"]
            and "Points3D:positions" in b.schema.names
        ):
            values.setdefault(key, {}).update(
                zip(
                    b.column("кадр").to_pylist(),
                    b.column("Points3D:positions").to_pylist(),
                    strict=True,
                )
            )
    for k in ("/rgb", "/map/world", "/details", "/map/camera"):
        assert rows[k] == N
    summary = {}
    for path, mode in [
        ("single", "single"),
        ("graph", "graph"),
        ("veto", "veto_graph"),
    ]:
        k = "/map/world/" + path
        assert rows[k] == N
        xy = np.full((N, 2), np.nan)
        for i, v in values[k].items():
            xy[i] = v[0][:2]
        np.testing.assert_allclose(xy, pred["rotate_" + mode], atol=2e-6)
        dist = np.linalg.norm(xy - q["xy"], axis=1) * q["scale"]
        summary[path] = np.flatnonzero(dist > 2).tolist()
    print(D.name, summary)
    (P / "eval/recording.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    record()
    check()
