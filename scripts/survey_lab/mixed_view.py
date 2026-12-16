"""One continuous Rerun timeline, including the out-of-map intervals."""

import sys

sys.path.extend(
    [
        f".lab/envs/{name}/lib/python3.12/site-packages"
        for name in ("cpu-geometry", "local-matching", "da3-small-cpu")
    ]
)

import json

import numpy as np
from audit import error
from evaluate import truth
from independent import stream
from viewer import (
    BG,
    GOLD,
    MINT,
    RED,
    ROOT,
    WHITE,
    Frames,
    H,
    V,
    bp,
    doc,
    finish,
    img,
    note,
    photo,
    rr,
    start,
)


def record():
    f = Frames("chess")
    ids = np.load(ROOT / "chess/submaps/map.npz")["ids"]
    poses = truth(f, ids)
    data = json.loads((ROOT / "independent.json").read_text())
    start(
        "mixed",
        V(
            H(
                img("RGB · неизвестное начало", "stream"),
                img("Опора online · тёмное поле при отказе", "source"),
            ),
            H(
                doc("Положение внутри комнаты", "result"),
                bp.TimeSeriesView(
                    origin="/error",
                    name="Контроль · ошибка позиции в см",
                ),
            ),
            row_shares=[0.56, 0.44],
        ),
        "поток",
    )
    methods = {
        "always": "8 проверок",
        "online": "Онлайн",
        "focal": "Фокус +10%",
        "trained": "Логистика",
    }
    for mode, c in zip(methods, (WHITE, MINT, RED, GOLD), strict=True):
        rr.log(
            "error/" + mode, rr.SeriesLines(colors=c, names=methods[mode]), static=True
        )
    for t, ((frame, i), (site, index, answers)) in enumerate(
        zip(stream(), data, strict=True)
    ):
        assert frame.site == site and i == index
        rr.set_time("поток", sequence=t)
        photo("stream", frame.rgb(i)[:, :, ::-1])
        online = answers["online"]
        photo(
            "source",
            f.rgb(ids[online["j"]])[:, :, ::-1]
            if online
            else np.full((360, 480, 3), BG, dtype="u1"),
        )
        known = site == "chess"
        if known:
            gt = truth(frame, [i])[0]
            nearest = int(
                np.argmin(np.linalg.norm(poses[:, :3, 3] - gt[:3, 3], axis=1))
            )
        title = f"Chess 05 · контроль S{nearest}" if known else "TUM room · вне карты"
        table = [
            f"### {t} · {title} · RGB {i}",
            "",
            "| Режим | опора | адрес | см | ° |",
            "|---|---:|---:|---:|---:|",
        ]
        for mode, label in methods.items():
            h = answers[mode]
            cm = np.nan
            if h and known:
                d, a = error(h, {"gt": gt}, poses)
                cm = 100 * d
                addr = h.get("address", "—")
                table.append(f"| {label} | {h['j']} | {addr} | {cm:.1f} | {a:.1f} |")
            else:
                verdict = "Ложный ответ" if h else "Отказ"
                table.append(f"| {label} | {verdict} | — | — | — |")
            rr.log("error/" + mode, rr.Scalars(cm))
        table += [
            "",
            "Переходы 19 → 20 → 30 и далее через 30. Без сброса истории. Разрыв линии означает отсутствие оценки ошибки. Логистика только выбирает опору.",
        ]
        note("result", "\n".join(table))
    finish("mixed")


if __name__ == "__main__":
    record()
