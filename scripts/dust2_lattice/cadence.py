"""Повторный проигрыш RGB с занятым обработчиком. Время никогда не сжимается."""

import json
from multiprocessing import Pool

import cv2
import numpy as np
import sequence_graph as stream
from geometry import MAPS, Scene, Z
from inference import decide, posterior, target
from pack import Links
from reliability import Risk


def keep(dt, period):
    ready = 0.0
    use = []
    for i, now in enumerate(np.cumsum(dt)):
        if now >= ready - 1e-10:
            use.append(i)
            ready = now + period
    return np.array(use)


def process(item):
    period, i, clip = item
    times = np.cumsum([stream.cache[tag][2][q] for tag, q in clip])
    use = keep(np.diff(times, prepend=0.0), period)
    rows = stream.run_clip([clip[q] for q in use])
    links = Links(stream.scenes)
    risk = Risk("soft")
    out = []
    for row, dt in zip(rows, np.diff(times[use], prepend=0.0), strict=True):
        x, m = links.step(row["h"], dt)
        x = x.astype("f")
        w, _ = posterior(x[None], m[None], "flow", model["flow"])
        j = int(decide(m[None], w)[0][0])
        score = risk.step(x, m, w[0], j, dt)
        conf = forest(model, score) if m[j, 0] and m[j, 9] >= 0 else 0.0
        out.append([*m[j], conf])
    return use + 150 * i, np.array(out)


def evaluate(period):
    split = "repeat"
    with Pool(6) as pool:
        parts = pool.map(
            process, [(period, i, c) for i, c in enumerate(stream.schedule(split))]
        )
    ids = np.concatenate([a for a, _ in parts])
    sel = np.concatenate([a for _, a in parts])
    np.savez(Z / split / f"period_{int(period * 1000)}.npz", ids=ids, decisions=sel)
    # Отсюда только оценщик. Покадровые варианты точно инвариантны к прореживанию.
    m = np.concatenate([np.load(f)["m"] for f in sorted((Z / split).glob("??.npz"))])
    y, _ = target(split, m)
    y = y[ids]
    stats = {"frames": len(ids), "inside": int((y[:, 3] >= 0).sum())}

    def score(arr, p):
        take = p >= 0.8
        delta = np.linalg.norm(arr[:, 2:4] - y[:, 1:3], axis=1) * y[:, 4]
        same = arr[:, 1] == y[:, 0]
        right = same & (arr[:, 4] == y[:, 3])
        return [
            int((take & u).sum())
            for u in (
                right,
                right & (delta <= 0.25),
                ~same | (delta > 2),
                y[:, 3] < 0,
                ~same,
            )
        ]

    stats["soft"] = score(sel, sel[:, -1])
    for key in ("single", "soft"):
        j, p = np.load(Z / split / "reliability.npz")[key][ids].T
        direct = m[ids, j.astype(int)]
        if period == 0 and key == "soft":
            np.testing.assert_allclose(p, sel[:, -1], atol=1e-8)
            np.testing.assert_allclose(direct, sel[:, :-1], atol=1e-8)
        stats["single" if key == "single" else "full_history"] = score(direct, p)
    print(period, stats, flush=True)
    return stats


if __name__ == "__main__":
    from reliability import forest

    cv2.setNumThreads(1)
    stream.scenes = {s: Scene(s) for s in MAPS}
    stream.cache = {
        tag: (
            json.loads((Z / tag / "geometry.json").read_text()),
            dict(np.load(Z / tag / "appearance.npz")),
            np.load(Z / tag / "dt.npy"),
        )
        for tag in stream.SOURCES["repeat"]
    }
    model = dict(np.load(Z / "online.npz"))
    result = {str(period): evaluate(period) for period in (0, 0.2, 0.4)}
    (Z / "cadence.json").write_text(json.dumps(result, indent=2) + "\n")
