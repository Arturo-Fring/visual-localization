"""Обратное чтение RRD. Достаточно ли одной опоры для видимости объёма?"""

import json

import numpy as np
from rerun.experimental import RrdReader
from score import OUT


def inspect():
    store = RrdReader(OUT / "localization.rrd").store()
    tracks = {}
    for c in store.stream():
        key = str(c.entity_path)
        if key not in ("/world/proof/points", "/world/truth", "/world/proof/camera"):
            continue
        b = c.to_record_batch()
        for i, p in zip(
            b.column("кадр").to_pylist(), b.column("Points3D:positions").to_pylist()
        ):
            tracks.setdefault(i, {})[key] = np.array(p)
    assert len(tracks) == 1567
    rows = []
    for frame, t in sorted(tracks.items()):
        if frame < 928 or "/world/proof/camera" not in t:
            continue
        p = t["/world/proof/points"]
        diff = np.linalg.norm((t["/world/truth"] - t["/world/proof/camera"])[0, :2])
        centered = p - p.mean(0)
        sigma = np.linalg.svd(centered, compute_uv=False)[-1] / np.sqrt(len(p))
        # Пересчитываем ковариацию после исключения каждой опоры по очереди.
        cov = (
            centered.T @ centered
            - len(p) / (len(p) - 1) * centered[:, :, None] * centered[:, None, :]
        ) / (len(p) - 1)
        low = float(np.sqrt(max(0, np.linalg.eigvalsh(cov)[:, 0].min())))
        rows.append(
            {
                "frame": frame,
                "id": frame - 928,
                "xy": float(diff),
                "n": len(p),
                "thickness": float(sigma),
                "min_without_one": low,
            }
        )
    assert len(rows) == 632
    print(len(rows), [r for r in rows if r["xy"] > 2])
    (OUT / "rrd_analysis.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    inspect()
