"""Обратное чтение колонок Rerun. Отдельно проверяем отказ и последовательность оценок."""

import sys

import numpy as np
from rerun.experimental import RrdReader
from room_data import bundle


def check(mode, site, name="room"):
    p = bundle(mode, site)
    expected = np.load(p / (name + ".npy"))
    found = np.full(len(expected), np.nan)
    arrows = np.zeros(len(found), int)
    counts = np.zeros(len(found), int)
    layers = set()
    reader = RrdReader(str(p / (name + ".rrd")))
    for chunk in reader.store().stream():
        key = str(chunk.entity_path)
        layers.add(key)
        batch = chunk.to_record_batch()
        if "кадр" not in batch.schema.names:
            continue
        ix = batch.column("кадр").to_numpy()
        if key == "/score/лидер":
            found[ix] = np.array(batch.column("Scalars:scalars").to_pylist()).ravel()
        if key == "/room/решение/позиция" and "Arrows3D:vectors" in batch.schema.names:
            arrows[ix] = 1
        if key == "/room/варианты/позы":
            counts[ix] = [
                len(v) for v in batch.column("Points3D:positions").to_pylist()
            ]
    np.testing.assert_allclose(found, expected[:, 1], atol=1e-6)
    np.testing.assert_array_equal(arrows, expected[:, 2])
    np.testing.assert_array_equal(counts, expected[:, 3])
    for key in (
        "/room/оболочка/текстура",
        "/room/места/узлы",
        "/room/путь/Дейкстра",
        "/room/опора/габарит",
        "/novel/gauss",
        "/rgb",
    ):
        assert key in layers, key
    print(mode, site, len(found), arrows.sum(), counts.sum(), len(layers), flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        check(*a.split("/"))
