"""Обратное чтение RRD с проверкой всех временных меток и выдачи каждого кадра."""

import sys

import numpy as np
from flow_view import RANGES
from rerun.experimental import RrdReader
from visual import ROOT


def check(name):
    start, end = RANGES[name]
    n = end - start
    res = dict(np.load(ROOT / f"transport_{name}_fresh.npz"))
    dt = np.load(ROOT / name / "dt.npy")
    seconds = np.r_[0, np.cumsum(dt[start + 1 : end])]
    paths = [
        "/решение",
        "/пара",
        "/пара/треки",
        "/зал/ответ",
        "/зал/кандидаты",
        "/итог",
        "/ошибка/Перенос",
        "/оценка/лидер",
    ]
    counts = {p: np.zeros(n, int) for p in paths}
    for chunk in RrdReader(str(ROOT / f"flow-{name}.rrd")).store().stream():
        path = str(chunk.entity_path)
        if path not in counts:
            continue
        batch = chunk.to_record_batch()
        keys = batch.schema.names
        if "кадр" not in keys:
            continue
        ids = batch.column("кадр").to_numpy()
        assert np.all((ids >= start) & (ids < end))
        np.testing.assert_allclose(
            batch.column("секунды").to_numpy().astype("int64") * 1e-9,
            seconds[ids - start],
            atol=1e-7,
        )
        np.add.at(counts[path], ids - start, 1)
        if path == "/решение":
            for key, expected in [
                ("action", res["reason"]),
                ("address", res["address"]),
                ("inliers", res["stats"][:, 1]),
            ]:
                np.testing.assert_array_equal(
                    np.array(batch.column(key).to_pylist()).ravel(), expected[ids]
                )
        if path == "/зал/ответ":
            assert np.all((res["address"][ids] < 0) == ("Clear:is_recursive" in keys))
        if path == "/пара/треки":
            expected = res["stats"][ids, 2]
            if "Clear:is_recursive" in keys:
                assert np.all(expected == 0)
            else:
                np.testing.assert_array_equal(
                    [len(x) for x in batch.column("station").to_pylist()], expected
                )
    for k, v in counts.items():
        assert (v == 1).all(), k
    print(name, n, "кадров", np.bincount(res["reason"][start:end]))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        check(s)
