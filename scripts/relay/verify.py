"""Читаем журнал Rerun обратно и сверяем времена, выдачу, отказ и альтернативы."""

import sys

import numpy as np
from rerun.experimental import RrdReader
from visual import ROOT


def check(name):
    start, n = (2960, 80) if name == "test" else (0, 480)
    sel = slice(start, start + n)
    bank = np.load(ROOT / f"seq_{name}.npz")
    win = np.load(ROOT / f"consensus_{name}.npz")["idx"][sel]
    address = np.load(ROOT / f"address_consensus_{name}.npy")[sel]
    times = np.r_[0, np.cumsum(bank["dt"][sel][1:])]
    pos = "/карта/поза/решение"
    counts = {
        p: np.zeros(n, int)
        for p in [
            "/запрос",
            "/панель",
            "/опора",
            "/пары",
            "/карта/кандидаты",
            pos,
            "/карта/лучи",
            "/пары/соответствия",
        ]
    }
    seen = set()
    for chunk in RrdReader(str(ROOT / f"demo-{name}.rrd")).store().stream():
        path = str(chunk.entity_path)
        seen.add(path)
        if path not in counts:
            continue
        batch = chunk.to_record_batch()
        keys = batch.schema.names
        if "кадр" not in keys:
            continue
        ids = batch.column("кадр").to_numpy() - start
        assert np.all((ids >= 0) & (ids < n))
        np.testing.assert_allclose(
            batch.column("секунды").to_numpy().astype("int64") * 1e-9,
            times[ids],
            atol=1e-7,
        )
        np.add.at(counts[path], ids, 1)
        if path == "/карта/кандидаты":
            np.testing.assert_array_equal(
                [len(z) for z in batch.column("candidate_id").to_pylist()],
                bank["lengths"][sel][ids] - (win[ids] >= 0),
            )
        if path in [pos, "/карта/лучи", "/пары/соответствия"]:
            assert np.all((win[ids] < 0) == ("Clear:is_recursive" in keys)), keys
        if path == pos and "winner" in keys:
            for k, expected in [("winner", win), ("address", address)]:
                np.testing.assert_array_equal(
                    np.array(batch.column(k).to_pylist()).ravel(), expected[ids]
                )
    for p, v in counts.items():
        assert (v == 1).all(), (p, v)
    for k in ("первичные", "прямые", "новые"):
        assert "/карта/связи/" + k in seen
    print(name, n, "кадров, отказов", sum(win < 0))


if __name__ == "__main__":
    check(sys.argv[1])
