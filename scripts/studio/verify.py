"""Обратное чтение колонок Rerun. Сверяем запись с исходным журналом RGB и оценкой."""

import gzip
import json
import sys

import numpy as np
from catalog import paths
from rerun.experimental import RrdReader


def check(key, profile):
    _, out, _, site = paths(key)
    folder = out / "profiles" / profile
    a = dict(np.load(folder / "audit.npz"))
    n = len(a["dt"])
    valid = a["ok"] & ~a["other"]
    scores = np.zeros((n, 2))
    alternatives = np.zeros(n, int)
    with gzip.open(out / "stream.jsonl.gz", "rt") as raw:
        for i, line in enumerate(raw):
            row = json.loads(line)
            assert row["i"] == i
            for j in (0, 1):
                scores[i, j] = max(
                    (h["score"] for h in row["h"] if (h["site"] != site) == j),
                    default=0.0,
                )
            points = []
            for h in sorted(row["h"], key=lambda item: -item["score"]):
                if h["site"] == site and all(
                    np.linalg.norm(np.subtract(h["xy"], p)) > 0.25 for p in points
                ):
                    points.append(h["xy"])
            alternatives[i] = len(points) - int(valid[i])
    assert i + 1 == n == 1800
    layers = set()
    counts = {
        k: np.zeros(n, int)
        for k in (
            "/запрос",
            "/статус",
            "/зал/истина/камера",
            "/зал/выдача",
            "/зал/выдача/поза",
            "/пары",
            "/зал/варианты/решения",
        )
    }
    actual = np.full_like(scores, np.nan)
    times = np.r_[0, np.cumsum(a["dt"][:-1])]
    for chunk in RrdReader(str(folder / "study.rrd")).store().stream():
        path = str(chunk.entity_path)
        layers.add(path)
        batch = chunk.to_record_batch()
        if "кадр" not in batch.schema.names:
            continue
        ix = batch.column("кадр").to_numpy()
        if path in ("/вес/лидер", "/вес/другая_карта"):
            actual[ix, int(path.endswith("карта"))] = np.array(
                batch.column("Scalars:scalars").to_pylist()
            ).ravel()
        if path not in counts:
            continue
        if path == "/пары" and "EncodedImage:blob" not in batch.schema.names:
            continue
        if path == "/зал/варианты/решения":
            counts[path][ix] = [
                len(v) for v in batch.column("Arrows3D:vectors").to_pylist()
            ]
            continue
        np.add.at(counts[path], ix, 1)
        if path == "/запрос":
            np.testing.assert_allclose(
                batch.column("секунды").to_numpy().astype("int64") / 1e9, times[ix]
            )
        if path in ("/зал/выдача/поза", "/зал/истина/камера"):
            pos = np.array(batch.column("Arrows3D:origins").to_pylist())[:, 0, :2]
            target = a["xy"] if path.endswith("поза") else a["gt"]
            np.testing.assert_allclose(pos, target[ix, :2], atol=1e-5)
        if path == "/зал/выдача":
            assert np.all(batch.column("Clear:is_recursive").to_pylist())
    np.testing.assert_allclose(actual, scores, atol=1e-6)
    for path, values in counts.items():
        expected = {
            "/зал/выдача/поза": valid,
            "/зал/выдача": ~valid,
            "/пары": scores[:, 0] > 0,
            "/зал/варианты/решения": alternatives,
        }.get(path, np.ones(n))
        np.testing.assert_array_equal(values, expected, err_msg=path)
    for layer in (
        "оригинал/срез",
        "карта/срез",
        "граф/видимость",
        "граф/позы",
        "плотность",
        "ориентиры",
        "сбор",
        "досъёмка",
        "путь/концы",
    ):
        assert any(p.startswith("/зал/" + layer) for p in layers), layer
    result = {
        "frames": n,
        "poses": int(valid.sum()),
        "clears": int((~valid).sum()),
        "alternatives": int(alternatives.sum()),
        "pairs": int(counts["/пары"].sum()),
        "layers": len(layers),
    }
    print(key, profile, result)
    (folder / "verified.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    check(*sys.argv[1:])
