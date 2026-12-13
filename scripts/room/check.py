"""Проверки геометрии, разделения данных и исправлений. Только локальные файлы."""

import hashlib
import json

import numpy as np
from assess import fit
from decision import answer
from floorplan import load, override
from places import graph
from room_data import MODES, OLD, ROOT, SITES, bundle, source, survey
from route import route
from scipy.spatial import cKDTree


def run():
    x = np.array([[0, 0], [1, 0], [0, 2]], float)
    y = x @ np.array([[0, 1], [-1, 0]]) + [10, 20]
    r, t, s = fit(x, y)
    np.testing.assert_allclose(x @ r + t, y)
    assert np.isclose(s, 1.0) and np.linalg.det(r) > 0
    assert answer([], np.zeros(0)) is None
    assert answer([{}], np.array([0.89])) is None
    for site in SITES:
        src = source(site)
        rgb = src / "rgb"
        q = np.load(ROOT / "test" / site / "eval/poses.npy")
        refs = np.vstack(
            [
                np.load(src / "eval/survey.npy"),
                *[
                    np.load(OLD / split / site / "eval/poses.npy")
                    for split in ("dev", "test")
                ],
            ]
        )
        assert cKDTree(refs).query(q)[0].min() > 1e-8
        for mode in MODES:
            d = survey(mode, site)
            assert (d / "rgb").samefile(rgb)
            assert (d / "depth").samefile(src / "depth") == (mode == "sensor")
            p = bundle(mode, site)
            bank = np.load(p / "bank.npz")
            assert np.isfinite(bank["xyz"]).all()
            assert len(bank["view"]) == len(bank["d"])
        for mode in ("stereo", "sensor"):
            file = bundle(mode, site)
            a = load(mode, site)
            b = np.load(file / "places.npz")
            assert a["signature"] == b["signature"]
            assert a["allowed"][tuple(b["path"].T)].all()
            assert np.all(np.abs(np.diff(b["path"], axis=0)).sum(1) == 1)
            assert (b["labels"] >= 0).sum() == a["allowed"].sum()
    mode, site = "stereo", "apartment_0"
    p = bundle(mode, site)
    before = hashlib.sha256((p / "auto.npz").read_bytes()).digest()
    a = load(mode, site)
    line = route(mode, site)
    mid = line[len(line) // 2]
    box = (mid + [[-3, -3], [-3, 3], [3, 3], [3, -3]]).tolist()
    example = {
        "version": 1,
        "scene": site,
        "mode": mode,
        "signature": str(a["signature"]),
        "source": "synthetic-test",
        "polygons": [{"cells": box, "action": "block"}],
    }
    sample = ROOT / "example.json"
    sample.write_text(json.dumps(example, indent=2))
    assert not load(mode, site, sample)["allowed"][tuple(mid)]
    changed = graph(mode, site, sample)
    assert changed["labels"][tuple(mid)] == -1
    assert hashlib.sha256((p / "auto.npz").read_bytes()).digest() == before
    example["polygons"][0]["action"] = "pass"
    assert override(a, example)[tuple(mid)] == 1
    example["signature"] = "invalid"
    try:
        override(a, example)
    except ValueError:
        pass
    else:
        raise AssertionError("Принята правка для другой карты")
    print("Проверки пройдены")


if __name__ == "__main__":
    run()
