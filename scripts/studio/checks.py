"""Локальные регрессионные проверки геометрии, отказов планировщика и экспорта."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from catalog import BUILDS, paths
from desk import inspect as probe
from desk import observe, overlay
from evidence import inspect
from profiles import (
    auto,
    build,
    configured,
    inputs,
    profile_for,
    read,
    restore,
    revisions,
    topology,
)


def check():
    for key in BUILDS:
        a, source = inputs(key)
        # Пересчитываем с нуля, сравниваем с сохранёнными кодами исходной карты.
        np.testing.assert_array_equal(
            auto(a, source, configured(profile_for(key)))["reason"],
            np.load(read(key, "base")[0] / "automatic.npz")["reason"],
        )
        for name in revisions(key):
            assert (
                configured(profile_for(key), name) == read(key, name)[1]["parameters"]
            )
            inspect(key, name)
        for layer in (
            "mask",
            "labels",
            "parents",
            "reason",
            "diff",
            "obstacle",
            "original_obs",
        ):
            assert overlay(key, "base", layer).startswith(b"\x89PNG")
        v = observe(key, 0)
        if v["rows"]:
            index = observe(key, 0, v["rows"][0])
            assert any(row[1] == v["frame"] for row in index["links"])
    mask = np.zeros((24, 16), bool)
    ends = np.array([[3, 4], [19, 4]])
    assert not len(topology(mask, ends, 0.426)["path"])
    mask[2:9, 2:10] = mask[14:22, 2:10] = True
    assert topology(mask, ends, 0.426)["status"] == "Нет связного пути"
    mask[8:15, 4] = True
    assert len(topology(mask, ends, 0.426)["path"]) == 17
    _, c, base = read("replica", "base")
    p, out, mode, site = paths("replica")
    assert probe("replica", "base", 259, 137)["hits"] == [[261, 134], [261, 135]]
    original = (out / "profiles/base/config.json").read_bytes()
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("profiles.paths", return_value=(p, Path(tmp), mode, site)),
    ):
        x, y = c["ends"][0]
        ring = [[x - 1, y - 1], [x + 1, y - 1], [x + 1, y + 1], [x - 1, y + 1]]
        data = {k: c[k] for k in ("key", "parameters", "signature", "ends")}
        data["polygons"] = [{"action": "block", "cells": ring}]
        name = restore(data)
        folder, _, g = read("replica", name)
        assert not g["mask"][x, y] and not len(g["path"])
        assert not np.load(folder / "automatic.npz")["reason"][x, y]
        assert restore(json.loads(json.dumps(data))) == name
        data["polygons"].append({"action": "pass", "cells": ring})
        opened = restore(data)
        assert opened != name and len(read("replica", opened)[2]["path"])
        assert not read("replica", name)[2]["mask"][x, y]
        cells = [[261, 134], [261, 135]]
        data["ends"] = base["centers"][[11, 12]].tolist()
        data["polygons"] = [{"action": "remove", "cells": [q]} for q in cells]
        joined = restore(data)
        inspect("replica", joined)
        folder, _, graph = read("replica", joined)
        assert restore(json.loads(json.dumps(data))) == joined
        assert graph["mask"][259, 137] and not graph["edits"].any()
        assert len(graph["path"]) == 58 and graph["parts"] == 6
        with np.load(folder / "automatic.npz") as original_map:
            np.testing.assert_array_equal(
                np.argwhere(original_map["obstacle"] != graph["obstacle"]), cells
            )
            assert original_map["reason"][259, 137] == 5
        data["polygons"].append({"action": "add", "cells": [cells[0]]})
        closed = read("replica", restore(data))[2]
        assert closed["reason"][259, 137] == 5 and not len(closed["path"])
        data["polygons"] = [{"action": "add", "cells": ring}]
        blocked = read("replica", restore(data))[2]
        assert blocked["reason"][x, y] == 4 and not blocked["mask"][x, y]
        data["signature"] = "foreign"
        try:
            restore(data)
        except ValueError:
            pass
        else:
            raise AssertionError("Принята правка чужой сборки")
        assert base["mask"][x, y] and build("replica", {"side": 0.6})
    assert (out / "profiles/base/config.json").read_bytes() == original
    print(
        "Проверены девять сборок, варианты габарита, пустая карта, разрыв, узкая связь и правки"
    )


if __name__ == "__main__":
    check()
