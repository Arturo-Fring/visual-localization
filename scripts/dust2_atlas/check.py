"""Инварианты протокола и контроль полной сборки на сохранённом стенде."""

import json

import numpy as np
from common import D
from evidence import windows
from prune import keep
from score import PLAN, E


def check():
    _, table, _ = windows(D.name)
    audit = json.loads((E / "audit.json").read_text())
    assert audit["min_dist"] >= 0.38
    assert not set(map(tuple, PLAN["edges"])).intersection(map(tuple, PLAN["used"]))
    n = len(PLAN["poses"][::8])
    data = np.load(D / "clean/sparse.npz")
    np.testing.assert_array_equal(keep(np.load(D / "fused/sparse.npz")), data["valid"])
    assert data["valid"][data["view"]].all()
    for method in ("pix", "da3", "vggt", "mapk"):
        pose = np.load(D / f"bridge_{method}/sparse.npz")
        assert len(pose["ids"]) == n
        fix = pose["anchor"]
        np.testing.assert_array_equal(pose["ids"][fix], data["ids"][data["valid"]])
        np.testing.assert_array_equal(pose["T"][fix], data["T"][data["valid"]])
        assert pose["valid"][fix].all()
        assert np.isfinite(pose["T"][pose["valid"]]).all()
        for prefix in ["", "refine_"]:
            layer = json.loads((E / f"layer_{prefix}{method}.json").read_text())
            assert layer["extra"] == int((pose["valid"] & ~fix).sum())
            assert len(list((D / f"z_{prefix}{method}").glob("depth*.npz"))) == sum(
                pose["valid"]
            )
            if prefix:
                assert "mv3" in layer and "mv1" in layer
    topology = json.loads((D / "clean/topology.json").read_text())
    fix = np.load(D / "bridge_pix/sparse.npz")["anchor"]
    for key in ["physical", "inferred"]:
        for a, b, steps in topology[key]:
            assert a != b
            for i, j in steps:
                assert j - i == 8
                assert (fix[i // 8] and fix[j // 8]) == (key == "physical")
    for split in ["queries", "stress"]:
        for tag in ("loops", "clean", "clean_117", "z_refine_pix", "joint", "agree"):
            rows = json.loads((D / tag / f"{split}.json").read_text())
            assert len(rows) == len(PLAN["queries"])
            score = np.load(E / f"{tag}_{split}.npz")
            np.testing.assert_array_equal([r["n"] > 0 for r in rows], score["valid"])
    print(D.name, n, len(table["pix"]), len(topology["seed_ids"]), "OK")


if __name__ == "__main__":
    check()
