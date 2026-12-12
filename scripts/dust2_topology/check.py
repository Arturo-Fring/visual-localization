"""Проверка графа, отказов, причинности и независимая оценка досъёмки."""

import itertools
import json

import numpy as np
from accuracy import metrics, support, truth
from frame import CELL, H, Map
from localize import AtlasPlaces
from paths import route, routes
from regions import distance
from scipy import ndimage as nd
from sweep_check import checked_sweep


def risks():
    m = Map()
    z = dict(np.load(H / "regions.npz"))
    clean = distance(m, True)
    pairs = np.loadtxt(H / "eval/paths_graph.csv", delimiter=",", dtype=int)[:, :2]
    bad = {edge for edge, status in checked_sweep(H).items() if status != "clear"}
    for tag in ["labels", "parents", "states"]:
        mask = z[tag]
        assert all(nd.label(mask == i)[1] == 1 for i in range(mask.max() + 1))
    graph = routes()[0]
    for e in graph["links"]:
        p = np.array(e["path"])
        assert np.all(np.abs(np.diff(p, axis=0)).sum(1) == 1)
        assert np.array_equal(
            p[[0, -1]], np.array(graph["representatives"])[[e["a"], e["b"]]]
        )
        visited = z["states"][tuple(p.T)]
        assert set(visited) == {e["a"], e["b"]}
        changes = np.flatnonzero(np.diff(visited))
        assert len(changes) == 1 and p[changes[0]].tolist() == e["portal"]
        assert np.isclose(e["length"], (len(p) - 1) * CELL)
    assert np.array_equal(
        z["labels"][tuple(z["centers"].T)], np.arange(len(z["centers"]))
    )
    out = {}
    for radius in [None, 0.3, 0.5, 0.7, 1.0]:
        g = routes(support=None if radius is None else clean <= radius)
        valid = unsafe = 0
        for a, b in pairs:
            if not np.isfinite(g[1][a, b]):
                continue
            path = route(int(a), int(b), g)
            if any(
                tuple(sorted(pair)) in bad for pair in itertools.pairwise(path["parts"])
            ):
                unsafe += 1
            else:
                valid += 1
        out[str(radius)] = {
            "edges": len(g[3]) // 2,
            "valid": valid,
            "unsafe": unsafe,
            "abstain": len(pairs) - valid - unsafe,
        }
    assert (
        out["None"]["valid"]
        == json.loads((H / "eval/space.json").read_text())["routes"]["valid_swept"]
    )
    print(H, out)
    return out


def verify_stream(model, filename, reference):
    """Проверить адрес и компоненту движения даже при совпадающем XY."""
    rows = [json.loads(line) for line in (H / filename).read_text().splitlines()]
    for i, (row, xy) in enumerate(zip(rows, reference, strict=True)):
        assert row["frame"] == i
        if not np.isfinite(xy).all():
            assert row["status"] == "unknown" and row["place"] is None
            continue
        np.testing.assert_allclose(row["xy"], xy, atol=1e-5)
        dist, j = model.snap.query(xy)
        assert row["place"] == model.regions[j] and row["parent"] == model.parents[j]
        assert row["within_map"] == (dist <= 0.25)
        state = model.states[j]
        assert row["part"] == (int(state) if state >= 0 and dist <= 0.25 else None)
        assert row["status"] == ("held" if row["age"] else "pnp")


def extra(offset):
    prefix = "offset_" if offset else ""
    m = AtlasPlaces()
    x, scale = truth(offset)
    pred = dict(np.load(H / (prefix + "pred.npz")))
    rows = json.loads((H / (prefix + "pnp.json")).read_text())
    np.testing.assert_allclose(
        m.fuse(rows[:83], "graph"), pred["graph"][:83], equal_nan=True
    )
    if offset:
        verify_stream(m, "online.jsonl", pred["graph"][:150])
    for strategy in ("directed", "random"):
        f = H / f"{prefix}new_{strategy}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        pred[strategy] = m.fuse(r, "single")
        pred[strategy + "_hold"] = m.fuse(r, "hold")
        combined = [a if a["n"] else b for a, b in zip(rows, r, strict=True)]
        pred[strategy + "_backup"] = m.fuse(combined, "hold")
    out = {}
    for name in [
        "pnp",
        "hold",
        "speed",
        "graph",
        "directed",
        "random",
        "directed_hold",
        "random_hold",
        "directed_backup",
        "random_backup",
    ]:
        if name not in pred:
            continue
        xy = pred[name]
        a = metrics(m, x, xy, scale)
        a["supported"], a["beyond"] = support(m, x, xy, scale)
        out[name] = a
    print(prefix, [(k, v["correct"], v["gross"]) for k, v in out.items()])
    return out


if __name__ == "__main__":
    from confirm import combine

    m = AtlasPlaces()
    a, b = [
        json.loads((H / f"reserve_{key}.json").read_text())
        for key in ["pnp", "new_directed"]
    ]
    verify_stream(m, "confirmed.jsonl", combine(m, a, b)[:150])
    results = {"routes": risks(), "passes": extra(False), "offset": extra(True)}
    (H / "eval/check.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
