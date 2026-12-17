"""Регрессионные проверки геометрии, входов, STUDIO и сохранённых маршрутов."""

import json

import networkx as nx
import numpy as np
from control import align
from desk import inspect, observe, overlay, state
from infer import Policy
from measure import actual
from rigid import adj, covariance, direct, pose
from route import Planner
from sensors import REPORT, SITES, B, Sensor, write
from vision import move


def geometry():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 3))
    x[:, 2] += 4
    desc = np.eye(64, dtype="f")
    T = pose([0.05, -0.2, 0.3], [0.22, -0.1, 0.4])
    y = move(x, np.linalg.inv(T))
    y[:9] += 3
    res = direct((x, desc), (y, desc))
    np.testing.assert_allclose(T, res[0], atol=1e-10)
    assert res[1] == 55
    np.testing.assert_allclose(adj(T) @ adj(np.linalg.inv(T)), np.eye(6), atol=1e-10)
    assert np.trace(covariance(np.ones((64, 3)), 0.01)) > np.trace(covariance(x, 0.01))
    assert direct((x[:4], desc[:4]), (y[:4], desc[:4])) is None


def verify():
    geometry()
    summary = {}
    for s in [*SITES, "1_xyz", "office2"]:
        q = Sensor(s, True)
        try:
            q.depth(0)
        except PermissionError:
            pass
        else:
            raise AssertionError(s)
        site = "office" if s == "office2" else s
        data = json.loads((B / (s + "-decisions.json")).read_text())
        g = Policy(B / site)
        assert np.array_equal(data["ids"], g.map["ids"])
        assert nx.number_connected_components(g.links) == 1 + g.component.max()
        for i, j, h in g.links.edges(data=True):
            assert min(np.linalg.eigvalsh(h["cov"])) > 0
            assert g.component[i] == g.component[j]
        assert [r["i"] for r in data["rows"]] == q.queries()
        for row in data["rows"]:
            assert len(set(row["expanded"])) == len(row["attempts"])
            assert len(row["attempts"]) <= 8
        report = json.loads((REPORT / ("scores-" + s + ".json")).read_text())
        assert report["duplicates"] == (6 if s == "dust" else 0)
        summary[s] = [len(g.links), len(g.links.edges), len(data["rows"])]
    assert not Policy(B / "office").links.has_edge(103, 845)
    summary["requests"] = {}
    for site, key in [("office", "joint-office"), ("apartment_0", "joint")]:
        plan = Planner(key=key)
        R, t, _ = align("joint", site)
        P = actual(Sensor(site), np.load(B / site / "map.npz")["ids"])
        err = (P[:, :3, 3] - t) @ R.T - plan.poses[:, :3, 3]
        assert np.median(np.linalg.norm(err, axis=1)) < 0.05
        cfg = state(key, "base")
        assert cfg["cams"] and observe(key, 0)["rows"]
        assert len(overlay(key, "base", "reason")) > 100
        assert inspect(key, "base", *cfg["centers"][0])
        req = json.loads((B / site / "example-request.json").read_text())
        path = np.array(req["ij"])
        assert plan.g["mask"][tuple(path.T)].all()
        assert np.all(np.abs(np.diff(path, axis=0)).sum(1) == 1)
        assert req["place"] == req["top"][0] and req["goal"] == req["top"][-1]
        edges = set(map(tuple, np.sort(plan.g["edges"], axis=1)))
        assert all(
            tuple(sorted(pair)) in edges
            for pair in zip(req["top"][:-1], req["top"][1:], strict=True)
        )
        assert plan.plan(None, 0)[0] == "no localization"
        summary["requests"][site] = {
            k: v for k, v in req.items() if k not in ("T", "ij")
        }
    write("checks", summary)
    print("Проверены геометрия, карта, доступ к данным, выборки и маршруты.")


if __name__ == "__main__":
    verify()
