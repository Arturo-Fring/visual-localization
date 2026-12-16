"""Integrity, duplicate and replay checks on the actual local data."""

import hashlib
import json

import numpy as np
from desk import inspect, observe, overlay, state
from evidence import write
from infer import Policy
from inputs import ROOT, Frames
from route import Planner
from vision import angle


def image_hash(f, i):
    return hashlib.sha256(f.rgb(i).tobytes()).digest()


def audit(name, stream=None):
    site, _variant = name.split("/")
    f = Frames(site)
    q = Frames(site, True, stream)
    try:
        q.depth(0)
    except PermissionError:
        pass
    else:
        raise AssertionError("query must not read depth")
    ids = f.survey()
    hashes = {image_hash(f, i) for i in ids}
    queries = [image_hash(q, i) for i in q.queries()]
    folder = ROOT / name
    policy = Policy(folder)
    for (i, j), T in policy.transform.items():
        np.testing.assert_allclose(T @ policy.transform[j, i], np.eye(4), atol=1e-6)
        assert policy.component[i] == policy.component[j]
    frames = policy.map["ids"]
    assert set(frames) <= set(ids)
    delta = np.linalg.inv(policy.poses[:-1]) @ policy.poses[1:]
    turns = sum(
        int(
            np.linalg.norm(T[:3, 3]) < 0.05
            and angle(T) > 10
            and policy.links.has_edge(i, i + 1)
        )
        for i, T in enumerate(delta)
    )
    return {
        "map": len(ids),
        "unique": len(hashes),
        "queries": len(queries),
        "unique_queries": len(set(queries)),
        "duplicates": sum(int(h in hashes) for h in queries),
        "turns": turns,
    }


def editor():
    for key in ["replica-d", "survey"]:
        meta = state(key, "base")
        for layer in (
            "support",
            "margin",
            "slope",
            "residual",
            "reason",
            "mask",
            "labels",
        ):
            assert overlay(key, "base", layer).startswith(b"\x89PNG")
        assert inspect(key, "base", *meta["path"][0])["allowed"]
        assert observe(key, 0)["frame"] >= 0
    p = Planner()
    assert p.plan(None, 0)[0] == "no localization"
    assert p.cell([1e6, 1e6]) is None
    h = json.loads((ROOT / "apartment_0/full/base.scored.json").read_text())["rows"][
        30
    ]["decisions"]["stream"]
    assert p.plan(h, -1)[0] == "unknown goal"
    code, path = p.plan(h, 15)
    assert (
        code == "ok"
        and len(path) > 2
        and np.all(abs(np.diff(path, axis=0)).sum(1) == 1)
    )
    assert p.g["mask"][tuple(np.asarray(path).T)].all()


def online():
    stats = {}
    for file in sorted(ROOT.glob("*/*-timing.json")):
        variant, mode, _ = file.stem.split("-")
        rows = json.loads(
            (file.parent / variant / (mode + ".scored.json")).read_text()
        )["rows"]
        for r in rows:
            actual = r["decisions"].get("stream")
            if actual:
                actual = {
                    k: v
                    for k, v in actual.items()
                    if k not in ("world", "local", "raw")
                }
            assert r["logged"] == actual
        stats[f"{file.parent.name}/{variant}/{mode}"] = json.loads(file.read_text())
    assert len(stats) == 12, len(stats)
    write("runtime", stats)


if __name__ == "__main__":
    sites = [
        "apartment_0/full",
        "office/submaps",
        "1_desk/full",
        "1_desk2/submaps",
        "1_room/submaps",
        "3_walking_xyz/submaps",
        "3_sitting_xyz/submaps",
        "chess/submaps",
    ]
    checks = {k: audit(k) for k in sites}
    checks["office/new"] = audit("office/submaps", "new")
    write("checks", checks)
    print(checks, flush=True)
    editor()
    online()
