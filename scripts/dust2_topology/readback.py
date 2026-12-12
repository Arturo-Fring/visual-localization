"""Разбор записанных в Rerun конфликтов и связей с наблюдениями."""

import json
import sys

import numpy as np
from rerun.experimental import RrdReader

sys.path.append(".lab/envs/local-matching/lib/python3.12/site-packages")
from frame import H, Map


def analyse():
    data = {}
    rows = {}
    reader = RrdReader(str(H / "topology.rrd"))
    for c in reader.store().stream():
        path = str(c.entity_path)
        b = c.to_record_batch()
        rows[path] = rows.get(path, 0) + b.num_rows
        if path in ["/map/conflicts", "/map/anchors", "/map/nodes"]:
            data[path] = np.array(b.column("Points3D:positions").to_pylist()[0])[:, :2]
        if path == "/map/bad":
            data[path] = [
                np.array(t)[:, :2]
                for t in b.column("LineStrips3D:strips").to_pylist()[0]
            ]
    assert (
        rows["/query"]
        == rows["/map/truth"]
        == rows["/map/current"]
        == rows["/map/posterior"]
    )
    m = Map()
    conflicts = data["/map/conflicts"]
    anchors = data["/map/anchors"]
    np.testing.assert_allclose(anchors, m.xyz[m.anchor, :2], atol=2e-6)
    d = np.linalg.norm(anchors[:, None] - conflicts[None], axis=-1).min(0)
    faults = []
    for path in data.get("/map/bad", []):
        hit = conflicts[
            np.linalg.norm(conflicts[:, None] - path[None], axis=-1).min(1) < 0.01
        ]
        near = np.linalg.norm(hit[:, None] - m.xyz[None, :, :2], axis=2).argmin(1)
        faults.append(
            {
                "cells": len(hit),
                "cameras": m.ids[near].tolist(),
                "anchor": m.anchor[near].tolist(),
            }
        )
    summary = {
        "steps": rows["/query"],
        "nodes": len(data["/map/nodes"]),
        "conflicts": len(d),
        "median_anchor_m": float(np.median(d)),
        "near_30cm": int((d <= 0.30).sum()),
        "bad": faults,
    }
    print(H, summary)
    (H / "eval/readback.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    analyse()
