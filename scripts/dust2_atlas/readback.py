"""Локализация скоплений конфликтов непосредственно в записанной сцене Rerun."""

import json
import os
from pathlib import Path

import numpy as np
from rerun.experimental import RrdReader


def inspect(root):
    paths = ["raw/conflict", "checked/conflict", "added", "track", "failures/rejected"]
    paths.append("retry")
    pts = {}
    reader = RrdReader(root / "atlas.rrd")
    for c in reader.store().stream():
        key = str(c.entity_path).removeprefix("/map/")
        if key in paths:
            b = c.to_record_batch()
            pts[key] = np.array(b.column("Points3D:positions").to_pylist()[0])
    out = {k: len(v) for k, v in pts.items()}
    for key, tag, mode in [
        ("raw/conflict", "pix", "0"),
        ("checked/conflict", "refine_pix", "mv3"),
    ]:
        layer = json.loads((root / f"eval/layer_{tag}.json").read_text())
        assert out[key] == layer[mode]["false_clear"]
    assert out["added"] == layer["extra"]
    assert (
        out.get("retry", 0) + out["added"] + out["track"]
        == json.loads((root / "eval/map_retry.json").read_text())["kept"]
    )

    def points(k):
        return set(map(tuple, pts[k]))

    x = points(paths[0])
    y = points(paths[1])
    out.update(persist=len(x & y), new=len(y - x), removed=len(x - y))
    xy = pts[paths[1]][:, :2]
    near = np.linalg.norm(xy[:, None] - xy, axis=2) < 1.0
    j = near.sum(1).argmax()
    out.update(radius_1m=int(near[j].sum()), center=xy[j].tolist())
    print(root, out)
    (root / "eval/rrd.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    inspect(Path(os.environ["MOTION_ROOT"]))
