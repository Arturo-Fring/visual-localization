"""Проверка записей и поиск кадров с ошибками по сохранённой геометрии Rerun."""

import json
from pathlib import Path

import numpy as np
from rerun.experimental import RrdReader

D = Path(".lab/dust2/motion")


def read(file, time, fields):
    result = {k: {} for k in fields}
    for c in RrdReader(D / file).store().stream():
        key = str(c.entity_path)
        if key not in fields:
            continue
        b = c.to_record_batch()
        if fields[key] not in b.column_names:
            continue
        values = b.column(fields[key]).to_pylist()
        steps = b.column(time).to_pylist() if time in b.column_names else [-1]
        for k, v in zip(steps, values, strict=True):
            if v is not None:
                result[key][k] = np.array(v)
    return list(result.values())


def main():
    tracks, normal, strict = read(
        "survey.rrd",
        "кадр",
        {
            "/frame/tracks": "Points2D:positions",
            "/map/normal/conflict": "Points3D:positions",
            "/map/strict/conflict": "Points3D:positions",
        },
    )
    truth, pred, points, links = read(
        "localization.rrd",
        "запрос",
        {
            "/map/current/truth": "Transform3D:translation",
            "/map/current/estimate": "Transform3D:translation",
            "/map/current/inliers": "Points3D:positions",
            "/pair/links": "LineStrips2D:strips",
        },
    )
    grid = json.loads((D / "eval/grid.json").read_text())
    assert len(tracks) == json.loads((D / "eval/loops_pose.json").read_text())["valid"]
    assert len(normal[-1]) == grid["grid_pix_layer_0.45"]["false_clear"]
    assert len(strict[-1]) == grid["grid_pix_layer_0.7"]["false_clear"]
    assert set(pred) == set(points) == set(links)
    assert len(truth) == len(np.load(D / "test_ids.npy")) + len(
        np.load(D / "eval/fresh.npy")
    )
    bad = []
    good = []
    for i in sorted(pred):
        err = np.linalg.norm((truth[i] - pred[i])[0, :2])
        if err > 2:
            bad.append(
                {
                    "step": i,
                    "xy": float(err),
                    "inliers": len(points[i]),
                    "shared": len(links[i]),
                }
            )
        else:
            good.append(len(points[i]))
    run, poses = read(
        "drive.rrd",
        "кадр",
        {
            "/map/active/truth": "Transform3D:translation",
            "/map/active/pose": "Transform3D:translation",
        },
    )
    live = [
        json.loads(line)
        for k in range(4)
        for line in (D / f"pass{k}.jsonl").read_text().splitlines()
    ]
    assert set(run) == set(range(len(live)))
    assert set(poses) == {i for i, p in enumerate(live) if p["n"]}
    r = {
        "cameras": len(tracks),
        "drive_rejected": sorted(set(run) - set(poses)),
        "observations": sum(map(len, tracks.values())),
        "conflicts": [len(normal[-1]), len(strict[-1])],
        "queries": len(truth),
        "accepted": len(pred),
        "rejected": sorted(set(truth) - set(pred)),
        "gross": bad,
        "other_inliers": np.percentile(good, [5, 50, 95]).tolist(),
    }
    print(r)
    (D / "eval/rrd.json").write_text(json.dumps(r))


if __name__ == "__main__":
    main()
