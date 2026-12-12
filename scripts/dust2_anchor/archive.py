"""Другая серия Cycles. Привязка сохранённых RGB к карте только для оценки."""

import json

import numpy as np
from features import OUT, sha256


def prepare():
    m = json.loads((OUT / "map.json").read_text())
    xyz = np.array(m["xyz"])
    stations = xyz[m["stations"]]
    poses = []
    dest = OUT / "archive"
    dest.mkdir(exist_ok=True)
    seen = set()
    images = set()
    k = json.loads((OUT.parent / "global-survey/sensor/camera.json").read_text())["K"]
    for series in [
        "global-survey",
        "place-study",
        "original-extended",
        "topology-demo",
    ]:
        root = OUT.parent / series
        assert np.allclose(
            k, json.loads((root / "sensor/camera.json").read_text())["K"]
        )
        for path in sorted((root / "simulation/evaluation").glob("*.json")):
            pose = json.loads(path.read_text())["actual_xyz_rpy"]
            key = tuple(np.round(pose, 4))
            f = root / "sensor" / path.stem.split("_")[0] / path.stem / "rgb.png"
            h = sha256(f)
            if key in seen or h in images:
                continue
            seen.add(key)
            images.add(h)
            if series == "global-survey":
                continue
            sep = np.linalg.norm(stations[:, :2] - pose[:2], axis=1).min()
            d = np.linalg.norm(xyz[:, :2] - pose[:2], axis=1)
            if sep < 0.55 or d.min() > 0.33:
                continue
            (dest / f"{len(poses):04}.png").write_bytes(f.read_bytes())
            poses.append(
                {
                    "center": pose[:3],
                    "node": m["labels"][d.argmin()],
                    "sep": sep,
                    "src": str(f),
                    "hash": h,
                    "series": series,
                }
            )
    (OUT / "archive_truth.json").write_text(json.dumps(poses, indent=1))
    print(len(poses))


if __name__ == "__main__":
    prepare()
