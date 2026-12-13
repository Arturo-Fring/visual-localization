"""Разделение по RGB и позициям, повторяемость и временная шкала."""

import hashlib
import json

import cv2
import numpy as np
from scipy.spatial import cKDTree
from sequence_graph import ROOT, SOURCES, Z, rgbfile, schedule


def check():
    known = set()
    report = {}
    groups = {}
    for site in ("court", "vault"):
        groups[site + "_base"] = sorted((ROOT / "atlas" / site / "rgb").glob("*.png"))
        groups[site + "_extra"] = sorted(
            (ROOT / "field" / site / "survey").glob("*.png")
        )
    for split in SOURCES:
        records = [item for clip in schedule(split) for item in clip]
        groups[split] = [rgbfile(*r) for r in records]
    for name in [
        "court_base",
        "vault_base",
        "court_extra",
        "vault_extra",
        "train",
        "dev",
        "test",
        "repeat",
    ]:
        hashes = set()
        stamp = hashlib.sha256()
        for f in groups[name]:
            img = cv2.imread(str(f))
            assert img.shape == (360, 480, 3)
            key = hashlib.sha256(img).digest()
            hashes.add(key)
            stamp.update(key)
        if name in SOURCES:
            assert len(hashes) == len(groups[name])
            assert not (hashes & known)
        known.update(hashes)
        report[name] = [len(groups[name]), len(hashes), stamp.hexdigest()]
        print(name, len(hashes), flush=True)
    for split in ("test", "repeat"):
        for tag in SOURCES[split]:
            site = tag.replace("new2", "").replace("new", "")
            p = Z / tag
            q = np.load(p / "eval/poses.npy")
            previous = [
                np.load(ROOT / r / site / "eval/probes.npz")["poses"]
                for r in (["field"] if site == "mid" else ["field", "field-second"])
            ]
            if split == "repeat":
                previous.append(np.load(Z / ("new" + site) / "eval/poses.npy"))
            gap = cKDTree(np.vstack(previous)[:, :2]).query(q[:, :2])[0].min()
            assert gap >= 0.2 - 1e-8
            dt = np.load(p / "dt.npy")
            speed = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) / dt[1:]
            speed = np.delete(speed, np.arange(149, 1199, 150))
            report[tag] = {
                "min_gap": float(gap),
                "dt": np.percentile(dt, [0, 50, 100]).tolist(),
                "speed": np.percentile(speed, [0, 50, 95, 100]).tolist(),
            }
    (Z / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    check()
