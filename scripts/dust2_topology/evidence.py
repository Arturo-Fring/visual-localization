"""Экспорт чисел и геометрии графа без RGB, исходных сцен и весов сетей."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from compare import ROOT, SITES, read


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export():
    dest = Path("docs/lab_evidence/dust2-topology")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "comparison.json", dest / "comparison.json")
    for s in SITES:
        src = ROOT / s
        to = dest / s
        to.mkdir(exist_ok=True)
        for key in [
            "audit",
            "visual",
            "offset_visual",
            "space",
            "sweep",
            "swept",
            "check",
            "confirm",
            "readback",
        ]:
            shutil.copyfile(src / "eval" / f"{key}.json", to / f"{key}.json")
        for key in ["graph.json", "route.json", "eval/paths_graph.csv"]:
            shutil.copyfile(src / key, to / Path(key).name)
        with (to / "acquisition.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["order", "source", "turn_deg", "gain", "deficit"])
            a = np.load(src / "shots.npz")
            for i in range(int(a["budget"])):
                writer.writerow(
                    [
                        i,
                        int(a["ids"][i]),
                        round(float(np.degrees(a["turn"][i])), 3),
                        round(float(a["extra"][i]), 5),
                        round(float(a["uncertainty"][i]), 5),
                    ]
                )
        frame = np.load(src / "frame.npz")
        meta = {
            "site": s,
            "origin": frame["origin"].tolist(),
            "cell": 0.1,
            "shape": frame["shape"].tolist(),
            "anchors": int(frame["anchor"].sum()),
            "all": len(frame["ids"]),
            "extra": {
                key: len(np.load(src / f"new_{key}.npz")["xyz"])
                for key in ["directed", "random"]
            },
            "sha256": {
                k: digest(src / k)
                for k in [
                    "frame.npz",
                    "terrain.npz",
                    "regions.npz",
                    "topology.rrd",
                    "shots.npz",
                    "ref_salad.npy",
                    "eval/physical.npz",
                    "eval/passes.npy",
                    "eval/offset.npy",
                    "eval/reserve.npy",
                ]
            },
        }
        assert read(s, "audit")["reserve"]["n"] == 900
        (to / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    export()
