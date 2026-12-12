"""Компактный срез численных данных без материалов карты и изображений."""

import csv
import shutil
from pathlib import Path

from score import OUT, load


def save():
    folder = Path("docs/lab_evidence/dust2-anchor")
    folder.mkdir(exist_ok=True, parents=True)
    for f in [
        "map.json",
        "graph.json",
        "report.json",
        "comparison.png",
        "test_confusion.csv",
        "depth_check.csv",
    ]:
        shutil.copyfile(OUT / f, folder / f)
    with (folder / "frames.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "split",
                "id",
                "x",
                "y",
                "z",
                "yaw",
                "pitch",
                "node",
                "rgb_sha256",
                "depth_sha256",
                "stress_sha256",
            ]
        )
        for split in ["survey", "dev", "test", "drive", "extra", "cross", "archive"]:
            q = load("survey" if split == "survey" else split + "_truth")
            hashes = (
                load(split + "_hashes")
                if split != "archive"
                else [[None, t["hash"]] for t in q]
            )
            for i, (t, h) in enumerate(zip(q, hashes, strict=True)):
                writer.writerow(
                    [
                        split,
                        i,
                        *t["center"],
                        t.get("yaw"),
                        t.get("pitch"),
                        t["node"],
                        h[1],
                        h[2] if len(h) > 2 else None,
                        h[3] if len(h) > 3 else None,
                    ]
                )
    with (folder / "predictions.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "split",
                "id",
                "gt",
                "eigen",
                "vote",
                "v1",
                "v2",
                "x1",
                "dense",
                "wide",
                "noisy",
                "final",
                "decision",
                "inliers",
                "x",
                "y",
                "z",
                "yaw",
            ]
        )
        for split in ["test", "test_stress"]:
            tags = [
                "v1_full",
                "v2_full",
                "x1_full",
                "final_dense",
                "final_wide",
                "noisy_full",
                "final_full",
            ]
            preds = [load(tag + "_" + split) for tag in tags]
            for i, (t, *items) in enumerate(
                zip(load("test_truth"), *preds, strict=True)
            ):
                a = items[-1]
                w.writerow(
                    [
                        split,
                        i,
                        t["node"],
                        a["eigen"][0],
                        a["vote"][0],
                        *[r["node"] for r in items],
                        a["decision"],
                        a["n"],
                        *a.get("center", [None] * 3),
                        a.get("yaw"),
                    ]
                )


if __name__ == "__main__":
    save()
