"""Декомпозиция отказов замороженного PnP и диагностическое снятие проверки плоскостности."""

import json
from collections import Counter

import cv2
import numpy as np
import torch
from common import D, key
from locate import CameraMap


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model = CameraMap("clean", "raw")
    rejects = []
    out = D / "flat"
    out.mkdir(exist_ok=True)
    link = out / "sparse.npz"
    if not link.exists():
        link.symlink_to("../clean/sparse.npz")
    for split in ["queries", "stress"]:
        rows = json.loads((D / "clean" / f"{split}.json").read_text())
        for i, answer in enumerate(rows):
            if answer["n"]:
                continue
            row = model.predict(*key(i, split))
            checks = []
            if not row["n"]:
                checks.append("no_pose")
            else:
                if row["n"] < 10:
                    checks.append("few")
                if row["spread"] < 0.001:
                    checks.append("flat")
                if row["near"] > 0.18:
                    checks.append("far")
                if -np.array(row["R"])[1] @ model.up < 0.85:
                    checks.append("tilt")
            assert checks
            rejects.append(
                {"split": split, "i": i, "inliers": row["n"], "reasons": checks}
            )
            if checks == ["flat"]:
                if split == "queries":
                    np.save(out / f"support{i}.npy", np.array(row["support"]))
                row.pop("support", None)
                rows[i] = row
        (out / f"{split}.json").write_text(json.dumps(rows))
    print(D, Counter(k for row in rejects for k in row["reasons"]))
    (D / "eval/rejects.json").write_text(json.dumps(rejects, indent=2) + "\n")


if __name__ == "__main__":
    run()
