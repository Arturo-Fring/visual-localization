"""Оценка отдельной сборки по внешним данным после фиксации всех её ответов."""

import json
from pathlib import Path

import numpy as np
from evaluate import D, align, apply, inputs, node, truth


def main():
    root = D / "rebuild"
    poses = [json.loads(line) for line in (root / "new.jsonl").read_text().splitlines()]
    seeds = json.loads((root / "topology.json").read_text())["seed_ids"]
    tr, quality = align("rebuild/loops")
    centers = truth("loops")[seeds, :2]
    gt, labels, _ = inputs("fresh")
    assert len(poses) == len(gt)
    target = np.linalg.norm(gt[:, None, :2] - centers, axis=-1).argmin(1)
    pred = apply(np.array([p.get("center", [0.0, 0.0, 0.0]) for p in poses]), tr)
    place = np.array([p["place"] for p in poses])
    ok = place >= 0
    dist = np.linalg.norm(pred[ok, :2] - gt[ok, :2], axis=1)
    report = {
        "pose": quality,
        "places": len(seeds),
        "n": len(gt),
        "accepted": int(ok.sum()),
        "native": int((place == target).sum()),
        "anchor": int((node(pred[ok]) == labels[ok]).sum()),
        "gross": int((dist > 2).sum()),
        "within25": int((dist < 0.25).sum()),
    }
    print(report)
    Path("docs/lab_evidence/dust2-motion").mkdir(exist_ok=True, parents=True)
    Path("docs/lab_evidence/dust2-motion/rebuild.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
