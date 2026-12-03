"""Сравнить кандидаты мест из reference-наблюдений с маршрутной разметкой.

Запуск: .lab/envs/cpu-geometry/bin/python examples/library/discover_places.py
Query и validation не читаются. Кластеры не являются графом проходимости.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import adjusted_rand_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.research.place_discovery import cluster_observations


def run(output: Path) -> list[dict]:
    """Оценить согласие кластеров с независимой авторской разметкой мест."""
    features = ROOT / ".lab/features/house-sequences-v1/eigenplaces"
    reference = np.load(features / "reference.npy")
    ids = json.loads((features / "reference.json").read_text())["ids"]
    rows = json.loads((ROOT / ".lab/datasets/house-sequences-v1/evaluation/reference.json").read_text())["labels"]
    if ids != [row["id"] for row in rows]:
        raise ValueError("Reference IDs and labels are misaligned")
    xy = np.array([[row["x"], row["y"]] for row in rows])
    labels = [row["place"] for row in rows]
    result = []
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for axis, weight in zip(axes, (0.0, 0.5, 1.0)):
        clusters = cluster_observations(reference, 4, positions_xy=xy, spatial_weight=weight)
        score = float(adjusted_rand_score(labels, clusters))
        result.append({"spatial_weight": weight, "clusters": int(len(set(clusters))),
                       "adjusted_rand_index": score,
                       "sizes": [int(np.sum(clusters == i)) for i in sorted(set(clusters))]})
        axis.scatter(xy[:, 0], xy[:, 1], c=clusters, cmap="tab10", s=17)
        axis.set_title(f"w={weight:g}, ARI={score:.3f}")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=.2)
    figure.suptitle("Кандидаты мест из reference: цвет = кластер, координаты = GT карты")
    figure.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "reference-place-clusters.png", dpi=150)
    plt.close(figure)
    (output / "place-clusters.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run(ROOT / "docs/lab_evidence/2026-12-03/map-selection"),
                     ensure_ascii=False, indent=2))
