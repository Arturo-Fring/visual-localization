"""Сопоставить MANIQA с вкладом 32 reference-видов в независимый VPR."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import spearmanr

from examples.library.maniqa_cpu import run as score_images


def selected_reference_indices(places: list[str], per_place: int = 8) -> list[int]:
    """Взять одинаковое число кадров каждого места по времени reference."""
    labels = np.asarray(places)
    indices = []
    for place in sorted(set(places)):
        eligible = np.flatnonzero(labels == place)
        indices.extend(eligible[np.linspace(0, len(eligible) - 1,
                                            per_place, dtype=int)].tolist())
    return sorted(indices)


def run() -> dict:
    """Получить MANIQA без query, затем сопоставить с сохранённой оценкой."""
    manifest = json.loads((ROOT / ".lab/datasets/house-sequences-v1/reference.json").read_text())
    labels = [row["place"] for row in json.loads((ROOT /
        ".lab/datasets/house-sequences-v1/evaluation/reference.json").read_text())["labels"]]
    indices = selected_reference_indices(labels)
    images = [Path(manifest["frames"][index]["rgb"]) for index in indices]
    detailed = score_images(images, ROOT / ".lab/results/maniqa-reference-32",
                            num_crops=3)
    utility = json.loads((ROOT / "docs/lab_evidence/2026-12-06/quality-vs-retrieval.json").read_text())
    if utility["reference_ids"] != [frame["id"] for frame in manifest["frames"]]:
        raise ValueError("Несовпадение ID эталонов и оценки локализации")
    scores = np.asarray([row["score"] for row in detailed["images"]])
    correlations = {}
    for model in ("cosplace", "eigenplaces"):
        hits = np.asarray(utility["models"][model]["correct_top1_hits"])[indices]
        correlations[model] = {"overall_spearman": float(spearmanr(scores, hits).statistic),
                               "by_place_spearman": {place: float(spearmanr(
                                   scores[np.asarray(labels)[indices] == place],
                                   hits[np.asarray(labels)[indices] == place]).statistic)
                                   for place in sorted(set(labels))},
                               "hits": hits.tolist()}
    output = {"model": "MANIQA Koniq10k", "reference_indices": indices,
              "reference_ids": [manifest["frames"][index]["id"] for index in indices],
              "places": [labels[index] for index in indices],
              "scores": scores.tolist(), "num_crops": 3,
              "crop_score_std": [float(np.std(row["crop_scores"])) for row in detailed["images"]],
              "correlations_with_independent_query_utility": correlations,
              "peak_rss_kib": detailed["peak_rss_kib"],
              "mean_seconds_per_image": float(np.mean([row["seconds"] for row in detailed["images"]]))}
    destination = ROOT / "docs/lab_evidence/2026-12-07/maniqa-retrieval-32.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    return output


if __name__ == "__main__":
    report = run()
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("scores", "reference_indices", "reference_ids", "places",
                                     "crop_score_std")}, ensure_ascii=False, indent=2))
