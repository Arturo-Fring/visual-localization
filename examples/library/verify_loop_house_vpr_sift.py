"""Проверить SIFT-геометрию для Top-3 кандидатов CosPlace на Loop House.

Пример: PYTHONPATH=. .lab/envs/cpu-geometry/bin/python \
  examples/library/verify_loop_house_vpr_sift.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uirs.methods.feature_matching import fundamental_inlier_count, sift_ratio_mutual
from uirs.evaluation.place_retrieval import place_scores


def sift_geometry(first: tuple, second: tuple) -> dict:
    """Оценить F по M×2 пиксельным соответствиям; возвращать число инлайеров.

    F связывает точки двух кадров уравнением x₂ᵀ F x₁=0 и не даёт
    метрического масштаба. При <8 совпадениях оценка не выполняется.
    Вырожденные плоскостные сцены могут давать высокое число инлайеров.
    """
    points0, points1 = sift_ratio_mutual(first, second)
    return fundamental_inlier_count(points0, points1)


def run() -> dict:
    """Измерить геометрию без GT, затем оценить места по отдельным меткам."""
    root = ROOT / ".lab/features/loop-house-v1/cosplace"
    ref = np.load(root / "reference.npy", allow_pickle=False)
    dev = np.load(root / "development.npy", allow_pickle=False)
    ref_ids = json.loads((root / "reference.json").read_text())["ids"]
    dev_ids = json.loads((root / "development.json").read_text())["ids"]
    ref_labels = json.loads((ROOT / ".lab/datasets/loop-house-v1/evaluation/reference.json").read_text())["labels"]
    dev_labels = json.loads((ROOT / ".lab/datasets/loop-house-v1/evaluation/development.json").read_text())["labels"]
    ref_places = [row["place"] for row in ref_labels]
    dev_places = [row["place"] for row in dev_labels]
    known_ref = [i for i, place in enumerate(ref_places) if place != "transition"]
    known_dev = [i for i, place in enumerate(dev_places) if place != "transition"]
    places, scores = place_scores(ref[known_ref], [ref_places[i] for i in known_ref], dev[known_dev])
    similarities = dev[known_dev] @ ref[known_ref].T
    ref_paths = {row["id"]: Path(row["rgb"]) for row in
                 json.loads((ROOT / ".lab/datasets/loop-house-v1/reference.json").read_text())["frames"]}
    dev_paths = {row["id"]: Path(row["rgb"]) for row in
                 json.loads((ROOT / ".lab/datasets/loop-house-v1/development.json").read_text())["frames"]}
    chosen_pairs = []
    for row_index, query_index in enumerate(known_dev):
        for place_index in np.argsort(-scores[row_index])[:3]:
            place = places[place_index]
            candidates = [j for j, index in enumerate(known_ref) if ref_places[index] == place]
            best = max(candidates, key=lambda j: similarities[row_index, j])
            chosen_pairs.append((dev_ids[query_index], ref_ids[known_ref[best]], place,
                                 float(scores[row_index, place_index])))
    sift = cv2.SIFT_create(nfeatures=512)
    images = {}
    started = perf_counter()
    for identifier in {name for q, r, _, _ in chosen_pairs for name in (q, r)}:
        path = (dev_paths if identifier in dev_paths else ref_paths)[identifier]
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        images[identifier] = sift.detectAndCompute(gray, None)
    extraction_s = perf_counter() - started
    rows = []
    for query_id, reference_id, place, score in chosen_pairs:
        tick = perf_counter()
        geometry = sift_geometry(images[query_id], images[reference_id])
        rows.append({"query": query_id, "reference": reference_id, "place": place,
                     "cosine": score, "matching_seconds": perf_counter() - tick, **geometry})
    by_query = {}
    for row in rows:
        by_query.setdefault(row["query"], []).append(row)
    comparison = []
    for query_index in known_dev:
        identifier = dev_ids[query_index]
        candidates = by_query[identifier]
        vpr = max(candidates, key=lambda row: row["cosine"])
        geometry = max(candidates, key=lambda row: (row["inliers"], row["cosine"]))
        comparison.append({"query": identifier, "truth": dev_places[query_index],
                           "vpr": vpr["place"], "inliers_rank": geometry["place"],
                           "top3_contains_truth": any(row["place"] == dev_places[query_index]
                                                      for row in candidates)})
    result = {"protocol": "CosPlace Top-3 unique places; highest-cosine image per place; SIFT 512 + ratio/mutual + F RANSAC; no tuning",
              "queries": len(comparison), "pairs": len(rows),
              "vpr_top1": float(np.mean([r["vpr"] == r["truth"] for r in comparison])),
              "inlier_rank_top1": float(np.mean([r["inliers_rank"] == r["truth"] for r in comparison])),
              "top3_oracle_ceiling": float(np.mean([r["top3_contains_truth"] for r in comparison])),
              "extraction_seconds": extraction_s, "pair_rows": rows, "comparison": comparison}
    destination = ROOT / "docs/lab_evidence/2026-12-09/loop-house-vpr"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "cosplace-sift.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    matrix = np.array([[row["inliers"] for row in by_query[dev_ids[i]]] for i in known_dev])
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, aspect="auto", cmap="magma")
    axis.set(title="SIFT F-RANSAC: инлайеры трёх CosPlace кандидатов",
             xlabel="Ранг кандидата VPR", ylabel="Development запрос",
             xticks=range(3), xticklabels=[1, 2, 3])
    fig.colorbar(image, ax=axis, label="Инлайеры")
    fig.tight_layout()
    fig.savefig(destination / "cosplace-sift.png", dpi=150)
    plt.close(fig)
    return result


if __name__ == "__main__":
    report = run()
    print({key: report[key] for key in ("pairs", "vpr_top1", "inlier_rank_top1",
                                         "top3_oracle_ceiling", "extraction_seconds")})
