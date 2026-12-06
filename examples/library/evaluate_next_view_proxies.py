"""Сопоставить слепые оценки следующей позы с реальным приростом поверхности."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from examples.library.replay_camera_planning import load_candidate_poses, reveal_depth_points
from uirs.maps.occupancy import OccupancyGrid
from uirs.research.occupancy_information import first_unknown_cells
from uirs.research.view_planning import candidate_scores, surface_cells


def run() -> dict:
    """Заморозить предсказания до чтения query depth и измерить ранги."""
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = json.loads((capture / "observations.json").read_text())
    row_by_id = {row["id"]: row for row in rows}
    K = np.asarray(json.loads((capture / "camera.json").read_text())["K"], dtype=float).reshape(3, 3)
    reference_ids = {f"grid_h0_r{r}_c{c}" for r in range(4) for c in (0, 2)}
    poses = load_candidate_poses(capture, list(row_by_id))
    ref_points = [reveal_depth_points(capture, row_by_id[name], K, poses[name])
                  for name in sorted(reference_ids)]
    known = np.concatenate(ref_points)
    known_cells = surface_cells(known, .15)
    candidates = {name: pose for name, pose in poses.items() if name not in reference_ids}
    small_k = K.copy()
    small_k[:2] /= 4
    nbv = candidate_scores(known, candidates, small_k, 100, 75, "nbv")
    fisher = candidate_scores(known, candidates, small_k, 100, 75, "fisher")
    occupancy = OccupancyGrid.load(ROOT / ".lab/results/spatial-map-pilot-2026-12-04/occupancy.npz")
    frontier = {name: len(first_unknown_cells(occupancy, K, pose.T_world_optical,
                                              400, 300, pixel_stride=20))
                for name, pose in candidates.items()}
    evidence = ROOT / "docs/lab_evidence/2026-12-06"
    frozen = {name: {"nbv": nbv[name], "fisher": fisher[name],
                     "frontier_bits_proxy": frontier[name]} for name in candidates}
    (evidence / "next-view-scores-before-reveal.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2) + "\n")
    # Только после записи замороженного решения открывается глубина query.
    gains = {name: len(surface_cells(reveal_depth_points(capture, row_by_id[name], K, pose), .15)
                       - known_cells) for name, pose in candidates.items()}
    names = list(candidates)
    values = np.asarray([gains[name] for name in names])
    policies = {"nbv": nbv, "fisher": fisher, "frontier_bits_proxy": frontier}
    comparison = {}
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for axis, (label, scores) in zip(axes, policies.items()):
        predicted = np.asarray([scores[name] for name in names])
        rank_test = spearmanr(predicted, values)
        chosen = max(names, key=lambda name: scores[name])
        comparison[label] = {"spearman": float(rank_test.statistic),
                             "spearman_pvalue": float(rank_test.pvalue),
                             "selected": chosen,
                             "maximum_score_ties": int(np.count_nonzero(predicted == predicted.max())),
                             "selected_new_cells": gains[chosen]}
        axis.scatter(predicted, values, s=22)
        axis.set(xlabel=label, ylabel="Новые клетки 0,15 м")
        axis.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(evidence / "next-view-proxy-vs-gain.png", dpi=140)
    plt.close(figure)
    report = {"mode": "oracle_candidate_poses_hidden_query_depth",
              "reference_count": len(reference_ids), "candidate_count": len(candidates),
              "known_surface_cells": len(known_cells),
              "mean_random_new_cells": float(values.mean()),
              "best_actual_new_cells": int(values.max()),
              "policies": comparison,
              "actual_gain": gains,
              "limitations": "Одношаговая oracle-проверка; позы кандидатов известны, глубина query не использована при выборе"}
    (evidence / "next-view-proxy-evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return {key: value for key, value in report.items() if key != "actual_gain"}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
