"""Скрытый последовательный replay Small House с тремя бюджетами съёмки.

Запуск: MPLCONFIGDIR=/tmp/mpl-uirs .lab/envs/cpu-geometry/bin/python \
  examples/library/replay_limited_survey.py
"""

from __future__ import annotations

import json
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from examples.library.replay_camera_planning import load_candidate_poses, reveal_depth_points
from uirs.research.resources import require_memory_headroom
from uirs.research.view_planning import replay_plan


def run() -> list[dict]:
    """Оценить стратегии до раскрытия depth других кандидатов.

    Время = прямолинейный перелёт центра/0,18 м/с + 1 с съёмки +
    0,5 с решения на кадр. Прямолинейный перелёт не гарантирует проезд
    виртуального youBot; это нижняя оценка стоимости для дискретного пула.
    """
    require_memory_headroom(min_available_gib=3.0, min_swap_free_gib=1.0)
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    observations = json.loads((capture / "observations.json").read_text())
    rows_by_id = {row["id"]: row for row in observations}
    K = np.asarray(json.loads((capture / "camera.json").read_text())["K"],
                   dtype=float).reshape(3, 3)
    thumbnail_K = K.copy()
    thumbnail_K[:2] /= 4
    poses = load_candidate_poses(capture, list(rows_by_id))
    initial = ["grid_h0_r0_c0", "grid_h1_r0_c0"]
    denominator = json.loads((ROOT / "docs/lab_evidence/2026-12-04/view-planning/replay-results.json").read_text())
    universe = denominator["summaries"][0]["full_pool_cells"]
    outcomes = []
    budgets = (("short", 8, 2.0, 20.0), ("medium", 8, 4.0, 35.0))
    for name, frames, distance, seconds in budgets:
        for policy in ("uniform", "random", "poisson", "nbv", "fisher"):
            for seed in ((0, 1, 2) if policy in ("random", "poisson") else (0,)):
                opened: list[str] = []

                def reveal(view_id: str) -> np.ndarray:
                    """Загрузить глубину только принятого вида и проверить SHA."""
                    opened.append(view_id)
                    return reveal_depth_points(capture, rows_by_id[view_id], K,
                                               poses[view_id])

                steps = replay_plan(poses, initial, frames, reveal,
                    thumbnail_K, 100, 75, policy, seed=seed, voxel_m=.15,
                    max_distance_m=distance, max_time_s=seconds,
                    travel_speed_m_s=.18, capture_time_s=1., decision_time_s=.5)
                if opened != [step["view_id"] for step in steps]:
                    raise AssertionError("Глубина непринятого вида раскрыта")
                outcomes.append({"budget_name": name, "frame_budget": frames,
                    "distance_budget_m": distance, "time_budget_s": seconds,
                    "policy": policy, "seed": seed, "frame_count": len(steps),
                    "distance_m": steps[-1]["cumulative_distance_m"],
                    "time_s": steps[-1]["cumulative_time_s"],
                    "covered_cells": steps[-1]["covered_surface_cells"],
                    "coverage_fraction": steps[-1]["covered_surface_cells"] / universe,
                    "selected_ids": opened, "steps": steps})
    destination = ROOT / "docs/lab_evidence/2026-12-07"
    report = {"candidate_count": len(poses), "universe_cells_from_previous_experiment": universe,
              "oracle_candidate_poses": True, "depth_hidden_until_selected": True,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "outcomes": outcomes}
    (destination / "limited-survey.json").write_text(json.dumps(report, ensure_ascii=False,
                                                          indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, (name, _, _, _) in zip(axes, budgets):
        for policy in ("uniform", "random", "poisson", "nbv", "fisher"):
            group = [row for row in outcomes if row["budget_name"] == name
                     and row["policy"] == policy]
            axis.scatter([row["distance_m"] for row in group],
                         [row["coverage_fraction"] for row in group],
                         label=policy, s=40)
        axis.set(title=name, xlabel="Прямолинейный путь, м")
        axis.grid(alpha=.3)
    axes[0].set_ylabel("Доля известных клеток полного пула")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination / "limited-survey.png", dpi=150)
    plt.close(fig)
    return outcomes


if __name__ == "__main__":
    for row in run():
        print(row["budget_name"], row["policy"], row["seed"],
              row["frame_count"], round(row["distance_m"], 2),
              round(row["coverage_fraction"], 3))
