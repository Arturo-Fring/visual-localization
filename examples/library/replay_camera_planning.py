"""Скрытый replay выбора следующей камеры на 32 сохранённых RGB-D видах.

Запуск: MPLCONFIGDIR=/tmp/mpl-uirs .lab/envs/cpu-geometry/bin/python examples/library/replay_camera_planning.py
Позы кандидатов взяты из симулятора и являются оракульным map-authoring
режимом. Их RGB/depth открываются только после выбора соответствующего ID.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.research.resources import require_memory_headroom

if __name__ == "__main__":
    try:
        require_memory_headroom()
    except RuntimeError as error:
        raise SystemExit(str(error)) from error

import hashlib
from time import perf_counter
import resource
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from uirs.research.rgbd import backproject_pixels
from uirs.research.view_planning import CandidatePose, replay_plan, surface_cells


def load_candidate_poses(capture: Path, ids: list[str]) -> dict[str, CandidatePose]:
    """Открыть только имена и GT-позы, не потенциальные RGB/depth кадры."""
    return {view_id: CandidatePose(view_id, np.asarray(json.loads(
        (capture / "evaluation" / f"{view_id}.json").read_text())["T_world_optical"], dtype=float))
            for view_id in ids}


def reveal_depth_points(capture: Path, row: dict, K: np.ndarray,
                        pose: CandidatePose, stride: int = 8) -> np.ndarray:
    """После выбора раскрыть глубину с SHA и вернуть N×3 точки мира в метрах."""
    path = capture / row["depth"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]["depth_m.npy"]:
        raise ValueError(f"Depth SHA mismatch for {row['id']}")
    depth = np.load(path)
    height, width = depth.shape
    y, x = np.mgrid[0:height:stride, 0:width:stride]
    points, _ = backproject_pixels(np.column_stack((x.ravel(), y.ravel())), depth, K)
    return points @ pose.T_world_optical[:3, :3].T + pose.T_world_optical[:3, 3]


def run(output: Path) -> dict:
    """Заморозить политики до открытия полного пула и оценить покрытие."""
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    rows = json.loads((capture / "observations.json").read_text())
    row_by_id = {row["id"]: row for row in rows}
    calibration = json.loads((capture / "camera.json").read_text())
    K = np.asarray(calibration["K"], dtype=float).reshape(3, 3)
    poses = load_candidate_poses(capture, list(row_by_id))
    thumbnail_K = K.copy()
    thumbnail_K[:2] /= 4
    initial = ["grid_h0_r0_c0", "grid_h1_r0_c0"]
    output.mkdir(parents=True, exist_ok=True)
    policies = (("uniform", 0), *[("random", seed) for seed in range(5)],
                *[("poisson", seed) for seed in range(5)], ("nbv", 0), ("fisher", 0))
    runs = {}
    elapsed = {}
    for policy, seed in policies:
        run_id = f"{policy}-s{seed}"
        opened = []

        def reveal(view_id: str) -> np.ndarray:
            """Протоколировать чтение глубины только принятого вида."""
            opened.append(view_id)
            return reveal_depth_points(capture, row_by_id[view_id], K, poses[view_id])

        started = perf_counter()
        rows_run = replay_plan(poses, initial, 8, reveal, thumbnail_K, 100, 75,
                               policy, voxel_m=.15, seed=seed, poisson_radius_m=.6)
        elapsed[run_id] = perf_counter() - started
        if opened != [row["view_id"] for row in rows_run]:
            raise AssertionError("Hidden replay contract violated")
        runs[run_id] = rows_run
    # Полный пул становится доступен только после фиксации всех решений.
    frozen_path = output / "policy-runs-before-denominator.json"
    frozen_path.write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n")
    universe = set()
    for view_id, pose in poses.items():
        universe.update(surface_cells(reveal_depth_points(capture, row_by_id[view_id], K, pose), .15))
    summaries = []
    for run_id, rows_run in runs.items():
        policy, seed = run_id.rsplit("-s", 1)
        summaries.append({
            "policy": policy, "seed": int(seed), "budget": len(rows_run), "initial_ids": initial,
            "covered_cells": rows_run[-1]["covered_surface_cells"],
            "full_pool_cells": len(universe),
            "coverage_fraction": rows_run[-1]["covered_surface_cells"] / len(universe),
            "travel_distance_m": sum(row["travel_distance_m"] for row in rows_run),
            "cpu_seconds": elapsed[run_id],
            "selected_ids": [row["view_id"] for row in rows_run],
        })
    report = {"mode": "oracle_candidate_poses_hidden_depth", "voxel_m": .15,
              "depth_stride": 8, "candidate_count": len(poses),
              "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "summaries": summaries,
              "limitations": ["Позы кандидатов доступны политике только в оракульном режиме.",
                              "NBV оценивает неизвестные пиксели известной карты, а не истинный ожидаемый выигрыш.",
                              "Fisher оценивает перенос по уже видимым точкам, а не различимость мест."]}
    (output / "replay-results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for policy in ("uniform", "random", "poisson", "nbv", "fisher"):
        curves = np.array([[row["covered_surface_cells"] / len(universe) for row in run]
                           for name, run in runs.items() if name.startswith(policy + "-s")])
        axes[0].plot(range(1, 9), curves.mean(axis=0), marker="o", label=policy)
        if len(curves) > 1:
            axes[0].fill_between(range(1, 9), curves.min(axis=0), curves.max(axis=0), alpha=.12)
        group = [item for item in summaries if item["policy"] == policy]
        axes[1].scatter([item["travel_distance_m"] for item in group],
                        [item["coverage_fraction"] for item in group],
                        label=policy, s=45)
    axes[0].set(xlabel="Число открытых кадров", ylabel="Доля клеток полного пула")
    axes[1].set(xlabel="Пройденная длина между позами, м", ylabel="Доля клеток полного пула")
    for axis in axes:
        axis.grid(alpha=.3)
        axis.legend(fontsize=8)
    figure.suptitle("Скрытый replay: 32 дискретные позы, бюджет 8 видов")
    figure.tight_layout()
    figure.savefig(output / "coverage-vs-budget.png", dpi=140)
    plt.close(figure)
    figure, axes = plt.subplots(1, 5, figsize=(15, 3), sharex=True, sharey=True)
    all_xy = np.array([pose.center_world[:2] for pose in poses.values()])
    for axis, policy in zip(axes, ("uniform", "random", "poisson", "nbv", "fisher")):
        chosen = runs[f"{policy}-s0"]
        positions = np.array([poses[row["view_id"]].center_world[:2] for row in chosen])
        forward = np.array([poses[row["view_id"]].T_world_optical[:2, 2] for row in chosen])
        axis.scatter(all_xy[:, 0], all_xy[:, 1], s=10, color="lightgray")
        axis.plot(positions[:, 0], positions[:, 1], "-o", markersize=3)
        axis.quiver(positions[:, 0], positions[:, 1], forward[:, 0], forward[:, 1],
                   angles="xy", scale_units="xy", scale=3, color="tab:red")
        axis.set_title(policy)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=.2)
    figure.suptitle("Снятые и неснятые позы, направления камеры; seed=0")
    figure.tight_layout()
    figure.savefig(output / "selected-camera-poses.png", dpi=140)
    plt.close(figure)
    return report


if __name__ == "__main__":
    print(json.dumps(run(ROOT / "docs/lab_evidence/2026-12-04/view-planning"),
                     ensure_ascii=False, indent=2))
