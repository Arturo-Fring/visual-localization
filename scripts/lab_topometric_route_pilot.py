#!/usr/bin/env python3
"""Проверить локализацию внутри переходов на сохранённом Loop House development."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uirs.maps.topometric_route import TopometricRoute


def load_descriptors(features: Path, role: str) -> tuple[list[str], np.ndarray]:
    """Загрузить сохранённые CosPlace признаки без нового inference."""
    ids = json.loads((features / f"{role}.json").read_text())["ids"]
    data = np.load(features / f"{role}.npy", allow_pickle=False)
    if len(ids) != len(data):
        raise ValueError(f"ID и признаки {role} не согласованы")
    data = data / np.linalg.norm(data, axis=1, keepdims=True)
    return ids, data


def build_memory(features: Path, labels_path: Path, budget: int | None) -> TopometricRoute:
    """Создать маршрут по reference RGB и отдельным reference GT-позам.

    Здесь прямая W0→C0→E0 имеет y≈−3 м, x∈[−4,4] м, поэтому
    s=x+4 м. Это зафиксированная геометрия Loop House, не универсальная
    оценка позы из RGB. Query GT никогда не используется при построении.
    """
    ids, descriptors = load_descriptors(features, "route_forward")
    labels = {row["id"]: row for row in json.loads(labels_path.read_text())["labels"]}
    valid = [(identifier, float(labels[identifier]["xy_m"][0] + 4), descriptors[i])
             for i, identifier in enumerate(ids) if labels[identifier]["xy_m"] is not None]
    valid.sort(key=lambda row: row[1])
    if budget is not None:
        if budget < 2 or budget > len(valid):
            raise ValueError("Бюджет вне числа доступных reference кадров")
        valid = [valid[i] for i in np.linspace(0, len(valid) - 1, budget, dtype=int)]
    return TopometricRoute(("W0", "C0", "E0"), np.asarray([0., 4., 8.]),
                           tuple(row[0] for row in valid),
                           np.asarray([row[1] for row in valid]),
                           np.asarray([row[2] for row in valid]))


def run(features: Path, reference_labels: Path, query_labels: Path,
        output: Path, *, budgets: tuple[int, ...] = (16, 74)) -> dict:
    """Сохранить карту, прогнозы и отдельную оценку обратного прохода."""
    query_ids, query_descriptors = load_descriptors(features, "route_reverse")
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    for budget in budgets:
        memory = build_memory(features, reference_labels, budget)
        predictions = []
        for identifier, descriptor in zip(query_ids, query_descriptors):
            match = memory.match(descriptor)
            predictions.append({"id": identifier, "reference_id": match.reference_id,
                                "similarity": match.similarity,
                                "s_m": match.arc_length_m,
                                "edge": [match.from_node, match.to_node],
                                "edge_fraction": match.edge_fraction,
                                "nearest_node_s_m": memory.nearest_node_s(match.arc_length_m)})
        case_dir = output / f"budget-{budget}"
        case_dir.mkdir(exist_ok=True)
        np.savez_compressed(case_dir / "route-memory.npz",
                            node_ids=np.asarray(memory.node_ids), node_s_m=memory.node_s_m,
                            observation_ids=np.asarray(memory.observation_ids),
                            observation_s_m=memory.observation_s_m,
                            descriptors=memory.descriptors.astype(np.float32))
        (case_dir / "predictions.json").write_text(json.dumps(predictions, indent=2) + "\n")
        # Истинные query-координаты открываются только после готовых прогнозов.
        labels = {row["id"]: row for row in json.loads(query_labels.read_text())["labels"]}
        evaluated = []
        for prediction in predictions:
            truth = labels[prediction["id"]]["xy_m"]
            if truth is None:
                continue
            true_s = float(truth[0] + 4)
            evaluated.append({**prediction, "true_s_m": true_s,
                              "edge_error_m": abs(prediction["s_m"] - true_s),
                              "node_error_m": abs(prediction["nearest_node_s_m"] - true_s)})
        if not evaluated:
            raise ValueError("Нет независимых размеченных query кадров")
        (case_dir / "evaluation.json").write_text(json.dumps(evaluated, indent=2) + "\n")
        edge_error = np.asarray([row["edge_error_m"] for row in evaluated])
        node_error = np.asarray([row["node_error_m"] for row in evaluated])
        summary = {"budget": budget, "reference_count": len(memory.observation_ids),
                   "query_count": len(evaluated),
                   "edge_median_absolute_error_m": float(np.median(edge_error)),
                   "edge_p90_absolute_error_m": float(np.percentile(edge_error, 90)),
                   "node_median_absolute_error_m": float(np.median(node_error)),
                   "node_p90_absolute_error_m": float(np.percentile(node_error, 90)),
                   "mean_similarity": float(np.mean([row["similarity"] for row in evaluated]))}
        cases.append(summary)
        fig, axis = plt.subplots(figsize=(11, 4))
        axis.plot([row["true_s_m"] for row in evaluated], label="Истинное s (только оценка)")
        axis.plot([row["s_m"] for row in evaluated], label="Оценка на переходе")
        axis.plot([row["nearest_node_s_m"] for row in evaluated],
                  label="Тот же match, только узел", alpha=.7)
        axis.set(xlabel="Индекс query-кадра", ylabel="s от W0, м",
                 title=f"Обратный проход, {budget} reference наблюдений")
        axis.legend()
        fig.tight_layout()
        fig.savefig(case_dir / "trajectory.png", dpi=140)
        plt.close(fig)
    result = {"reference": "route_forward",
              "query": "route_reverse development, not closed test",
              "features": "saved CosPlace RGB descriptors",
              "reference_metric_source": "evaluation GT poses, map authoring only",
              "query_metric_source": "evaluation GT poses, metrics only",
              "inference": "single-frame cosine nearest reference, no temporal/graph filter",
              "cases": cases}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    """Запустить пилот на явных файлах данных и признаков."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("reference_labels", type=Path)
    parser.add_argument("query_labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.features, args.reference_labels,
                         args.query_labels, args.output), indent=2))


if __name__ == "__main__":
    main()
