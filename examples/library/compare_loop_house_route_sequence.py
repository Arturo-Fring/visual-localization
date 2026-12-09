"""Сравнить RGB, временной фильтр, физический граф и DTW на обратном youBot.

Используются сохранённые CosPlace-дескрипторы. GT-позы читаются только
после построения оценок; transition/неразмеченные кадры не считаются
ошибками известного места.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

from uirs.evaluation.place_retrieval import place_scores
from uirs.methods.sequence_inference import filter_sequence
from uirs.methods.subsequence_dtw import match_route


def load_descriptors(role: str) -> tuple[np.ndarray, list[str]]:
    """Сверить список RGB-ID с кэшем CosPlace без чтения оценочных меток."""
    root = ROOT / ".lab/features/loop-house-v1/cosplace"
    vectors = np.load(root / f"{role}.npy", allow_pickle=False)
    ids = json.loads((root / f"{role}.json").read_text())["ids"]
    sensor = json.loads((ROOT / ".lab/datasets/loop-house-v1" /
                         f"{role}.json").read_text())["frames"]
    if ids != [row["id"] for row in sensor]:
        raise ValueError(f"ID дескрипторов не совпадают с кадрами {role}")
    return vectors, ids


def evaluate(predictions: list[str], truth: list[str | None], nodes: list[str]) -> dict:
    """Считать точность только на заранее размеченных узловых кадрах."""
    if len(predictions) != len(truth):
        raise ValueError("Несогласованная длина прогноза и оценки")
    known = [i for i, label in enumerate(truth) if label in nodes]
    if not known:
        return {"known_count": 0, "top1": None}
    return {"known_count": len(known),
            "top1": float(np.mean([predictions[i] == truth[i] for i in known]))}


def run() -> dict:
    """Использовать одинаковые CosPlace scores для трёх причинных правил.

    Физический граф W0—C0—E0 отличается от полного графа временного
    фильтра. В обоих используются одинаковые параметры τ=0,07,
    rate=0,2 с⁻¹ и recovery=0,02. DTW отдельно сопоставляет уже
    увиденные пять кадров с прямой роботной RGB-последовательностью.
    """
    reference, reference_ids = load_descriptors("reference")
    route_forward, forward_ids = load_descriptors("route_forward")
    query, query_ids = load_descriptors("route_reverse")
    labels = json.loads((ROOT / ".lab/datasets/loop-house-v1/evaluation/reference.json").read_text())["labels"]
    if reference_ids != [row["id"] for row in labels]:
        raise ValueError("Разметка reference не согласована")
    nodes = ["W0", "C0", "E0"]
    selected = [i for i, row in enumerate(labels) if row["place"] in nodes]
    places, scores = place_scores(reference[selected], [labels[i]["place"] for i in selected], query)
    sensor = json.loads((ROOT / ".lab/datasets/loop-house-v1/route_reverse.json").read_text())["frames"]
    times = [float(row["stamp_s"]) for row in sensor]
    if query_ids != [row["id"] for row in sensor]:
        raise ValueError("Время и RGB-ID не согласованы")
    physical = np.zeros((3, 3))
    for first, second in (("W0", "C0"), ("C0", "E0")):
        i, j = places.index(first), places.index(second)
        physical[i, j] = physical[j, i] = 1.
    complete = np.ones((3, 3)) - np.eye(3)
    image = softmax(scores / .07, axis=1)
    temporal = filter_sequence(scores, times, complete)
    graph = filter_sequence(scores, times, physical)
    wrong_initial = np.zeros(3)
    wrong_initial[places.index("W0")] = 1.
    recovery = filter_sequence(scores, times, physical, initial=wrong_initial)
    estimates = {"image": image, "temporal_complete": temporal,
                 "physical_graph": graph, "physical_wrong_initial": recovery}
    forward_labels = json.loads((ROOT / ".lab/datasets/loop-house-v1/evaluation/route_forward.json").read_text())["labels"]
    query_labels = json.loads((ROOT / ".lab/datasets/loop-house-v1/evaluation/route_reverse.json").read_text())["labels"]
    if forward_ids != [row["id"] for row in forward_labels] or query_ids != [row["id"] for row in query_labels]:
        raise ValueError("Оценочные GT-ID не согласованы")
    truth = [row["place"] for row in query_labels]
    metrics = {}
    per_frame = {"id": query_ids, "stamp_s": times, "truth": truth}
    for name, posterior in estimates.items():
        predicted = [places[i] for i in posterior.argmax(axis=1)]
        metrics[name] = evaluate(predicted, truth, nodes)
        per_frame[name] = predicted
    dtw_pred = []
    dtw_direction = []
    for index in range(len(query)):
        matched = match_route(query[max(0, index - 4):index + 1], route_forward,
                              allow_reverse=True)
        dtw_pred.append(forward_labels[matched.reference_index]["place"])
        dtw_direction.append(matched.direction)
    metrics["dtw_route"] = evaluate(dtw_pred, truth, nodes)
    metrics["dtw_route"]["known_prediction_count"] = sum(
        dtw_pred[i] in nodes for i, place in enumerate(truth) if place in nodes)
    per_frame["dtw_route"] = dtw_pred
    per_frame["dtw_direction"] = dtw_direction
    first_known = next(i for i, label in enumerate(truth) if label in nodes)
    recovered = next((i for i in range(first_known, len(truth))
                      if truth[i] in nodes and per_frame["physical_wrong_initial"][i] == truth[i]), None)
    metrics["physical_wrong_initial"]["first_correct_known_frame"] = recovered
    output = {"protocol": "CosPlace RGB only; 3-route-node map; fixed existing HMM defaults; 5-frame causal DTW; GT after inference",
              "reference_id_count": len(selected), "route_template_frames": len(route_forward),
              "query_frames": len(query), "nodes": places,
              "metrics": metrics, "per_frame": per_frame,
              "posteriors": {name: values.tolist() for name, values in estimates.items()},
              "limitations": "One virtual reverse passage; RGB viewpoints differ; transition frames excluded from node accuracy; wrong initial is an artificial stress test."}
    destination = ROOT / "docs/lab_evidence/2026-12-09/loop-house-vpr"
    (destination / "route-sequence.json").write_text(json.dumps(output, ensure_ascii=False,
                                                                indent=2) + "\n")
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].imshow(graph.T, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis")
    axes[0].set(yticks=range(3), yticklabels=places, ylabel="Место",
                title="Вероятность физического HMM на обратном маршруте")
    known_truth = [places.index(label) if label in places else np.nan for label in truth]
    axes[1].plot(known_truth, ".", label="GT узел")
    for name in ("image", "temporal_complete", "physical_graph"):
        axes[1].plot([places.index(label) for label in per_frame[name]],
                     label=name, alpha=.7)
    axes[1].set(xlabel="Индекс RGB-кадра", ylabel="Место", yticks=range(3), yticklabels=places)
    axes[1].legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(destination / "route-sequence.png", dpi=150)
    plt.close(fig)
    return output


if __name__ == "__main__":
    result = run()
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
