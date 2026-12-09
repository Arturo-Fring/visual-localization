"""Сравнить отдельные виды, средние и направленные прототипы Loop House."""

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

from uirs.evaluation.place_retrieval import place_scores, retrieval_report
from uirs.maps.directed_places import directional_prototypes, directed_transition_groups


def load(model: str, role: str) -> tuple[np.ndarray, list[str], list[str]]:
    """Загрузить RGB-дескрипторы и отдельные оценочные метки по ID."""
    directory = ROOT / ".lab/features/loop-house-v1" / model
    vectors = np.load(directory / f"{role}.npy", allow_pickle=False)
    ids = json.loads((directory / f"{role}.json").read_text())["ids"]
    labels = json.loads((ROOT / ".lab/datasets/loop-house-v1/evaluation" /
                         f"{role}.json").read_text())["labels"]
    if ids != [row["id"] for row in labels]:
        raise ValueError(f"ID не согласованы: {model}/{role}")
    return vectors, ids, [row["place"] for row in labels]


def run() -> dict:
    """Оценить три карты одинаковых мест без изменения RGB модели."""
    plan = json.loads((ROOT / "configs/scenarios/loop-house-camera-reference.json").read_text())
    yaw_by_id = {row["id"]: row["pose"][5] for row in plan["views"]}
    transitions = directed_transition_groups(plan["views"])
    results = []
    for model in ("cosplace", "eigenplaces", "mixvpr", "boq"):
        reference, ids, labels = load(model, "reference")
        known = [i for i, label in enumerate(labels) if label != "transition"]
        ref = reference[known]
        ref_labels = [labels[i] for i in known]
        yaws = [yaw_by_id[ids[i]] for i in known]
        maps = {"individual_views": (ref, ref_labels)}
        for name, bins in (("place_mean", 1), ("directed_prototypes", 4)):
            vectors, places, _ = directional_prototypes(ref, ref_labels, yaws, bins)
            maps[name] = vectors, places
        roles = ("development", "development_reverse", "development_cross") \
            if model == "cosplace" else ("development",)
        for role in roles:
            query, query_ids, query_labels = load(model, role)
            indices = [i for i, label in enumerate(query_labels) if label != "transition"]
            for name, (map_vectors, map_labels) in maps.items():
                places, scores = place_scores(map_vectors, map_labels, query[indices])
                report = retrieval_report(places, scores,
                                          [query_labels[i] for i in indices],
                                          [query_ids[i] for i in indices])
                results.append({"model": model, "development_role": role, "map": name,
                                "stored_vectors": len(map_vectors),
                                "known_queries": report["known_count"],
                                "topk": report["topk"]})
    output = {"protocol": "Same RGB descriptors/reference, three non-tuned representations; query yaw and GT unavailable to scorer",
              "reference_transition_groups": transitions,
              "results": results}
    directory = ROOT / "docs/lab_evidence/2026-12-09/loop-house-vpr"
    (directory / "directed-prototypes.json").write_text(json.dumps(output, ensure_ascii=False,
                                                                    indent=2) + "\n")
    labels = ["individual_views", "place_mean", "directed_prototypes"]
    fig, axis = plt.subplots(figsize=(8, 4))
    for model in ("cosplace", "eigenplaces", "mixvpr", "boq"):
        subset = [row for row in results if row["model"] == model and
                  row["development_role"] == "development"]
        axis.plot(labels, [next(row["topk"]["1"] for row in subset if row["map"] == name)
                           for name in labels], marker="o", label=model)
    axis.set(ylabel="Top-1 / 20 известных запросов", ylim=(0, 1),
             title="Представления места при тех же reference кадрах")
    axis.grid(alpha=.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(directory / "directed-prototypes.png", dpi=150)
    plt.close(fig)
    return output


if __name__ == "__main__":
    for row in run()["results"]:
        print(row["model"], row["development_role"], row["map"],
              row["stored_vectors"], row["topk"]["1"])
