"""Сравнить Pair Margin и контрольные отборы на новом Loop House development.

Два направления используют противоположные половины одного маршрута для
выбора и оценки. Это диагностический контроль утечки внутри development,
а не независимый test-сессия.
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

from uirs.research.view_selection import (select_pair_distinguishable,
                                          select_place_balanced_views)


def load(model: str, role: str) -> tuple[np.ndarray, list[str], list[str]]:
    """Сверить сохранённые RGB-only дескрипторы с отдельной GT-разметкой."""
    root = ROOT / ".lab/features/loop-house-v1" / model
    descriptors = np.load(root / f"{role}.npy")
    ids = json.loads((root / f"{role}.json").read_text())["ids"]
    truth = json.loads((ROOT / ".lab/datasets/loop-house-v1/evaluation" /
                        f"{role}.json").read_text())["labels"]
    if ids != [row["id"] for row in truth]:
        raise ValueError(f"Несогласованные ID {model}/{role}")
    return descriptors, ids, [row["place"] for row in truth]


def accuracy(reference: np.ndarray, labels: list[str], query: np.ndarray,
             truth: list[str], chosen: list[int]) -> dict:
    """Top-1 по max-cosine; отдельно усреднить recall каждого места."""
    similarity = query @ reference[chosen].T
    predicted = np.asarray(labels)[np.asarray(chosen)[similarity.argmax(axis=1)]]
    actual = np.asarray(truth)
    recalls = {place: float(np.mean(predicted[actual == place] == place))
               for place in sorted(set(truth))}
    return {"top1": float(np.mean(predicted == actual)),
            "macro_recall": float(np.mean(list(recalls.values()))),
            "by_place": recalls, "predicted": predicted.tolist()}


def run() -> list[dict]:
    """Выбрать ID по reference и одной половине development; другую оценить."""
    rows = []
    for model in ("eigenplaces", "cosplace"):
        ref_all, ref_ids, ref_all_labels = load(model, "reference")
        ref_mask = np.asarray(ref_all_labels) != "transition"
        ref = ref_all[ref_mask]
        ids = np.asarray(ref_ids)[ref_mask]
        ref_labels = np.asarray(ref_all_labels)[ref_mask].tolist()
        development, dev_ids, dev_labels = load(model, "development")
        for train_side in ("first", "second"):
            midpoint = len(development) // 2
            train_range = range(0, midpoint) if train_side == "first" else range(midpoint, len(development))
            eval_range = range(midpoint, len(development)) if train_side == "first" else range(0, midpoint)
            train_idx = [i for i in train_range if dev_labels[i] != "transition"]
            eval_idx = [i for i in eval_range if dev_labels[i] != "transition"]
            train_labels = [dev_labels[i] for i in train_idx]
            eval_labels = [dev_labels[i] for i in eval_idx]
            pair_order = select_pair_distinguishable(ref, ref_labels,
                development[train_idx], train_labels, len(ref))
            for budget in (10, 14, 20, len(ref)):
                choices = {"full": list(range(len(ref)))} if budget == len(ref) else {
                    "pair_margin": pair_order[:budget],
                    "uniform": select_place_balanced_views(ref, ref_labels, budget, "uniform"),
                    "visual_diversity": select_place_balanced_views(ref, ref_labels, budget,
                                                                   "visual_diversity"),
                    "facility": select_place_balanced_views(ref, ref_labels, budget, "facility")}
                if budget != len(ref):
                    for seed in range(5):
                        choices[f"random_{seed}"] = select_place_balanced_views(
                            ref, ref_labels, budget, "random", seed=seed)
                for method, chosen in choices.items():
                    metrics = accuracy(ref, ref_labels, development[eval_idx],
                                       eval_labels, chosen)
                    rows.append({"model": model, "train_half": train_side,
                                 "eval_half": "second" if train_side == "first" else "first",
                                 "budget": budget, "method": method,
                                 "selected_reference_ids": ids[chosen].tolist(),
                                 "evaluated_development_ids": [dev_ids[i] for i in eval_idx],
                                 **metrics})
    destination = ROOT / "docs/lab_evidence/2026-12-07/loop-house-capture"
    (destination / "keyviews-development.json").write_text(json.dumps(rows, ensure_ascii=False,
                                                                indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for axis, model in zip(axes, ("eigenplaces", "cosplace")):
        for method in ("pair_margin", "uniform", "visual_diversity", "facility", "random"):
            values = [row for row in rows if row["model"] == model and
                      (row["method"] == method or method == "random" and
                       row["method"].startswith("random_"))]
            points = [(budget, float(np.mean([row["top1"] for row in values
                                             if row["budget"] == budget])))
                      for budget in (10, 14, 20)]
            axis.plot(*zip(*points), marker="o", label=method)
        axis.set(title=model, xlabel="Число reference-кадров", ylim=(0, 1.02))
        axis.grid(alpha=.3)
    axes[0].set_ylabel("Top-1 известных мест, среднее двух половин")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(destination / "keyviews-development.png", dpi=150)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    all_results = run()
    for model in ("eigenplaces", "cosplace"):
        results = [row for row in all_results if row["model"] == model]
        print(model, {method: round(float(np.mean([row["top1"] for row in results
            if row["budget"] == 14 and row["method"] == method])), 3)
            for method in ("pair_margin", "uniform", "visual_diversity", "facility")})
