"""Сравнить отбор эталонов по различимости мест на независимом query."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.research.view_selection import select_pair_distinguishable, select_reference_views


def load_split(model: str, split: str) -> tuple[np.ndarray, list[str], list[str]]:
    """Проверить синхронность дескрипторов с внешней разметкой мест."""
    folder = ROOT / ".lab/features/house-sequences-v1" / model
    descriptors = np.load(folder / f"{split}.npy")
    ids = json.loads((folder / f"{split}.json").read_text())["ids"]
    labels = json.loads((ROOT / ".lab/datasets/house-sequences-v1/evaluation" /
                         f"{split}.json").read_text())["labels"]
    if ids != [row["id"] for row in labels] or len(descriptors) != len(ids):
        raise ValueError(f"Несовпадение ID: {model}/{split}")
    unit = descriptors / np.linalg.norm(descriptors, axis=1, keepdims=True)
    return unit, ids, [row["place"] for row in labels]


def evaluate(reference: np.ndarray, places: list[str], observations: np.ndarray,
             truth: list[str], chosen: list[int]) -> dict:
    """Оценить top-1 по max-cosine и риск путаницы каждой пары мест.

    Unknown не участвовал в выборе и не имеет эталонов; здесь измеряется
    только известное место, без произвольного порога отказа.
    """
    known = sorted(set(places))
    scores = observations @ reference[chosen].T
    labels = np.asarray(places)[chosen]
    place_scores = np.stack([scores[:, labels == place].max(axis=1)
                             if np.any(labels == place) else np.full(len(observations), -1.0)
                             for place in known], axis=1)
    predicted = np.asarray(known)[place_scores.argmax(axis=1)]
    actual = np.asarray(truth)
    recall = {place: float(np.mean(predicted[actual == place] == place))
              for place in known if np.any(actual == place)}
    unresolved = []
    for a in range(len(known)):
        for b in range(a + 1, len(known)):
            mask = (actual == known[a]) | (actual == known[b])
            pair_pred = np.where(place_scores[mask, a] >= place_scores[mask, b],
                                 known[a], known[b])
            error = float(np.mean(pair_pred != actual[mask]))
            if error > .1:
                unresolved.append({"places": [known[a], known[b]], "error": error})
    return {"macro_recall_known": float(np.mean(list(recall.values()))),
            "recall_by_place": recall, "unresolved_pairs_above_10pct": unresolved,
            "unknown_mean_top_cosine": float(place_scores[actual == "unknown"].max(axis=1).mean())
            if np.any(actual == "unknown") else None}


def run() -> list[dict]:
    """Зафиксировать выбор на reference/validation до загрузки query."""
    evidence = ROOT / "docs/lab_evidence/2026-12-06"
    rows = []
    for model in ("cosplace", "eigenplaces"):
        reference, ids, labels = load_split(model, "reference")
        validation, _, val_labels = load_split(model, "validation")
        pair_order = select_pair_distinguishable(reference, labels, validation,
                                                 val_labels, 48)
        facility_order = select_reference_views(reference, 48, "facility")
        frozen = []
        for budget in (12, 24, 48):
            choices = {"pair_margin": pair_order[:budget],
                       "facility": facility_order[:budget],
                       "uniform": select_reference_views(reference, budget, "uniform")}
            for seed in (0, 1, 2):
                choices[f"random_{seed}"] = select_reference_views(reference, budget,
                                                                   "random", seed=seed)
            for method, chosen in choices.items():
                frozen.append({"model": model, "budget": budget, "method": method,
                               "indices": chosen, "missing_places":
                               sorted(set(labels) - {labels[i] for i in chosen}), "validation":
                               evaluate(reference, labels, validation, val_labels, chosen)})
        (evidence / f"place-distinguishability-{model}-frozen.json").write_text(
            json.dumps(frozen, ensure_ascii=False, indent=2) + "\n")
        query, _, query_labels = load_split(model, "query")
        for row in frozen:
            chosen = row["indices"]
            row["query"] = evaluate(reference, labels, query, query_labels, chosen)
            row["reference_ids"] = [ids[i] for i in chosen]
            rows.append(row)
    (evidence / "place-distinguishability-c7.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    return rows


if __name__ == "__main__":
    results = run()
    for row in results:
        if row["method"] in ("pair_margin", "facility", "uniform"):
            print(row["model"], row["budget"], row["method"],
                  row["query"]["macro_recall_known"])
