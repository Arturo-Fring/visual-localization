"""Сравнить покадровый VPR и причинный DTW на независимых маршрутах."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.methods.subsequence_dtw import match_route


def load(model: str, split: str) -> tuple[np.ndarray, list[dict], list[dict]]:
    """Сверить ID дескрипторов с сенсорными и оценочными файлами."""
    cache = ROOT / ".lab/features/house-sequences-v1" / model
    data = ROOT / ".lab/datasets/house-sequences-v1"
    descriptors = np.load(cache / f"{split}.npy")
    ids = json.loads((cache / f"{split}.json").read_text())["ids"]
    frames = json.loads((data / f"{split}.json").read_text())["frames"]
    labels = json.loads((data / "evaluation" / f"{split}.json").read_text())["labels"]
    if ids != [row["id"] for row in frames] or ids != [row["id"] for row in labels]:
        raise ValueError(f"Несогласованные ID {model}/{split}")
    descriptors = descriptors / np.linalg.norm(descriptors, axis=1, keepdims=True)
    return descriptors, frames, labels


def motion_tags(labels: list[dict], frames: list[dict]) -> list[str]:
    """Пометить остановку по одометрии и обратный ход по GT для оценки.

    Продольное смещение равно Δ(x,y)·(cos yaw, sin yaw) в мировой системе.
    Это направление корпуса, которое может отличаться от оптической оси.
    """
    tags = ["start"]
    for i in range(1, len(labels)):
        if frames[i]["odom_distance_m"] < .01:
            tags.append("stop")
        else:
            a, b = labels[i - 1], labels[i]
            forward = ((b["x"] - a["x"]) * np.cos(a["yaw"]) +
                       (b["y"] - a["y"]) * np.sin(a["yaw"]))
            tags.append("reverse" if forward < -.02 else "other")
    return tags


def metrics(predicted: list[str], truth: list[str], tags: list[str]) -> dict:
    """Измерить известные места и ошибки по режимам движения без отказа."""
    actual = np.asarray(truth)
    guessed = np.asarray(predicted)
    types = np.asarray(tags)
    known = actual != "unknown"
    places = sorted(set(actual[known]))
    def subset_accuracy(mask: np.ndarray) -> float | None:
        """Вернуть точность подмножества, если в нём есть кадры."""
        return float(np.mean(guessed[mask] == actual[mask])) if mask.any() else None
    return {"known_accuracy": subset_accuracy(known),
            "known_macro_accuracy": float(np.mean([
                np.mean(guessed[actual == place] == place) for place in places])),
            "stop_known_accuracy": subset_accuracy(known & (types == "stop")),
            "reverse_known_accuracy": subset_accuracy(known & (types == "reverse")),
            "unknown_predicted_known": int(np.sum(~known)),
            "known_count": int(known.sum()), "stop_count": int(np.sum(types == "stop")),
            "reverse_count": int(np.sum(types == "reverse"))}


def run() -> list[dict]:
    """Зафиксировать окна и режимы до оценки validation/query."""
    configs = [(1, False), (4, False), (4, True), (8, False), (8, True)]
    evidence = ROOT / "docs/lab_evidence/2026-12-07"
    rows = []
    for model in ("cosplace", "eigenplaces"):
        reference, _, ref_labels = load(model, "reference")
        ref_places = np.asarray([row["place"] for row in ref_labels])
        for split in ("validation", "query"):
            query, frames, labels = load(model, split)
            truth = [row["place"] for row in labels]
            tags = motion_tags(labels, frames)
            for window, reverse in configs:
                predicted, endpoints, directions, costs = [], [], [], []
                started = perf_counter()
                for t in range(window - 1, len(query)):
                    result = match_route(query[t - window + 1:t + 1], reference,
                                         allow_reverse=reverse)
                    predicted.append(ref_places[result.reference_index])
                    endpoints.append(result.reference_index)
                    directions.append(result.direction)
                    costs.append(result.cost)
                seconds = perf_counter() - started
                row = {"model": model, "split": split, "window": window,
                       "allow_reverse": reverse, "skip_penalty": .05,
                       "latency_history_frames": window - 1,
                       "mean_search_seconds_per_frame": seconds / len(predicted),
                       "reference_endpoints": endpoints, "directions": directions,
                       "costs": costs, "predicted": predicted,
                       "truth": truth[window - 1:], "motion_tags": tags[window - 1:],
                       **metrics(predicted, truth[window - 1:], tags[window - 1:])}
                if window > 1:
                    direct = [ref_places[int(np.argmax(query[t] @ reference.T))]
                              for t in range(window - 1, len(query))]
                    row["same_frames_single_accuracy"] = metrics(
                        direct, truth[window - 1:], tags[window - 1:])["known_accuracy"]
                rows.append(row)
    (evidence / "causal-dtw-c2.json").write_text(json.dumps(rows, ensure_ascii=False,
                                                       indent=2) + "\n")
    return rows


if __name__ == "__main__":
    for row in run():
        print(row["model"], row["split"], row["window"], row["allow_reverse"],
              round(row["known_accuracy"], 3), row.get("same_frames_single_accuracy"))
