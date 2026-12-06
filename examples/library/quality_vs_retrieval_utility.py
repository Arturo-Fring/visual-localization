"""Сопоставить простое качество reference-кадра с его вкладом в VPR."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def quality(path: Path) -> dict[str, float]:
    """Оценить яркость, контраст, резкость и число SIFT-точек без GT.

    Вариация лапласиана дана в квадрате уровней серого 0–255. Она
    реагирует не только на размытие, но и на фактуру/шум; SIFT count
    зависит от разрешения, поэтому сравниваются кадры одной камеры.
    """
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    return {"brightness": float(gray.mean()), "contrast": float(gray.std()),
            "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "sift_keypoints": float(len(cv2.SIFT_create().detect(gray, None)))}


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    """Вычислить Spearman через средние ранги; константа даёт None."""
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    def ranks(values: np.ndarray) -> np.ndarray:
        """Назначить одинаковым значениям средний ранг без SciPy."""
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        bounds = np.r_[0, np.flatnonzero(np.diff(sorted_values)) + 1, len(values)]
        result = np.empty(len(values), dtype=float)
        for start, end in zip(bounds[:-1], bounds[1:]):
            result[order[start:end]] = (start + end - 1) / 2
        return result

    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def run() -> dict:
    """Оценить вклад reference только после фиксации полного набора.

    Для каждого известного query кадра полезность эталона — 1, если
    он ближайший по cosine среди всех 143 и его метка верна. Это
    диагностическая величина; query не используется для отбора.
    """
    data = ROOT / ".lab/datasets/house-sequences-v1"
    reference = json.loads((data / "reference.json").read_text())["frames"]
    ref_labels = [row["place"] for row in json.loads(
        (data / "evaluation/reference.json").read_text())["labels"]]
    query_labels = [row["place"] for row in json.loads(
        (data / "evaluation/query.json").read_text())["labels"]]
    query_ids = [row["id"] for row in json.loads(
        (data / "evaluation/query.json").read_text())["labels"]]
    measures = [quality(Path(row["rgb"])) for row in reference]
    report = {"reference_count": len(reference), "query_count": len(query_labels),
              "quality": measures, "reference_ids": [row["id"] for row in reference],
              "models": {}}
    for model in ("cosplace", "eigenplaces"):
        folder = ROOT / ".lab/features/house-sequences-v1" / model
        ref = np.load(folder / "reference.npy")
        query = np.load(folder / "query.npy")
        if (json.loads((folder / "reference.json").read_text())["ids"]
                != report["reference_ids"] or
                json.loads((folder / "query.json").read_text())["ids"] != query_ids):
            raise ValueError("Несовпадение ID дескрипторов и разметки")
        ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
        query = query / np.linalg.norm(query, axis=1, keepdims=True)
        best = (query @ ref.T).argmax(axis=1)
        hits = np.zeros(len(ref), dtype=int)
        for index, chosen in enumerate(best):
            if query_labels[index] != "unknown" and ref_labels[chosen] == query_labels[index]:
                hits[chosen] += 1
        correlations = {}
        for key in measures[0]:
            values = np.asarray([row[key] for row in measures])
            correlations[key] = {
                "overall": rank_correlation(values, hits),
                "by_place": {place: rank_correlation(values[np.asarray(ref_labels) == place],
                                                     hits[np.asarray(ref_labels) == place])
                             for place in sorted(set(ref_labels))},
            }
        report["models"][model] = {"correct_top1_hits": hits.tolist(),
                                     "used_reference_count": int(np.count_nonzero(hits)),
                                     "total_correct_known_queries": int(hits.sum()),
                                     "spearman": correlations}
    output = ROOT / "docs/lab_evidence/2026-12-06/quality-vs-retrieval.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    result = run()
    for name, row in result["models"].items():
        print(name, row["used_reference_count"], row["total_correct_known_queries"],
              {key: value["overall"] for key, value in row["spearman"].items()})
