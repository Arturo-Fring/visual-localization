"""Диагностировать ошибки Loop House VPR на открытой development-сессии.

Пример: PYTHONPATH=. .lab/envs/cpu-geometry/bin/python \
  examples/library/diagnose_loop_house_vpr.py --model cosplace
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import atan2, cos, sin
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uirs.evaluation.place_retrieval import place_scores, retrieval_report


def load(role: str, model: str) -> tuple[np.ndarray, list[str], list[str]]:
    """Сопоставить дескрипторы с метками только в модуле оценки."""
    root = ROOT / ".lab/features/loop-house-v1" / model
    vectors = np.load(root / f"{role}.npy", allow_pickle=False)
    ids = json.loads((root / f"{role}.json").read_text())["ids"]
    labels = json.loads((ROOT / ".lab/datasets/loop-house-v1/evaluation" /
                         f"{role}.json").read_text())["labels"]
    if ids != [row["id"] for row in labels]:
        raise ValueError(f"ID дескрипторов и оценки не совпадают: {role}")
    return vectors, ids, [row["place"] for row in labels]


def yaw_difference(a: float, b: float) -> float:
    """Кратчайший модуль разности двух азимутов камеры, радианы [0, π]."""
    return abs(atan2(sin(a - b), cos(a - b)))


def reference_leave_one_out(vectors: np.ndarray, ids: list[str],
                            labels: list[str], hashes: dict[str, str]) -> dict:
    """Оценить эталонный кадр без него самого и побайтовых дубликатов.

    Результат диагностирует неоднозначность внутри reference; совпадающие
    маршрут и освещение делают его заведомо более лёгким, чем development.
    """
    known = [i for i, place in enumerate(labels) if place != "transition"]
    records = []
    for query_index in known:
        others = [i for i in known if hashes[ids[i]] != hashes[ids[query_index]]]
        places, scores = place_scores(vectors[others], [labels[i] for i in others],
                                      vectors[query_index:query_index + 1])
        order = np.argsort(-scores[0])
        records.append({"id": ids[query_index], "truth": labels[query_index],
                        "ranked": [places[i] for i in order]})
    return {"count": len(records),
            "topk": {str(k): float(np.mean([row["truth"] in row["ranked"][:k]
                                              for row in records])) for k in (1, 3, 5)},
            "errors": [row for row in records if row["ranked"][0] != row["truth"]]}


def run(model: str, role: str = "development") -> dict:
    """Сохранить покадровую диагностику и матрицы сходства без test/calibration."""
    if role not in {"development", "development_reverse", "development_cross"}:
        raise ValueError("Разрешены только открытые development сессии")
    ref, ref_ids, ref_labels = load("reference", model)
    dev, dev_ids, dev_labels = load(role, model)
    known_ref = [i for i, label in enumerate(ref_labels) if label != "transition"]
    known_dev = [i for i, label in enumerate(dev_labels) if label != "transition"]
    selected_ref = ref[known_ref]
    selected_labels = [ref_labels[i] for i in known_ref]
    places, scores = place_scores(selected_ref, selected_labels, dev[known_dev])
    report = retrieval_report(places, scores, [dev_labels[i] for i in known_dev],
                              [dev_ids[i] for i in known_dev])
    plan_ref = json.loads((ROOT / "configs/scenarios/loop-house-camera-reference.json").read_text())
    plan_dev = json.loads((ROOT / "configs/scenarios" / f"loop-house-camera-{role}.json").read_text())
    ref_views = {row["id"]: row for row in plan_ref["views"]}
    dev_views = {row["id"]: row for row in plan_dev["views"]}
    audit = json.loads((ROOT / "docs/lab_evidence/2026-12-07/loop-house-capture/audit.json").read_text())
    ref_hashes = {row["id"]: row["rgb_sha256"] for row in audit["reference"]["views"]}
    if role != "development":
        audit = json.loads((ROOT / "docs/lab_evidence/2026-12-09/loop-house-vpr" /
                            "development-extensions-audit.json").read_text())
    dev_quality = {row["id"]: row for row in audit[role]["views"]}
    per_place: dict[str, list[float]] = defaultdict(list)
    for i in known_ref:
        per_place[ref_labels[i]].append(float(ref_views[ref_ids[i]]["pose"][5]))
    for row in report["queries"]:
        view = dev_views[row["id"]]
        yaw = float(view["pose"][5])
        row["camera_yaw_rad"] = yaw
        row["rgb_std"] = float(dev_quality[row["id"]]["rgb_std"])
        row["best_same_place_yaw_difference_rad"] = min(
            (yaw_difference(yaw, angle) for angle in per_place.get(row["truth"], [])),
            default=None)
        row["edge"] = view["route_edge"]
    similarity = dev[known_dev] @ selected_ref.T
    report.update({"model": model, "development_role": role,
                   "reference_count": len(known_ref),
                   "development_known_count": len(known_dev),
                   "reference_per_place": dict(Counter(selected_labels)),
                   "reference_yaws_rad": dict(per_place),
                   "reference_ids": [ref_ids[i] for i in known_ref],
                   "development_ids": [dev_ids[i] for i in known_dev],
                   "place_scores": scores.tolist(),
                   "image_similarity": similarity.tolist(),
                   "reference_lighting": plan_ref["lighting"],
                   "development_lighting": plan_dev["lighting"],
                   "reference_leave_one_out": reference_leave_one_out(
                       ref, ref_ids, ref_labels, ref_hashes)})
    output = ROOT / "docs/lab_evidence/2026-12-09/loop-house-vpr"
    output.mkdir(parents=True, exist_ok=True)
    stem = model if role == "development" else f"{model}-{role}"
    (output / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(report["confusion"], cmap="Blues")
    axes[0].set(title="Ошибки: истина → ответ", xticks=range(len(report["labels"])),
                yticks=range(len(report["labels"])))
    axes[0].set_xticklabels(report["labels"], rotation=90, fontsize=7)
    axes[0].set_yticklabels(report["labels"], fontsize=7)
    axes[1].imshow(scores, aspect="auto", cmap="viridis", vmin=-1, vmax=1)
    axes[1].set(title="Cosine: development × место", xlabel="Место",
                ylabel="Запрос", xticks=range(len(places)))
    axes[1].set_xticklabels(places, rotation=90, fontsize=7)
    axes[2].imshow(similarity, aspect="auto", cmap="viridis", vmin=-1, vmax=1)
    axes[2].set(title="Cosine: development × reference", xlabel="Эталон",
                ylabel="Запрос")
    fig.suptitle(model)
    fig.tight_layout()
    fig.savefig(output / f"{stem}.png", dpi=150)
    plt.close(fig)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--role", default="development",
                        choices=["development", "development_reverse", "development_cross"])
    args = parser.parse_args()
    result = run(args.model, args.role)
    print(json.dumps({"model": args.model, "role": args.role, "topk": result["topk"],
                      "competitors": result["competitors"][:5]}, ensure_ascii=False))
