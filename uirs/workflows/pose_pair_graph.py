"""Построение RGB-графа относительных поз из заданного списка пар.

Сценарий не читает depth/GT. Пары задают план сравнения наблюдений и не
означают физической проходимости. Матрицы T_second_first имеют неизвестный
масштаб переноса, поэтому подходят для согласования вращений, но не PGO.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import cv2
import numpy as np

from uirs.datasets.rgb_images import RgbObservation
from uirs.methods.feature_matching import sift_ratio_mutual
from uirs.methods.poselib_pose import estimate_relative_pose


def build_pose_pair_graph(
    rows: list[dict[str, Any]], camera: dict[str, Any],
    pairs: list[list[str]], *,
    matcher: Callable = sift_ratio_mutual,
    estimator: Callable = estimate_relative_pose,
) -> dict[str, Any]:
    """Вернуть граф по RGB-кадрам с SHA256, K и парам ID наблюдений.

    `matcher` возвращает два массива N×2 пикселей. `estimator` получает
    эти массивы, K размера 3×3 в пикселях и размер кадра; возвращает
    относительную позу с явно неизвестным масштабом переноса.
    """
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("RGB observation IDs must be unique")
    images = {row["id"]: RgbObservation.from_mapping(row) for row in rows}
    k = np.asarray(camera["K"], dtype=float).reshape(3, 3)
    sift = cv2.SIFT_create(nfeatures=4096)
    features = {}
    for ident, observation in images.items():
        gray = cv2.cvtColor(observation.load(), cv2.COLOR_RGB2GRAY)
        features[ident] = sift.detectAndCompute(gray, None)
    edges = []
    for first, second in pairs:
        if first not in images or second not in images or first == second:
            raise ValueError("Pair references unknown or repeated image")
        points0, points1 = matcher(features[first], features[second])
        if len(points0) < 8:
            edges.append({"source": first, "target": second,
                          "status": "insufficient_matches", "matches": len(points0)})
            continue
        result = estimator(points0, points1, k, camera["width"], camera["height"])
        if result.get("status") == "estimated" and result.get("translation_scale") != "unknown":
            raise ValueError("RGB-only relative pose must declare unknown translation scale")
        edges.append({"source": first, "target": second,
                      "matches": len(points0), **result})
    return {
        "schema_version": 1,
        "nodes": [{"id": row["id"], "rgb": row["rgb"]} for row in rows],
        "edges": edges,
        "method": "SIFT ratio+mutual → PoseLib calibrated relative pose",
        "rgb_only": True,
        "translation_scale": "unknown for each edge",
        "physical_traversability": "not inferred",
    }
