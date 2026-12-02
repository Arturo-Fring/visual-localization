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
    pair_matcher: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    feature_extractor: Callable[[np.ndarray], Any] | None = None,
    matcher_name: str | None = None,
    estimator_name: str | None = None,
    resize: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Вернуть граф по RGB-кадрам с SHA256, K и парам ID наблюдений.

    `matcher` получает заранее извлечённые признаки. Без `feature_extractor`
    используется SIFT. `pair_matcher`
    получает RGB-кадры и подходит для LoFTR и иных прямых методов.
    Оба возвращают два массива N×2 пикселей. `estimator` получает
    эти массивы, K размера 3×3 в пикселях и размер кадра; возвращает
    относительную позу с явно неизвестным масштабом переноса.
    """
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("RGB observation IDs must be unique")
    images = {row["id"]: RgbObservation.from_mapping(row) for row in rows}
    original_size = (int(camera["width"]), int(camera["height"]))
    if pair_matcher is not None and feature_extractor is not None:
        raise ValueError("Choose pair_matcher or feature_extractor")
    if (pair_matcher is not None or feature_extractor is not None
            or matcher is not sift_ratio_mutual) and not matcher_name:
        raise ValueError("Custom matching requires matcher_name metadata")
    if estimator is not estimate_relative_pose and not estimator_name:
        raise ValueError("Custom estimator requires estimator_name metadata")
    target_size = resize or original_size
    if min(*original_size, *target_size) <= 0:
        raise ValueError("Camera dimensions must be positive")
    k = np.asarray(camera["K"], dtype=float).reshape(3, 3).copy()
    # При изменении размера координаты точек и строки K масштабируются одинаково.
    k[0] *= target_size[0] / original_size[0]
    k[1] *= target_size[1] / original_size[1]
    loaded = {}
    for ident, observation in images.items():
        image = observation.load()
        if (image.shape[1], image.shape[0]) != original_size:
            raise ValueError("Camera dimensions disagree with RGB image: " + ident)
        loaded[ident] = (cv2.resize(image, target_size) if resize else image)
    if pair_matcher is None:
        if feature_extractor is None:
            sift = cv2.SIFT_create(nfeatures=4096)
            feature_extractor = lambda image: sift.detectAndCompute(
                cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
        features = {ident: feature_extractor(image) for ident, image in loaded.items()}
    edges = []
    for first, second in pairs:
        if first not in images or second not in images or first == second:
            raise ValueError("Pair references unknown or repeated image")
        if pair_matcher is None:
            points0, points1 = matcher(features[first], features[second])
        else:
            points0, points1 = pair_matcher(loaded[first], loaded[second])
        if len(points0) < 8:
            edges.append({"source": first, "target": second,
                          "status": "insufficient_matches", "matches": len(points0)})
            continue
        result = estimator(points0, points1, k, *target_size)
        if result.get("status") == "estimated" and result.get("translation_scale") != "unknown":
            raise ValueError("RGB-only relative pose must declare unknown translation scale")
        edges.append({"source": first, "target": second,
                      "matches": len(points0), **result})
    return {
        "schema_version": 1,
        "nodes": [{"id": row["id"], "rgb": row["rgb"]} for row in rows],
        "edges": edges,
        "method": f"{matcher_name or 'SIFT ratio+mutual'} → {estimator_name or 'PoseLib calibrated relative pose'}",
        "image_size": list(target_size),
        "rgb_only": True,
        "translation_scale": "unknown for each edge",
        "physical_traversability": "not inferred",
    }
