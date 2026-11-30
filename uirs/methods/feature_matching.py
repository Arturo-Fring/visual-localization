"""Image-pair correspondence methods, separate from feature extraction."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np


def sift_ratio_mutual(first: tuple, second: tuple, *, ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Return matched N×2 pixel coordinates using Lowe ratio and mutual nearest.

    OpenCV descriptors are Euclidean; the reverse nearest-neighbour condition
    removes one-way associations. This is a heuristic filter, not geometric
    verification (RANSAC/PnP belong to a later stage).
    """
    import cv2

    if not 0 < ratio < 1:
        raise ValueError("Ratio must lie between zero and one")
    keys0, desc0 = first
    keys1, desc1 = second
    empty = np.empty((0, 2), dtype=float)
    if desc0 is None or desc1 is None or len(desc0) == 0 or len(desc1) < 2:
        return empty, empty.copy()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reverse = {match.queryIdx: match.trainIdx for match in matcher.match(desc1, desc0)}
    accepted = []
    for neighbors in matcher.knnMatch(desc0, desc1, k=2):
        if len(neighbors) == 2:
            best, second_best = neighbors
            if best.distance < ratio * second_best.distance and reverse.get(best.trainIdx) == best.queryIdx:
                accepted.append(best)
    return (np.asarray([keys0[m.queryIdx].pt for m in accepted], dtype=float).reshape(-1, 2),
            np.asarray([keys1[m.trainIdx].pt for m in accepted], dtype=float).reshape(-1, 2))


class SuperPointLightGlueMatcher:
    """Match two SuperPoint feature dictionaries using pinned LightGlue code."""

    def __init__(self, source: Path):
        if not (source / "lightglue").is_dir():
            raise ValueError("LightGlue source is missing")
        sys.path.insert(0, str(source))
        from lightglue import LightGlue
        self.model = LightGlue(features="superpoint", flash=False).eval()

    def match(self, first: dict, second: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return corresponding N×2 coordinates in the resized image pixels."""
        result = self.model({"image0": first, "image1": second})
        pairs = result["matches"][0].cpu().numpy()
        first_xy = first["keypoints"][0].cpu().numpy()
        second_xy = second["keypoints"][0].cpu().numpy()
        return first_xy[pairs[:, 0]], second_xy[pairs[:, 1]]
