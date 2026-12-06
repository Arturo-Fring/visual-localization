"""Извлечь R2D2-признаки двух RGB и проверить соответствия на CPU.

Пример: PYTHONPATH=. OMP_NUM_THREADS=2 .lab/envs/mixvpr-cpu/bin/python \
  examples/library/r2d2_pair_cpu.py first.png second.png --output /tmp/r2d2-pair
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from uirs.models.r2d2_local import R2D2Local, R2D2Output


def ratio_matches(first: np.ndarray, second: np.ndarray, ratio: float = .8) -> np.ndarray:
    """Вернуть M×2 индексы дескрипторов после теста Лоу, без геометрии."""
    if len(first) < 1 or len(second) < 2:
        return np.empty((0, 2), dtype=int)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        first.astype(np.float32), second.astype(np.float32), k=2)
    return np.asarray([[a.queryIdx, a.trainIdx] for a, b in pairs
                       if a.distance < ratio * b.distance], dtype=int).reshape(-1, 2)


def fundamental_inliers(xy_a: np.ndarray, xy_b: np.ndarray,
                        matches: np.ndarray) -> np.ndarray:
    """Проверить эпиполярную геометрию в пикселях при пороге 1,5 px.

    F оценивается без калибровки, поэтому метрика не доказывает
    правильность относительной метрической позы или масштаб сцены.
    """
    if len(matches) < 8:
        return np.zeros(len(matches), dtype=bool)
    _, mask = cv2.findFundamentalMat(xy_a[matches[:, 0]], xy_b[matches[:, 1]],
                                    cv2.FM_RANSAC, 1.5, .99, 2000)
    return np.zeros(len(matches), dtype=bool) if mask is None else mask.ravel().astype(bool)


def run(first_path: Path, second_path: Path, output: Path, top_k: int,
        source: Path, checkpoint: Path) -> dict:
    """Сохранить признаки, карты confidence, проверки геометрии и PNG."""
    images = [np.asarray(Image.open(path).convert("RGB"))
              for path in (first_path, second_path)]
    model = R2D2Local(source, checkpoint)
    started = time.perf_counter()
    results: list[R2D2Output] = [model.infer(rgb, top_k) for rgb in images]
    seconds = time.perf_counter() - started
    matches = ratio_matches(results[0].descriptors, results[1].descriptors)
    inliers = fundamental_inliers(results[0].keypoints[:, :2],
                                 results[1].keypoints[:, :2], matches)
    sift = cv2.SIFT_create(nfeatures=top_k)
    sift_parts = [sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
                  for rgb in images]
    sift_matches = ratio_matches(sift_parts[0][1], sift_parts[1][1])
    sift_xy = [np.asarray([point.pt for point in part[0]], dtype=np.float32)
               for part in sift_parts]
    sift_inliers = fundamental_inliers(sift_xy[0], sift_xy[1], sift_matches)
    output.mkdir(parents=True, exist_ok=True)
    for index, result in enumerate(results):
        np.savez_compressed(output / f"r2d2-{index}.npz", keypoints=result.keypoints,
                            descriptors=result.descriptors, scores=result.scores,
                            reliability=result.reliability.astype(np.float16),
                            repeatability=result.repeatability.astype(np.float16))
    np.savez_compressed(output / "matches.npz", pairs=matches, inliers=inliers)
    keypoints_cv = [[cv2.KeyPoint(float(x), float(y), max(float(scale), 1.))
                     for x, y, scale in result.keypoints] for result in results]
    matches_cv = [cv2.DMatch(int(a), int(b), 0.) for (a, b), keep in zip(matches, inliers) if keep]
    preview = cv2.drawMatches(cv2.cvtColor(images[0], cv2.COLOR_RGB2BGR), keypoints_cv[0],
                              cv2.cvtColor(images[1], cv2.COLOR_RGB2BGR), keypoints_cv[1],
                              matches_cv[:100], None)
    cv2.imwrite(str(output / "inlier-matches.png"), preview)
    report = {"images": [str(first_path), str(second_path)], "r2d2_keypoints":
              [len(result.keypoints) for result in results],
              "r2d2_matches": len(matches), "r2d2_f_inliers": int(inliers.sum()),
              "sift_keypoints": [len(part[0]) for part in sift_parts],
              "sift_matches": len(sift_matches), "sift_f_inliers": int(sift_inliers.sum()),
              "inference_seconds_both": seconds,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> None:
    """Разобрать пути и запустить один CPU-процесс."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--source", type=Path, default=Path(".lab/sources/r2d2"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(".lab/sources/r2d2/models/r2d2_WASF_N16.pt"))
    args = parser.parse_args()
    print(json.dumps(run(args.first, args.second, args.output, args.top_k,
                         args.source, args.checkpoint), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
