"""Calibrated two-view camera motion, with RGB and RGB-D kept explicit.

Both solvers return T_second_first. For RGB the essential matrix determines
translation *direction* only; the reported norm is arbitrary. RGB-D uses
measured optical-Z depth from the first view and returns metric translation.
"""

from __future__ import annotations

import time
import numpy as np

from uirs.research.rgbd import backproject_pixels


def estimate_pair_pose(
    points0: np.ndarray,
    points1: np.ndarray,
    k: np.ndarray,
    width: int,
    height: int,
    depth_m: np.ndarray | None = None,
) -> dict:
    """Estimate camera0→camera1 from matched N×2 pixel coordinates.

    K is 3×3 in pixels. `depth_m` is H×W optical-axis depth in metres. We
    delegate robust estimation to PyCOLMAP: normalized-ray essential matrix
    for RGB, or 3D→2D absolute pose/PnP for RGB-D. Ground truth is never read.
    """
    import pycolmap

    if points0.shape != points1.shape or points0.ndim != 2 or points0.shape[1] != 2:
        raise ValueError("Matched points require equal N×2 arrays")
    if k.shape != (3, 3) or not np.isfinite(k).all() or not np.isfinite(points0).all() or not np.isfinite(points1).all():
        raise ValueError("Invalid intrinsics or pixel coordinates")
    start = time.monotonic()
    if depth_m is None:
        if len(points0) < 8:
            return {"status": "insufficient_matches", "input_matches": len(points0)}
        inverse_k = np.linalg.inv(k)
        rays = []
        for pixels in (points0, points1):
            homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
            directions = homogeneous @ inverse_k.T
            rays.append(directions / np.linalg.norm(directions, axis=1, keepdims=True))
        options = pycolmap.RANSACOptions()
        options.max_error = 2 / float((k[0, 0] + k[1, 1]) / 2)
        options.random_seed = 42
        options.max_num_trials = 10000
        result = pycolmap.estimate_relative_pose(*rays, options)
        transform_key = "cam2_from_cam1"
        count = len(points0)
    else:
        points3d, valid = backproject_pixels(points0, depth_m, k)
        count = len(points3d)
        if count < 6:
            return {"status": "insufficient_valid_depth", "input_matches": count}
        camera = pycolmap.Camera(
            model="PINHOLE", width=width, height=height,
            params=[k[0, 0], k[1, 1], k[0, 2], k[1, 2]],
        )
        options = pycolmap.AbsolutePoseEstimationOptions()
        options.ransac.max_error = 2
        options.ransac.random_seed = 42
        result = pycolmap.estimate_and_refine_absolute_pose(
            points1[valid], points3d, camera, options
        )
        transform_key = "cam_from_world"
    report = {"status": "estimated" if result else "estimation_failed",
              "input_matches": count, "estimation_seconds": time.monotonic() - start}
    if result:
        matrix = np.eye(4)
        matrix[:3, :] = result[transform_key].matrix()
        report.update(inliers=result["num_inliers"], T_second_first=matrix.tolist())
    return report
