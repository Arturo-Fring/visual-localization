"""Small RGB-D geometry functions shared by evaluation and map-authoring scripts.

No ROS or model dependency; callers explicitly supply calibration and transforms.
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def backproject_pixels(
    pixels: np.ndarray, depth: np.ndarray, k: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return valid optical points and an input-length mask.

    Z is sampled at the nearest pixel; X=(u-cx)Z/fx, Y=(v-cy)Z/fy.
    No world pose is involved. Invalid/out-of-image/zero depth is excluded.
    Surface discontinuities can still create outliers; the caller must robustly
    estimate geometry, not assume every match has reliable depth.
    """
    import numpy as np

    pixels = np.asarray(pixels, dtype=float)
    k = np.asarray(k, dtype=float).reshape(3, 3)
    if (
        pixels.ndim != 2
        or pixels.shape[1] != 2
        or depth.ndim != 2
        or k[0, 0] <= 0
        or k[1, 1] <= 0
    ):
        raise ValueError("Expected Nx2 pixels, HxW depth and positive focal lengths")
    finite = np.isfinite(pixels).all(axis=1)
    index = np.rint(np.where(np.isfinite(pixels), pixels, 0)).astype(int)
    valid = (
        finite
        & (index[:, 0] >= 0)
        & (index[:, 0] < depth.shape[1])
        & (index[:, 1] >= 0)
        & (index[:, 1] < depth.shape[0])
    )
    z = np.full(len(pixels), np.nan)
    z[valid] = depth[index[valid, 1], index[valid, 0]]
    valid &= np.isfinite(z) & (z > 0.05) & (z < 15)
    uv = pixels[valid]
    z = z[valid]
    return np.column_stack(
        ((uv[:, 0] - k[0, 2]) * z / k[0, 0], (uv[:, 1] - k[1, 2]) * z / k[1, 1], z)
    ), valid


def relative_transform(
    world_from_first: np.ndarray, world_from_second: np.ndarray
) -> np.ndarray:
    """T_second_first = inverse(T_world_second) @ T_world_first."""
    import numpy as np

    return np.linalg.inv(world_from_second) @ world_from_first


def pose_errors(estimated: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Rotation geodesic angle (degrees), metric translation vector error (metres)."""
    import numpy as np

    residual = estimated[:3, :3] @ truth[:3, :3].T
    angle = np.degrees(np.arccos(np.clip((np.trace(residual) - 1) / 2, -1, 1)))
    return {
        "rotation_error_deg": float(angle),
        "translation_error_m": float(np.linalg.norm(estimated[:3, 3] - truth[:3, 3])),
    }
