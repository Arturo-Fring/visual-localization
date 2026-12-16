"""Fresh Office route. Only this simulator and evaluation can access poses."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(".lab/survey_lab")
DIR = ROOT / "drives/office"


def panel(rgb, z, K, pose, clip, kind):
    from raster import optical

    # Fixed world panel beyond the clip's furthest camera along the central bearing.
    bearing = clip[len(clip) // 2, 3]
    normal = np.array([np.cos(bearing), np.sin(bearing)])
    side = np.array([-normal[1], normal[0]])
    plane = max(clip[:, :2] @ normal) + (0.8 if kind == "door" else 0.45)
    middle = clip[len(clip) // 2, :2] @ side + (0.25 if kind == "chair" else 0)
    width, height = (1.35, 2.1) if kind == "door" else (0.65, 0.95)
    y, x = np.indices(z.shape)
    rays = (
        np.stack([x, y, np.ones_like(x)], axis=-1)
        @ np.linalg.inv(K).T
        @ optical(*pose[3:])
    )
    t = (plane - pose[:2] @ normal) / (rays[:, :, :2] @ normal).clip(1e-6)
    u = pose[:2] @ side + t * (rays[:, :, :2] @ side) - middle
    h = pose[2] + t * rays[:, :, 2] - (np.median(clip[:, 2]) - 0.55)
    valid = (abs(u) < width / 2) & (h > 0) & (h < height) & (t < z)
    color = np.array([131, 95, 60]) if kind == "door" else np.array([53, 75, 84])
    result = rgb.copy()
    result[valid] = (
        color + (12 * np.sin(19 * u[valid]) + 6 * np.cos(17 * h[valid]))[:, None]
    )
    return result, float(valid.mean())


def render():
    from raster import optical
    from render import camera

    cam = camera("office")
    poses = np.load(DIR / "eval/poses.npy")[::4]
    summary = {}
    for mode in ("new", "door", "chair"):
        dest = DIR / mode
        (dest / "eval").mkdir(parents=True, exist_ok=True)
        (dest / "rgb").mkdir(exist_ok=True)
        np.save(dest / "eval/poses.npy", poses)
        summary[mode] = []
    for i, p in enumerate(poses):
        rgb, z = cam.capture(p[:3], optical(*p[3:]))
        for mode, coverage in summary.items():
            img, frac = (
                (rgb, 0)
                if mode == "new"
                else panel(
                    rgb, z, cam.k, p, poses[i // 30 * 30 : i // 30 * 30 + 30], mode
                )
            )
            coverage.append(frac)
            file = DIR / mode / "rgb" / f"{i:05}.png"
            assert cv2.imwrite(
                str(file), img[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
            )
    (DIR / "coverage.json").write_text(json.dumps(summary))


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        from drive import plan

        plan("office", 171226, ROOT)
    else:
        render()
