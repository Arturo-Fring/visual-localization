"""Проверить LIMAP Line2d/Line3d на сохранённых RGB-D наблюдениях.

Пример: .lab/envs/limap-cpu/bin/python examples/library/limap_rgbd_lines.py \
  --camera path/to/camera.json --output /tmp/lines path/to/view1 path/to/view2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import limap
import limap.geometry as geometry
import numpy as np

from uirs.geometry.rgbd_lines import lift_lines


def run(views: list[Path], camera: Path, output: Path) -> dict:
    """Сохранить отрезки в пикселях и метрах и сравнить длины с LIMAP.

    Позиции остаются в независимых оптических системах камер. Объединение
    разных видов без известных поз было бы геометрически некорректным.
    """
    intrinsic = np.asarray(json.loads(camera.read_text())["K"], dtype=float).reshape(3, 3)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for view in views:
        rgb = cv2.cvtColor(cv2.imread(str(view / "rgb.png")), cv2.COLOR_BGR2RGB)
        depth = np.load(view / "depth_m.npy")
        lines, counts = lift_lines(rgb, depth, intrinsic)
        lines2d = [geometry.Line2d(line.uv[0], line.uv[1]) for line in lines]
        lines3d = [geometry.Line3d(line.xyz[0], line.xyz[1]) for line in lines]
        uv = np.stack([line.uv for line in lines]) if lines else np.empty((0, 2, 2))
        xyz = np.stack([line.xyz for line in lines]) if lines else np.empty((0, 2, 3))
        if lines:
            np.testing.assert_allclose([line.length() for line in lines2d],
                                       np.linalg.norm(uv[:, 1] - uv[:, 0], axis=1))
            np.testing.assert_allclose([line.length() for line in lines3d],
                                       np.linalg.norm(xyz[:, 1] - xyz[:, 0], axis=1))
        np.savez_compressed(output / f"{view.name}.npz", uv=uv, xyz_camera_m=xyz)
        preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for line in lines:
            p, q = np.rint(line.uv).astype(int)
            cv2.line(preview, tuple(p), tuple(q), (0, 220, 0), 1)
        cv2.imwrite(str(output / f"{view.name}.png"), preview)
        lengths = np.linalg.norm(xyz[:, 1] - xyz[:, 0], axis=1)
        rows.append({"view": str(view), **counts,
                     "median_3d_length_m": float(np.median(lengths)) if len(lengths) else None,
                     "max_3d_length_m": float(np.max(lengths)) if len(lengths) else None})
    report = {"limap_version": limap.__version__, "camera": str(camera),
              "coordinate_frame": "independent camera optical frames, metres",
              "views": rows}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> None:
    """Прочитать RGB-D виды и параметры камеры из явных путей."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", nargs="+", type=Path)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.views, args.camera, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
