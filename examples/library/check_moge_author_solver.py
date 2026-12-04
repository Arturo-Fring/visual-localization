"""Сравнить свой solver с функциями официального исходника MoGe-2."""

from __future__ import annotations

import ast
from functools import partial
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.geometry.moge_postprocess import recover_focal_shift
from uirs.research.resources import require_memory_headroom


def load_author_solver(source: Path):
    """Выполнить неизменённую функцию автора отдельно от тяжёлых импортов."""
    tree = ast.parse(source.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "solve_optimal_focal_shift"]
    if len(selected) != 1:
        raise ValueError("Авторский solver не найден")
    namespace = {"np": np, "partial": partial}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["solve_optimal_focal_shift"]


def run() -> dict:
    """Сопоставить f и Δz на восьми сохранённых сырых картах."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    source = ROOT / ".lab/sources/MoGe/moge/utils/geometry_numpy.py"
    solver = load_author_solver(source)
    results = []
    for path in sorted((ROOT / ".lab/results/moge2-onnx-cpu-2026-12-04").glob("*.npz")):
        with np.load(path, allow_pickle=False) as raw:
            points, mask = raw["points"][0], raw["mask"][0] > .5
        height, width = points.shape[:2]
        xs = np.minimum(np.arange(64) * width // 64, width - 1)
        ys = np.minimum(np.arange(64) * height // 64, height - 1)
        xx, yy = np.meshgrid(xs, ys)
        uv = np.stack(((2 * xx + 1 - width) / np.hypot(width, height),
                       (2 * yy + 1 - height) / np.hypot(width, height)), axis=-1)
        valid = mask[yy, xx]
        author_shift, author_focal = solver(uv[valid].astype(np.float32),
                                             points[yy, xx][valid])
        focal, shift = recover_focal_shift(points, mask)
        results.append({"view_id": path.stem, "focal_ours": focal,
                        "focal_author_solver": float(author_focal),
                        "shift_ours": shift, "shift_author_solver": float(author_shift)})
    report = {"official_source_commit": "74fbce054ebed49800de42d0ad0e83495065719a",
              "results": results,
              "max_abs_focal_difference": max(abs(r["focal_ours"] - r["focal_author_solver"]) for r in results),
              "max_abs_shift_difference": max(abs(r["shift_ours"] - r["shift_author_solver"]) for r in results),
              "scope": "Сравнен авторский scipy solver на тех же 64×64 отсчётах; полный PyTorch infer не вызван."}
    destination = ROOT / "docs/lab_evidence/2026-12-04/moge2-onnx/author-solver-parity.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
