"""Проверить два raw pointmap/normal выхода MoGe-2 ONNX на CPU.

Запуск: .lab/envs/moge2-onnx/bin/python examples/library/moge2_onnx_cpu.py
Ограничение адресного пространства — 3 ГиБ; RGB уменьшается до 224×168.
Сырые точки не объявляются метрическими без авторского postprocessing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.research.resources import require_memory_headroom


def memory_limit() -> None:
    """Остановить запуск при малой RAM и ограничить виртуальную память процесса."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    limit = 3 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def save_preview(array, path: Path, *, signed: bool = False) -> None:
    """Записать конечный H×W или H×W×3 массив как диагностическое PNG."""
    import numpy as np
    from PIL import Image

    values = np.asarray(array, dtype=np.float32)
    if signed:
        scaled = np.clip((values + 1) * 127.5, 0, 255)
    else:
        finite = values[np.isfinite(values)]
        lower, upper = np.percentile(finite, [2, 98])
        scaled = np.clip((values - lower) * 255 / max(upper - lower, 1e-6), 0, 255)
    Image.fromarray(scaled.astype(np.uint8)).save(path)


def sha256_file(path: Path) -> str:
    """Вычислить SHA256 потоком, не загружая ONNX-файл целиком в RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rank_correlation(first, second) -> float:
    """Вычислить Spearman ρ по непрерывным значениям без SciPy в окружении ONNX."""
    import numpy as np
    ranks = []
    for values in (first, second):
        order = np.argsort(values, kind="stable")
        rank = np.empty(len(values), dtype=np.float64)
        rank[order] = np.arange(len(values))
        ranks.append(rank)
    return float(np.corrcoef(*ranks)[0, 1])


def evaluate_geometry(prediction, depth_m, K):
    """Сопоставить raw Z и normal с сенсорной глубиной только для оценки.

    Spearman инвариантен к монотонному масштабу, но не измеряет метрическую
    ошибку. Нормали GT получены из центральных разностей обратной проекции;
    на скачках глубины пиксели удаляются, знак нормали игнорируется.
    """
    import numpy as np
    z = np.squeeze(prediction.points)[..., 2]
    normal = np.squeeze(prediction.normal)
    height, width = z.shape
    ys = np.clip(np.rint((np.arange(height) + .5) * depth_m.shape[0] / height - .5).astype(int),
                 0, depth_m.shape[0] - 1)
    xs = np.clip(np.rint((np.arange(width) + .5) * depth_m.shape[1] / width - .5).astype(int),
                 0, depth_m.shape[1] - 1)
    depth = depth_m[np.ix_(ys, xs)]
    valid = np.isfinite(depth) & (depth > .1) & (depth < 8) & np.isfinite(z)
    indices = np.flatnonzero(valid.ravel())[::max(1, int(valid.sum()) // 5000)][:5000]
    rho = rank_correlation(z.ravel()[indices], depth.ravel()[indices]) if len(indices) > 2 else None
    fx = K[0, 0] * width / depth_m.shape[1]
    fy = K[1, 1] * height / depth_m.shape[0]
    cx = (K[0, 2] + .5) * width / depth_m.shape[1] - .5
    cy = (K[1, 2] + .5) * height / depth_m.shape[0] - .5
    yy, xx = np.mgrid[:height, :width]
    points = np.stack(((xx - cx) * depth / fx, (yy - cy) * depth / fy, depth), axis=-1)
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    gt_normal = np.cross(dx, dy)
    norm = np.linalg.norm(gt_normal, axis=2)
    model_normal = normal[1:-1, 1:-1]
    model_norm = np.linalg.norm(model_normal, axis=2)
    center = depth[1:-1, 1:-1]
    smooth = (np.abs(depth[1:-1, 2:] - center) < .15) & (
        np.abs(depth[1:-1, :-2] - center) < .15) & (
        np.abs(depth[2:, 1:-1] - center) < .15) & (
        np.abs(depth[:-2, 1:-1] - center) < .15)
    good = valid[1:-1, 1:-1] & smooth & np.isfinite(norm) & (norm > 1e-6) & (model_norm > 1e-6)
    cosine = np.abs(np.sum(gt_normal[good] * model_normal[good], axis=1) /
                    (norm[good] * model_norm[good]))
    median_angle = float(np.median(np.degrees(np.arccos(np.clip(cosine, -1, 1))))) if len(cosine) else None
    return {"valid_depth_pixels": int(valid.sum()), "sampled_rank_pixels": len(indices),
            "spearman_raw_z_vs_depth": rho, "normal_pixels": int(good.sum()),
            "median_abs_normal_angle_deg": median_angle}


def run() -> dict:
    """Переиспользовать одну CPU-сессию и сохранить четыре сырых выхода."""
    memory_limit()
    import numpy as np
    from PIL import Image
    from uirs.models.moge2_onnx import infer_raw, load_cpu_model

    model_path = ROOT / ".lab/weights/24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0.onnx"
    expected_hash = model_path.stem
    if sha256_file(model_path) != expected_hash:
        raise ValueError("Official MoGe ONNX SHA256 mismatch")
    started = perf_counter()
    session = load_cpu_model(model_path, threads=1)
    load_seconds = perf_counter() - started
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    observations = {row["id"]: row for row in json.loads((capture / "observations.json").read_text())}
    output = ROOT / ".lab/results/moge2-onnx-cpu-2026-12-04"
    compact = ROOT / "docs/lab_evidence/2026-12-04/moge2-onnx"
    output.mkdir(parents=True, exist_ok=True)
    compact.mkdir(parents=True, exist_ok=True)
    reports = []
    chosen = [list(observations)[index] for index in (0, 5, 10, 15, 16, 21, 26, 31)]
    for view_id in chosen:
        row = observations[view_id]
        image_path = capture / row["rgb"]
        if sha256_file(image_path) != row["sha256"]["rgb.png"]:
            raise ValueError(f"RGB SHA mismatch: {view_id}")
        image = Image.open(image_path).convert("RGB").resize((224, 168), Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.float32) / 255.0
        input_chw = np.transpose(array, (2, 0, 1))[None]
        started = perf_counter()
        prediction = infer_raw(session, input_chw, num_tokens=256)
        seconds = perf_counter() - started
        np.savez_compressed(output / f"{view_id}.npz", points=prediction.points,
                            normal=prediction.normal, mask=prediction.mask,
                            metric_scale=prediction.metric_scale)
        point_z = np.squeeze(prediction.points)[..., 2]
        normal = np.squeeze(prediction.normal)
        mask = np.squeeze(prediction.mask)
        if view_id in (chosen[0], chosen[-1]):
            save_preview(point_z, compact / f"{view_id}-affine-z.png")
            save_preview(normal, compact / f"{view_id}-normal.png", signed=True)
            save_preview(mask, compact / f"{view_id}-mask.png")
        reports.append({"view_id": view_id, "seconds": seconds,
                        "points_shape": list(prediction.points.shape),
                        "normal_shape": list(prediction.normal.shape),
                        "mask_shape": list(prediction.mask.shape),
                        "metric_scale_shape": list(prediction.metric_scale.shape),
                        "mask_range": [float(mask.min()), float(mask.max())],
                        "affine_z_range": [float(point_z.min()), float(point_z.max())]})
    (compact / "predictions-before-GT.json").write_text(json.dumps(reports, ensure_ascii=False,
                                                                     indent=2) + "\n")
    K = np.asarray(json.loads((capture / "camera.json").read_text())["K"], dtype=float).reshape(3, 3)
    evaluations = []
    for view_id in chosen:
        with np.load(output / f"{view_id}.npz", allow_pickle=False) as data:
            from uirs.models.moge2_onnx import MogeRawPrediction
            prediction = MogeRawPrediction(data["points"], data["normal"],
                                           data["mask"], data["metric_scale"])
        depth_path = capture / observations[view_id]["depth"]
        if sha256_file(depth_path) != observations[view_id]["sha256"]["depth_m.npy"]:
            raise ValueError(f"Depth SHA mismatch: {view_id}")
        evaluations.append({"view_id": view_id} |
                           evaluate_geometry(prediction, np.load(depth_path), K))
    report = {"model": "Ruicheng/moge-2-vits-normal-onnx",
              "model_sha256": expected_hash, "onnxruntime": session.get_providers(),
              "input_size": [224, 168], "num_tokens": 256,
              "load_seconds": load_seconds,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "results": reports,
              "evaluation": evaluations,
              "median_spearman_raw_z_vs_depth": float(np.median([
                  row["spearman_raw_z_vs_depth"] for row in evaluations])),
              "median_normal_angle_deg": float(np.median([
                  row["median_abs_normal_angle_deg"] for row in evaluations])),
              "limitations": ["Это raw ONNX forward без авторского восстановления focal/shift и перепроекции.",
                              "Pointmap не объявляется метрическим; метрическая ошибка глубины не оценивалась.",
                              "Вход уменьшен с сохранением пропорций; токенов меньше настройки автора."]}
    (compact / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
