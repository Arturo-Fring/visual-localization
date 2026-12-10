"""Локальная проверка места по RGB запроса и глубине только эталонной камеры."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from uirs.methods.feature_matching import match_float_descriptors
from uirs.methods.local_features import XFeatExtractor
from uirs.research.lab import hash_file
from uirs.research.rgbd import backproject_pixels


def verify_pair(ref_uv, query_uv, depth, ref_k, query_k):
    """Вернуть маску исходных совпадений и T_query_reference в метрах."""
    xyz, valid = backproject_pixels(ref_uv, depth, ref_k)
    mask = np.zeros(len(ref_uv), dtype=bool)
    pose = None
    status = "insufficient_valid_depth"
    if len(xyz) >= 6:
        ok, rotation, translation, support = cv2.solvePnPRansac(
            xyz, np.ascontiguousarray(query_uv[valid], dtype=float), query_k, None,
            iterationsCount=200, reprojectionError=2., confidence=.99,
            flags=cv2.SOLVEPNP_EPNP)
        status = "no_consensus"
        if ok and support is not None and len(support) >= 6:
            rot = cv2.Rodrigues(rotation)[0]
            idx = support.ravel()
            visible = (xyz[idx] @ rot.T + translation.ravel())[:, 2] > 0
            idx = idx[visible]
            if len(idx) >= 6:
                mask[np.flatnonzero(valid)[idx]] = True
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = rot, translation.ravel()
                status = "estimated"
    return {"model": "XFeat · PnP-RANSAC", "status": status, "inliers": int(mask.sum()),
            "valid_depth": len(xyz), "T_query_reference": pose.tolist() if pose is not None else None,
            "points_xyz_m": xyz.round(4).tolist(),
            "matches": [{"r": r.round(2).tolist(), "q": q.round(2).tolist(), "inlier": bool(m)}
                        for r, q, m in zip(ref_uv, query_uv, mask, strict=True)]}


def read_json(path):
    return json.loads(path.read_text())


def features(extractor, path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Недоступен RGB {path}")
    result = extractor.extract(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return (result["keypoints"].detach().numpy(), result["descriptors"].detach().numpy(),
            [img.shape[1], img.shape[0]])


def build_diagnostics(root: Path, bundle_dir: Path, camera_info: Path):
    """Сравнить ранжирование мест на одном списке кандидатов без оценочных поз."""
    bundle = read_json(bundle_dir / "bundle.json")
    reference = root / ".lab/revision/house-dataset/reference-capture"
    camera = read_json(reference / "camera.json")
    qcam = read_json(camera_info)
    if any(qcam["D"]) or any(camera["D"]):
        raise ValueError("Требуются изображения без дисторсии")
    kr, kq = [np.array(cam["K"], dtype=float).reshape(3, 3) for cam in (camera, qcam)]
    records = {r["id"]: r for r in read_json(reference / "observations.json")}
    assets = read_json(root / ".lab/xfeat-assets.json")
    extractor = XFeatExtractor(root / ".lab/sources/XFeat", Path(assets["weight"]), assets["sha256"])
    refs = {}
    for entry in bundle["references"]:
        record = records[entry["id"]]
        depth_path = Path(record["depth"])
        ref_rgb = Path(record["rgb"])
        if any(hash_file(path) != record["sha256"][key] for path, key in
               [(ref_rgb, "rgb.png"), (depth_path, "depth_m.npy")]):
            raise ValueError("Изменены данные обследования")
        f = features(extractor, ref_rgb)
        depth = np.load(depth_path)
        if f[2] != [camera["width"], camera["height"]] or depth.shape != tuple(f[2][::-1]):
            raise ValueError("Размер RGB-D эталона не соответствует CameraInfo")
        refs[entry["id"]] = f, depth
    frames = {}
    for frame in bundle["frames"]:
        start = perf_counter()
        q, dq, size = features(extractor, bundle_dir / frame["rgb"])
        if size != [qcam["width"], qcam["height"]]:
            raise ValueError("Размер query не соответствует CameraInfo")
        pairs = []
        for candidate in frame["candidates"]:
            tick = perf_counter()
            ref_id = candidate["reference_id"]
            (r, dr, rsize), depth = refs[ref_id]
            r_uv, q_uv = match_float_descriptors(r, dr, q, dq)
            cv2.setRNGSeed(42)
            pair = verify_pair(r_uv, q_uv, depth, kr, kq)
            pairs.append({**pair, "reference_id": ref_id, "node": candidate["node"],
                          "reference_size": rsize, "query_size": size,
                          "latency_ms": (perf_counter()-tick)*1000})
        # При равенстве поддержки сохраняется исходный порядок VPR.
        frames[frame["id"]] = {"pairs": pairs, "latency_ms": (perf_counter()-start)*1000,
                                "vpr": pairs[0]["node"],
                                "matches": max(pairs, key=lambda p: len(p["matches"]))["node"],
                                "pnp": max(pairs, key=lambda p: p["inliers"])["node"]}
    return {"frames": frames, "model_sha256": assets["sha256"], "reference_calibration": camera,
            "query_calibration": qcam, "ratio": 0.8, "reprojection_px": 2, "seed": 42}


def geometry_metrics(diagnostics, labels):
    """Посчитать парные исходы на размеченных известных местах после inference."""
    known = [(diagnostics["frames"][item["id"]], item["truth"]) for item in labels
             if item["truth"] not in (None, "unknown", "transition")]
    scores = {key: sum(row[key] == truth for row, truth in known) for key in ("vpr", "matches", "pnp")}
    return {"known": len(known), "correct": scores,
            "pnp_fixed": sum(row["pnp"] == truth != row["vpr"] for row, truth in known),
            "pnp_broke": sum(row["vpr"] == truth != row["pnp"] for row, truth in known),
            "frames": len(diagnostics["frames"]),
            "median_geometry_ms": float(np.median([r["latency_ms"] for r in diagnostics["frames"].values()]))}


def main():
    import argparse
    import os
    from tempfile import NamedTemporaryFile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--camera-info", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    diagnostics = build_diagnostics(Path(__file__).resolve().parents[2], args.bundle, args.camera_info)
    labels = read_json(args.bundle / "bundle.json")["evaluation"]["frames"]
    diagnostics["metrics"] = geometry_metrics(diagnostics, labels)
    with NamedTemporaryFile(mode="w", dir=args.bundle, delete=False) as tmp:
        json.dump(diagnostics, tmp, separators=(",", ":"), allow_nan=False)
    os.replace(tmp.name, args.bundle / "diagnostics.json")
    print(json.dumps(diagnostics["metrics"], indent=2))


if __name__ == "__main__":
    main()
