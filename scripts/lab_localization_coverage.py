#!/usr/bin/env python3
"""Отбор Small House по локализуемости независимых RGB наблюдений."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from lab_litevloc import ROOT, WORK, read, route, sha, upstream_paths
sys.path.insert(0, str(ROOT))

LAB = ROOT / ".lab"
OUT = LAB / "localization-coverage"
SURVEY = LAB / "revision/house-dataset/reference-capture"
SPLITS = {
    "dev": (LAB / "datasets/house-sequences-v1", "validation"),
    "eval": (LAB / "replay/development-input", "query"),
}
BUDGETS = (4, 8, 12, 16)
TOP_K = 3
MIN_INLIERS = 12
TOLERANCE = (0.30, 15.0)


def save(path, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def survey():
    rows = read(SURVEY / "observations.json")
    metadata = [read(SURVEY / "evaluation" / f"{row['id']}.json") for row in rows]
    poses = np.array([row["T_world_optical"] for row in metadata])
    k = np.array(read(SURVEY / "camera.json")["K"]).reshape(3, 3)
    return rows, poses, k


def metered_pose_errors(pose, truth):
    from scipy.spatial.transform import Rotation

    delta = np.linalg.solve(truth, pose)
    return float(np.linalg.norm(delta[:3, 3])), float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))


def features(frames, model, global_model, hashes):
    import cv2

    local, global_vectors = [], []
    for row, expected in zip(frames, hashes, strict=True):
        image = Path(row["rgb"])
        if sha(image) != expected:
            raise ValueError(f"Изменён RGB {row['id']}")
        rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        local.append(model.extract(cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)))
        global_vectors.append(global_model.extract(rgb))
    return local, np.asarray(global_vectors, dtype=np.float32)


def compute_pairs(split):
    import cv2
    from uirs.methods.local_features import XFeatExtractor
    from utils.pose_solver import PnPSolver
    from vpr_descriptor import CosPlaceExtractor
    from yacs.config import CfgNode

    os.environ.setdefault("UIRS_LITEVLOC_COSPLACE_ONLY", "1")
    os.environ.setdefault("HF_HOME", str(WORK / "hf"))
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    rows, ref_pose, k_ref = survey()
    data, name = SPLITS[split]
    frames, labels, _, query_truth, intr = route(data, name)
    hashes = [row["rgb_sha256"] for row in frames]
    ref_hashes = [row["sha256"]["rgb.png"] for row in rows]
    if set(hashes) & set(ref_hashes):
        raise ValueError("RGB кадры карты и запроса совпадают")
    selection_hash = None
    if split == "eval":
        dev = read(OUT / "dev.json")
        if set(dev["photo_hashes"]) & set(hashes):
            raise ValueError("Разработка и оценка содержат общий RGB")
        selection_hash = sha(OUT / "selection.json")
    weights = read(LAB / "xfeat-assets.json")
    xfeat = XFeatExtractor(LAB / "sources/XFeat", Path(weights["weight"]), weights["sha256"],
                           max_keypoints=1024)
    cosplace = CosPlaceExtractor(device="cpu")
    ref, db = features(rows, xfeat, cosplace, ref_hashes)
    query, desc = features(frames, xfeat, cosplace, hashes)
    sx, sy = 320 / intr.width, 240 / intr.height
    k_query = np.array([[intr.fx * sx, 0, (intr.cx + .5) * sx - .5],
                        [0, intr.fy * sy, (intr.cy + .5) * sy - .5], [0, 0, 1]])
    solver = PnPSolver(CfgNode({"PNP": {"RANSAC_ITER": 1000, "REPROJECTION_INLIER_THRESHOLD": 3.0,
                                      "CONFIDENCE": .99}}))
    depth_maps = []
    for row in rows:
        path = Path(row["depth"])
        if sha(path) != row["sha256"]["depth_m.npy"]:
            raise ValueError(f"Изменилась глубина {row['id']}")
        depth = np.load(path)
        # Авторский PnP ожидает нули для невалидной глубины.
        depth_maps.append(np.where(np.isfinite(depth) & (depth > 0), depth, 0))
    inliers = np.zeros((len(frames), len(rows)), dtype=np.int32)
    errors = np.full((*inliers.shape, 2), np.inf)
    started = time.monotonic()
    for i, current in enumerate(query):
        for j, candidate in enumerate(ref):
            first, second = xfeat.model.match(candidate["descriptors"], current["descriptors"])
            a = candidate["keypoints"][first].cpu().numpy()
            b = current["keypoints"][second].cpu().numpy()
            R, t, count = solver.estimate_pose(a, b, k_ref, k_query, depth_maps[j])
            inliers[i, j] = count
            if count:
                transform = np.eye(4)
                transform[:3, :3], transform[:3, 3] = R, t.ravel()
                predicted = ref_pose[j] @ np.linalg.inv(transform)
                errors[i, j] = metered_pose_errors(predicted, query_truth[i])
        if (i + 1) % 40 == 0:
            print(split, i + 1, len(frames), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{split}.npz", similarity=desc @ db.T, inliers=inliers, errors=errors,
                        reference_pose=ref_pose, query_truth=query_truth)
    save(f"{split}.json", {"reference": [row["id"] for row in rows],
                           "query": [row["id"] for row in frames],
                           "query_place": [row["place"] for row in labels],
                           "photo_hashes": hashes, "reference_hashes": ref_hashes,
                           "selection_sha256": selection_hash,
                           "pair_seconds": round(time.monotonic() - started, 2)})


def valid_edges(data, tolerance=TOLERANCE):
    accepted = data["inliers"] >= MIN_INLIERS
    return accepted, accepted & (data["errors"] <= tolerance).all(axis=2)


def select():
    """Зафиксировать составы карт до загрузки оценочного прохода."""
    from uirs.research.keyviews import greedy_cover
    from uirs.research.localization_coverage import exact_cover, greedy_retrieval

    manifest = read(OUT / "dev.json")
    ids = manifest["reference"]
    with np.load(OUT / "dev.npz") as data:
        accepted, correct = valid_edges(data)
        similarity = data["similarity"]
    overlap = read(LAB / "revision/house-graphs/results.json")
    neighbors = {key: set() for key in ids}
    for edge in next(row["edge_data"] for row in overlap["rows"] if row["threshold"] == .2):
        a, b = edge["source"], edge["target"]
        neighbors[a].add(b)
        neighbors[b].add(a)
    best = np.argsort(-similarity, axis=1, kind="stable")[:, :TOP_K]
    gate = np.zeros_like(correct)
    np.put_along_axis(gate, best, True, axis=1)
    gated = correct & gate
    center_round_robin = [8 * site + heading for heading in (0, 4, 2, 6, 1, 5, 3, 7)
                          for site in range(4)]
    families = {}
    for size in BUDGETS:
        dominating, _ = greedy_cover(neighbors, size)
        # После насыщения покрытия оставшиеся камеры равноценны по IoU.
        dominating += [key for key in ids if key not in dominating][:size - len(dominating)]
        families[str(size)] = {
            "uniform-index": np.rint(np.linspace(0, len(ids) - 1, size)).astype(int).tolist(),
            "surface-iou": [ids.index(key) for key in dominating],
            "site-heading-balanced": center_round_robin[:size],
            "geometry-cover": exact_cover(correct, size),
            "fixed-topk-cover": exact_cover(gated, size),
            "retrieval-greedy": greedy_retrieval(similarity, accepted, correct, size, TOP_K),
        }
        if any(len(set(cameras)) != size for cameras in families[str(size)].values()):
            raise ValueError(f"Неравный бюджет карт: {size}")
    save("selection.json", {
        "development_id": manifest["query"][0],
        "development_inputs_sha256": sha(OUT / "dev.npz"),
        "reference_ids": ids,
        "budgets": families,
        "set_cover": {"geometry": exact_cover(correct), "fixed_topk": exact_cover(gated)},
        "coverage": {"geometry": int(correct.any(axis=1).sum()), "fixed_topk": int(gated.any(axis=1).sum()),
                     "total": len(correct)},
        "multi_view": {
            "same_heading": center_round_robin[:4],
            "opposite_headings_two_sites": [site * 8 + heading for site in (0, 3) for heading in (0, 4)],
        },
    })
    print("Set Cover:", read(OUT / "selection.json")["coverage"], flush=True)


def evaluate_map(data, selected, groups):
    from uirs.research.localization_coverage import shortlist

    accepted, correct = valid_edges(data)
    scores = data["similarity"]
    result = shortlist(scores, accepted, correct, selected, TOP_K)
    selected = np.array(sorted(selected), dtype=int)
    rank = np.argsort(-scores[:, selected], axis=1, kind="stable")[:, :TOP_K]
    found = np.take_along_axis(correct, selected[rank], axis=1).any(axis=1)
    geometry = correct[:, selected].any(axis=1)

    def counts(mask):
        return {"n": int(mask.sum()), "correct": int((mask & (result == 2)).sum()),
                "wrong": int((mask & (result == 1)).sum()), "reject": int((mask & (result == 0)).sum()),
                "geometry": int((mask & geometry).sum()), "correct_in_topk": int((mask & found).sum())}

    relaxed = valid_edges(data, (.50, 20.0))[1]
    return {
        "overall": counts(np.ones(len(scores), dtype=bool)),
        "strata": {name: counts(mask) for name, mask in groups.items()},
        "correct_at_k": {str(k): int((shortlist(scores, accepted, correct, selected, k) == 2).sum())
                         for k in (1, 3, 5)},
        "relaxed_pose_correct": int((shortlist(scores, accepted, relaxed, selected, TOP_K) == 2).sum()),
        "frames": "".join(map(str, result)),
    }


def report():
    frozen = read(OUT / "selection.json")
    if frozen["development_inputs_sha256"] != sha(OUT / "dev.npz"):
        raise ValueError("Разработка изменилась после фиксации карт")
    output = {"min_inliers": MIN_INLIERS, "pose_tolerance_m_deg": list(TOLERANCE), "top_k": TOP_K}
    for split in SPLITS:
        manifest = read(OUT / f"{split}.json")
        if split == "eval" and manifest.get("selection_sha256") != sha(OUT / "selection.json"):
            raise ValueError("Карты изменились после запуска оценки")
        if frozen["reference_ids"] != manifest["reference"]:
            raise ValueError("Порядок эталонов изменился")
        with np.load(OUT / f"{split}.npz") as npz:
            data = dict(npz)
        truth, cameras = data["query_truth"], data["reference_pose"]
        distance = np.linalg.norm(truth[:, None, :2, 3] - cameras[None, :, :2, 3], axis=2)
        angle = np.degrees(np.arccos(np.clip(truth[:, :3, 2] @ cameras[:, :3, 2].T, -1, 1)))
        matched = distance <= distance.min(axis=1, keepdims=True) + .001
        min_angle = np.where(matched, angle, np.inf).min(axis=1)
        signed = truth[:, 0, 2]
        spatial = distance.min(axis=1)
        groups = {
            "xy<=0.75m": spatial <= .75, "0.75m<xy<=1.5m": (.75 < spatial) & (spatial <= 1.5),
            "xy>1.5m": spatial > 1.5, "axis<=30deg": min_angle <= 30, "axis>30deg": min_angle > 30,
            "east": signed >= .5, "west": signed <= -.5, "other_heading": np.abs(signed) < .5,
            "outside_labeled_areas": np.array(manifest["query_place"]) == "unknown",
        }
        accepted, correct = valid_edges(data)
        methods = {
            budget: {name: evaluate_map(data, ids, groups) for name, ids in selection.items()}
            for budget, selection in frozen["budgets"].items()
        }
        pair_strata = []
        for min_dist, max_dist in ((0, .75), (.75, 1.5), (1.5, np.inf)):
            for min_angle_bin, max_angle_bin in ((0, 30), (30, 60), (60, 120), (120, 181)):
                mask = ((distance >= min_dist) & (distance < max_dist)
                        & (angle >= min_angle_bin) & (angle < max_angle_bin))
                pair_strata.append({
                    "xy_m": [min_dist, None if np.isinf(max_dist) else max_dist],
                    "axis_deg": [min_angle_bin, min(max_angle_bin, 180)],
                    "n": int(mask.sum()), "correct": int((mask & correct).sum()),
                    "wrong": int((mask & accepted & ~correct).sum()),
                })
        output[split] = {
            "n": len(truth), "pair_seconds": manifest["pair_seconds"],
            "pairs_accepted": int(accepted.sum()), "pairs_correct": int(correct.sum()),
            "pairs_wrong": int((accepted & ~correct).sum()),
            "pairs_wrong_with_20_inliers": int(((data["inliers"] >= 20) & ~correct).sum()),
            "pair_strata": pair_strata,
            "full_bank": evaluate_map(data, list(range(len(cameras))), groups),
            "methods": methods,
            "multi_view": {name: evaluate_map(data, ids, groups) for name, ids in frozen["multi_view"].items()},
            "set_cover": {name: evaluate_map(data, ids, groups) for name, ids in frozen["set_cover"].items()},
        }
    save("results.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "select", "eval", "report"))
    args = parser.parse_args()
    if args.stage in SPLITS:
        if args.stage == "eval" and not (OUT / "selection.json").exists():
            parser.error("Сначала зафиксируйте карты на development")
        upstream_paths()
        compute_pairs(args.stage)
    elif args.stage == "select":
        select()
    else:
        report()


if __name__ == "__main__":
    main()
