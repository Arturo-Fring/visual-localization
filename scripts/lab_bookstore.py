#!/usr/bin/env python3
"""Собрать и оценить карту Bookstore из независимых записей youBot."""
from __future__ import annotations

import argparse
import collections
import math
from pathlib import Path
import os
import shutil
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from lab_litevloc import ROOT, LITE, WORK, UPSTREAM, camera_extrinsic, read, sha, upstream_paths
from lab_opennavmap import apply_author_patch

sys.path.insert(0, str(ROOT))
from uirs.research.lab import write_json

OUT = ROOT / ".lab/bookstore-drive"
RGB = "/uirs/front_camera/image_raw"
DEPTH = "/uirs/front_camera/depth"
GT = "/uirs/evaluation/ground_truth"
MIN_INLIERS = 12
TOP_K = 3
TOLERANCE = np.array([.50, 20.])


def run_path(phase):
    return OUT / f"{phase}-rgbd/recordings/bookstore_{phase}"


def calibration(intr):
    return np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]])


def _depth(msg):
    """Декодировать метрическую глубину с учётом шага строки и порядка байт."""
    order = ">" if msg.is_bigendian else "<"
    if msg.encoding not in ("32FC1", "16UC1"):
        raise ValueError(f"Depth encoding {msg.encoding}")
    dtype = np.dtype(order + ("f4" if msg.encoding == "32FC1" else "u2"))
    shape = (msg.height, msg.width)
    z = np.ndarray(shape, dtype=dtype, buffer=msg.data, strides=(msg.step, dtype.itemsize))
    return z.astype(np.float32) * (1 if msg.encoding == "32FC1" else .001)


def capture_data(phase):
    """Извлечь кадры с общими штампами и синхронизировать три потока поз."""
    import cv2

    from rosbag_convert.bag_reader import (
        _decode_image, _pose_to_matrix, open_bag, read_camera_info, read_odometry, stamp_to_ns, typestore_for,
    )
    from rosbag_convert.sync import associate_by_stamp

    path = run_path(phase)
    status = read(path.parent.parent / "status.json")
    if status["status"] != "passed" or not status["route_completed"]:
        raise RuntimeError(f"Незавершённый проезд: {path}")
    sensor = path / "sensors.bag"
    intr = read_camera_info(sensor, "/uirs/front_camera/camera_info")
    measure_depth = phase in ("survey", "eval")
    stride_ns = 600_000_000 if phase == "survey" else 1_500_000_000
    motions = read(path.parent.parent / "motion-evaluation-only.json")
    # Время работы контроллера задаёт интервал съёмки, позы контроллера не используются.
    lower, upper = motions[0]["stamp"] - .1, motions[-1]["stamp"] + .1
    odom = read_odometry(sensor, "/odom")
    with open_bag(path / "ground_truth.bag") as reader:
        types = typestore_for(reader)
        gt_stream = []
        for conn, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic == GT]):
            msg = types.deserialize_ros1(raw, conn.msgtype)
            gt_stream.append((stamp_to_ns(msg.header) / 1e9, _pose_to_matrix(msg.pose.position, msg.pose.orientation)))
    gt_stream.sort(key=lambda row: row[0])
    gt_stamps = np.array([row[0] for row in gt_stream])
    gt_body = np.array([row[1] for row in gt_stream])
    out = OUT / phase
    out.mkdir(exist_ok=True)
    records, pending = [], {}
    last = -stride_ns
    with open_bag(sensor) as reader:
        streams = {c.topic for c in reader.connections}
        if GT in streams or (measure_depth and DEPTH not in streams):
            raise ValueError(f"Неверные потоки в {sensor}")
        types = typestore_for(reader)
        for conn, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic in (RGB, DEPTH)]):
            msg = types.deserialize_ros1(raw, conn.msgtype)
            stamp = stamp_to_ns(msg.header)
            if not lower <= stamp / 1e9 <= upper or stamp < last + stride_ns - 1_000:
                continue
            if not measure_depth and conn.topic == DEPTH:
                continue
            pending.setdefault(stamp, {})[conn.topic] = msg
            pair = pending[stamp]
            if RGB not in pair or (measure_depth and DEPTH not in pair):
                if len(pending) > 12:
                    pending.pop(min(pending))
                continue
            bgr = _decode_image(pair[RGB])
            if bgr.std() < 5:
                raise ValueError(f"Пустой RGB {phase} {stamp}")
            if measure_depth:
                depth = _depth(pair[DEPTH])
                if depth.shape != bgr.shape[:2] or np.mean(np.isfinite(depth) & (depth > 0)) < .1:
                    raise ValueError(f"Непригодная глубина {phase} {stamp}")
                np.save(out / f"{stamp}.npy", np.where(np.isfinite(depth) & (depth > 0), depth, 0))
            if not cv2.imwrite(str(out / f"{stamp}.png"), bgr):
                raise OSError(out / f"{stamp}.png")
            records.append(stamp)
            pending.clear()
            last = stamp
    if len(records) < 10:
        raise ValueError(f"Слишком мало кадров: {phase}, {len(records)}")
    s = np.array(records, dtype=np.int64)
    odom_pairs = dict(associate_by_stamp(s / 1e9, odom.stamps, .08))
    gt_pairs = dict(associate_by_stamp(s / 1e9, gt_stamps, .11))
    indices = sorted(odom_pairs.keys() & gt_pairs.keys())
    if len(indices) < .95 * len(s):
        raise ValueError(f"Синхронизировано только {len(indices)}/{len(s)} {phase}")
    extrinsic = camera_extrinsic(path)
    body = odom.poses[[odom_pairs[i] for i in indices]]
    gt = gt_body[[gt_pairs[i] for i in indices]] @ extrinsic
    np.savez_compressed(out / "inputs.npz", stamps=s[indices], k=calibration(intr), body=body,
                        body_from_optical=extrinsic, shape=[intr.width, intr.height])
    np.save(out / "evaluation-only-poses.npy", gt)
    print(phase, len(indices), "frames", round(float(s[indices[-1]] - s[indices[0]]) / 1e9, 1), "s", flush=True)


def models():
    from uirs.methods.local_features import XFeatExtractor
    from vpr_descriptor import CosPlaceExtractor

    weights = read(ROOT / ".lab/xfeat-assets.json")
    return (XFeatExtractor(ROOT / ".lab/sources/XFeat", Path(weights["weight"]), weights["sha256"],
                           max_keypoints=1024),
            CosPlaceExtractor(device="cpu"))


def observations(phase, xfeat, cosplace, indices=None):
    import cv2

    folder = OUT / phase
    with np.load(folder / "inputs.npz") as archive:
        data = dict(archive)
    if indices is not None:
        for key in ("stamps", "body"):
            data[key] = data[key][indices]
    rgb, features, descriptors = [], [], []
    for stamp in data["stamps"]:
        image = cv2.cvtColor(cv2.imread(str(folder / f"{stamp}.png")), cv2.COLOR_BGR2RGB)
        rgb.append(image)
        features.append(xfeat.extract(image))
        descriptors.append(cosplace.extract(image))
    data.update(rgb=rgb, features=features, descriptors=np.asarray(descriptors, dtype=np.float32))
    return data


def metric_pose(R, t):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = R, t.reshape(3)
    return matrix


def errors(estimated, truth):
    delta = np.linalg.solve(truth, estimated)
    return [float(np.linalg.norm(delta[:3, 3])),
            float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))]


def solver():
    from yacs.config import CfgNode
    from utils.pose_solver import PnPSolver

    with (LITE / "config/dataset/matterport3d.yaml").open() as stream:
        return PnPSolver(CfgNode.load_cfg(stream))


def match(xfeat, row, query):
    a, b = xfeat.model.match(row["descriptors"], query["descriptors"])
    return row["keypoints"][a].numpy(), query["keypoints"][b].numpy()


def odometry_fusion(data, depths, xfeat):
    """Интегрировать последовательный RGB-D PnP, с колесной подстановкой при отказе."""
    estimate = data["body"] @ data["body_from_optical"]
    initial = estimate[0]
    odom_motions = np.linalg.solve(estimate[:-1], estimate[1:])
    geometry = solver()
    poses = [initial]
    accepted, ninliers = [], []
    for i, wheel in enumerate(odom_motions):
        a, b = match(xfeat, data["features"][i], data["features"][i + 1])
        R, t, count = geometry.estimate_pose(a, b, data["k"], data["k"], depths[i])
        step = wheel
        usable = False
        if count >= 30:
            candidate = np.linalg.inv(metric_pose(R, t))
            direction_error, angle = errors(candidate, wheel)
            usable = direction_error <= .23 and angle <= 14.
            if usable:
                step = candidate
        accepted.append(usable)
        ninliers.append(count)
        poses.append(poses[-1] @ step)
    return np.asarray(poses), estimate, accepted, ninliers


def planar_camera_poses(poses, body_from_optical):
    """Применить кинематическое ограничение плоскости к относительным шагам базы."""
    optical_from_body = np.linalg.inv(body_from_optical)
    body = [poses[0] @ optical_from_body]
    for step in np.linalg.solve(poses[:-1], poses[1:]):
        relative = body_from_optical @ step @ optical_from_body
        yaw = math.atan2(relative[1, 0], relative[0, 0])
        planar = np.eye(4)
        planar[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
        planar[:2, 3] = relative[:2, 3]
        body.append(body[-1] @ planar)
    return np.asarray(body) @ body_from_optical


def export_map(directory, data, selected, poses, depths, *, chain):
    import cv2

    from rosbag_convert.bag_reader import Intrinsics
    from rosbag_convert.map_writer import Frame, frame_name, write_image, write_submap_metadata

    directory.mkdir(exist_ok=True, parents=True)
    k = data["k"]
    intr = Intrinsics(k[0, 0], k[1, 1], k[0, 2], k[1, 2], *data["shape"])
    frames = [Frame(frame_name(j), int(data["stamps"][i]), poses[i], data["body"][i])
              for j, i in enumerate(selected)]
    write_submap_metadata(directory, frames, intr, anchor_to_first_body=False)
    # Присваиваем входному формату технический дубль поз карты. Истинных поз в каталоге нет.
    (directory / "poses_abs_gt.txt").unlink()
    for layer in ("covis",) if chain else ("covis", "trav", "odom"):
        (directory / f"edges_{layer}.txt").write_text("")
    with (directory / "database_descriptors.txt").open("w") as descriptors:
        for i, frame in zip(selected, frames, strict=True):
            jpg = cv2.cvtColor(data["rgb"][i], cv2.COLOR_RGB2BGR)
            write_image(directory, frame.name, jpg, jpeg_quality=98)
            descriptors.write(frame.name + " " + " ".join(f"{v:.9g}" for v in data["descriptors"][i]) + "\n")
            if depths is not None:
                mm = np.round(np.clip(depths[i], 0, 65.5) * 1000).astype(np.uint16)
                if not cv2.imwrite(str(directory / frame.name.replace("color.jpg", "depth.png")), mm):
                    raise OSError(frame.name)


def build_map():
    """Запустить авторский выбор ключевых кадров и построитель графа OpenNavMap."""
    from rosbag_convert.keyframes import select_keyframes

    xfeat, cosplace = models()
    survey = observations("survey", xfeat, cosplace)
    depths = np.stack([np.load(OUT / "survey" / f"{stamp}.npy") for stamp in survey["stamps"]])
    raw_poses, wheel, used, inliers = odometry_fusion(survey, depths, xfeat)
    keyframes = select_keyframes(raw_poses, trans_thresh_m=.45, rot_thresh_deg=22.5)
    poses = planar_camera_poses(raw_poses, survey["body_from_optical"])
    export_map(OUT / "map", survey, keyframes, poses, depths, chain=True)
    stats = {"survey_frames": len(poses), "keyframes": len(keyframes),
             "visual_steps": int(sum(used)), "wheel_only_steps": len(used) - int(sum(used)),
             "step_inliers": inliers}
    np.savez_compressed(OUT / "map-poses.npz", poses=poses, raw_poses=raw_poses, wheel=wheel, keyframes=keyframes)
    measure_graph(stats)


def measure_graph(stats):
    from gen_covis_trav_edges import SUFF_EDGE_THRESH, process_map

    process_map(argparse.Namespace(dataset_dir=OUT, scenes=["map"], output=OUT / "open-nav-map",
                                    image_size=(320, 240), device="cpu", matcher="xfeat", n_kpts=2048))
    author = OUT / "open-nav-map"
    pairs = read(author / "pair_results.json")
    failed = [row for row in pairs if row[2] is None]
    confirmed = {(a, b) for a, b, n, *_ in pairs if n is not None and n > SUFF_EDGE_THRESH}
    with (OUT / "map/edges_covis.txt").open("w") as stream:
        for line in (author / "edges_covis.txt").read_text().splitlines():
            if tuple(map(int, line.split()[:2])) in confirmed:
                stream.write(line + "\n")
    stats.update(pair_trials=len(pairs), solver_failures=failed, covis=len(confirmed),
                 covis_nonconsecutive=sum(b-a > 1 for a, b in confirmed), physical=stats["keyframes"] - 1)
    write_json(OUT / "map-metrics.json", stats)


def pair_pose(model, geometry, reference, current, depth, k_ref, k_query):
    a, b = match(model, reference, current)
    R, t, count = geometry.estimate_pose(a, b, k_ref, k_query, depth)
    return a, b, count, metric_pose(R, t) if count else None


def audit_pairs(phase, candidate_limit=None):
    """Сохранить измерения PnP по всем парам для исследования Top-K и ложных поз."""
    model, global_model = models()
    geometry = solver()
    with np.load(OUT / "map-poses.npz") as src:
        selected, ref_pose = src["keyframes"], src["poses"]
    reference = observations("survey", model, global_model, selected)
    query = observations(phase, model, global_model)
    similarities = query["descriptors"] @ reference["descriptors"].T
    candidates = np.argsort(-similarities, axis=1, kind="stable")[:, :candidate_limit]
    stamps = reference["stamps"]
    for phase1, data in (("survey", reference), (phase, query)):
        ids = data["stamps"]
        known = [sha(OUT / phase1 / f"{stamp}.png") for stamp in ids]
        if phase1 == "survey":
            ref_hashes = set(known)
        elif ref_hashes & set(known):
            raise ValueError("RGB кадры карты и запроса совпадают")
    ref_truth = np.load(OUT / "survey/evaluation-only-poses.npy")[selected]
    query_truth = np.load(OUT / phase / "evaluation-only-poses.npy")
    align = ref_pose[0] @ np.linalg.inv(np.load(OUT / "survey/evaluation-only-poses.npy")[0])
    depths = [np.load(OUT / "survey" / f"{stamp}.npy") for stamp in stamps]
    inliers = np.zeros((len(query_truth), len(selected)), dtype=np.int32)
    metric = np.full((*inliers.shape, 2), np.inf)
    world = np.full_like(metric, np.inf)
    relative = np.full((*inliers.shape, 4, 4), np.nan, dtype=np.float32)
    started = time.monotonic()
    for i, feature in enumerate(query["features"]):
        for j in candidates[i] if candidate_limit is not None else range(len(selected)):
            ref = selected[j]
            _, _, count, transform = pair_pose(model, geometry, reference["features"][j], feature,
                                             depths[j], reference["k"], query["k"])
            inliers[i, j] = count
            if transform is not None:
                relative[i, j] = transform
                metric[i, j] = errors(transform, np.linalg.solve(query_truth[i], ref_truth[j]))
                world[i, j] = errors(ref_pose[ref] @ np.linalg.inv(transform), align @ query_truth[i])
        if (i + 1) % 25 == 0:
            print(phase, i + 1, len(query_truth), flush=True)
    np.savez_compressed(OUT / f"pairs-{phase}.npz", similarities=similarities,
                        inliers=inliers, relative_error=metric, absolute_error=world, relative_pose=relative,
                        seconds=time.monotonic() - started)
    return reference, query


def select_map():
    """Зафиксировать карты одинакового бюджета, используя только проход разработки."""
    from uirs.research.keyviews import greedy_cover
    from uirs.research.localization_coverage import exact_cover, greedy_retrieval

    path = OUT / "pairs-dev.npz"
    with np.load(path) as a:
        scores, accepted = a["similarities"], a["inliers"] >= MIN_INLIERS
        correct = accepted & (a["relative_error"] <= TOLERANCE).all(axis=2)
    rows, cols = scores.shape
    size = cols // 2
    gate = np.zeros_like(correct)
    np.put_along_axis(gate, np.argsort(-scores, axis=1, kind="stable")[:, :TOP_K], True, axis=1)
    graph = {str(i): set() for i in range(cols)}
    for line in (OUT / "map/edges_covis.txt").read_text().splitlines():
        a, b = line.split()[:2]
        graph[a].add(b)
        graph[b].add(a)
    dominated, _ = greedy_cover(graph, size)
    covis = [int(i) for i in dominated]
    covis += [i for i in range(cols) if i not in covis][:size - len(covis)]
    sets = {"uniform": np.rint(np.linspace(0, cols - 1, size)).astype(int).tolist(),
            "covis": sorted(covis), "max-geometry": exact_cover(correct, size),
            "max-top3": exact_cover(correct & gate, size),
            "retrieval-greedy": sorted(greedy_retrieval(scores, accepted, correct, size, TOP_K)),
            "full": list(range(cols))}
    sets["set-cover"] = exact_cover(correct)
    sets["set-cover-top3"] = exact_cover(correct & gate)
    write_json(OUT / "selection.json", {"geometry_coverable": int(correct.any(axis=1).sum()),
        "top3_coverable": int((correct & gate).any(axis=1).sum()), "dev_frames": rows,
        "pair_data_sha256": sha(path), "covis_sha256": sha(OUT / "map/edges_covis.txt"),
        "map_poses_sha256": sha(OUT / "map-poses.npz"), "budget": size, "maps": sets})


def diagnostic_match(model, geometry, ref, query, depth, k_ref, k_query):
    """Пометить согласованные точки по репроекции итоговой позы PnP."""
    import cv2

    a, b, _, transform = pair_pose(model, geometry, ref, query, depth, k_ref, k_query)
    if transform is None:
        return {"a": a.tolist(), "b": b.tolist(), "inlier": [False] * len(a)}
    pixels = a.astype(int)
    z = depth[pixels[:, 1], pixels[:, 0]]
    points = (np.c_[pixels, np.ones(len(a))] @ np.linalg.inv(k_ref).T) * z[:, None]
    xyz = points @ transform[:3, :3].T + transform[:3, 3]
    projected = xyz @ k_query.T
    valid = (xyz[:, 2] > 0) & (z > 0)
    residual = np.full(len(a), np.inf)
    residual[valid] = np.linalg.norm(projected[valid, :2] / projected[valid, 2:3] - b[valid], axis=1)
    inlier = residual <= 3.
    result = {"a": a.round(2).tolist(), "b": b.round(2).tolist(), "inlier": inlier.tolist()}
    if inlier.sum() >= 4:
        singular = np.linalg.svd(points[inlier] - points[inlier].mean(axis=0), compute_uv=False)
        result["support"] = {
            "inlier_area_hull_px2": float(cv2.contourArea(cv2.convexHull(b[inlier].astype(np.float32)))),
            "plane_ratio": float(singular[-1] / max(singular[0], 1e-8)),
            "median_residual_px": float(np.median(residual[inlier])),
        }
    return result


def localization():
    from uirs.research.localization_coverage import shortlist

    frozen = OUT / "selection.json"
    frozen_hash = sha(frozen)
    choice = read(frozen)
    if choice["pair_data_sha256"] != sha(OUT / "pairs-dev.npz"):
        raise ValueError("Исходные пары разработки изменились")
    if choice.get("covis_sha256") != sha(OUT / "map/edges_covis.txt") or (
        choice.get("map_poses_sha256") != sha(OUT / "map-poses.npz")
    ):
        raise ValueError("Исходная карта изменилась после отбора")
    dev = np.load(OUT / "dev/inputs.npz")["stamps"]
    evaluation = np.load(OUT / "eval/inputs.npz")["stamps"]
    if {sha(OUT / "dev" / f"{t}.png") for t in dev} & {sha(OUT / "eval" / f"{t}.png") for t in evaluation}:
        raise ValueError("Разработка и оценка имеют одинаковый RGB")
    ref, query = audit_pairs("eval")
    if sha(frozen) != frozen_hash:
        raise RuntimeError("Карты изменились во время оценки")
    with np.load(OUT / "pairs-eval.npz") as a:
        score, inliers = a["similarities"], a["inliers"]
        relative, absolute, solutions = a["relative_error"], a["absolute_error"], a["relative_pose"]
    accepted = inliers >= MIN_INLIERS
    correct = accepted & (relative <= TOLERANCE).all(axis=2)
    metric_correct = accepted & (absolute <= TOLERANCE).all(axis=2)
    metrics = {}
    for name, ids in choice["maps"].items():
        local = shortlist(score, accepted, correct, ids, TOP_K)
        world = shortlist(score, accepted, metric_correct, ids, TOP_K)
        metrics[name] = {"cameras": len(ids), "correct_relative": int((local == 2).sum()),
                         "correct_global": int((world == 2).sum()), "wrong_global": int((world == 1).sum()),
                         "reject": int((world == 0).sum())}
    chosen = sorted(choice["maps"]["max-top3"])
    order = np.asarray(chosen)[np.argsort(-score[:, chosen], axis=1, kind="stable")[:, :TOP_K]]
    sweep = {}
    for threshold in (12, 20, 30, 50):
        admitted = inliers >= threshold
        out_relative = shortlist(score, admitted, correct, chosen, TOP_K)
        out_global = shortlist(score, admitted, metric_correct, chosen, TOP_K)
        sweep[str(threshold)] = {
            "correct_relative": int((out_relative == 2).sum()), "false_relative": int((out_relative == 1).sum()),
            "correct_global": int((out_global == 2).sum()), "wrong_global": int((out_global == 1).sum()),
            "reject": int((out_global == 0).sum()),
        }
    with np.load(OUT / "map-poses.npz") as map_data:
        selected, ref_pose = map_data["keyframes"], map_data["poses"]
    ref_truth = np.load(OUT / "survey/evaluation-only-poses.npy")
    align = ref_pose[0] @ np.linalg.inv(ref_truth[0])
    truth_world = align @ np.load(OUT / "eval/evaluation-only-poses.npy")
    geometry = solver()
    model, _ = models()
    tracks, groups, examples = [], collections.defaultdict(list), []
    map_error_only = 0
    for i, top in enumerate(order):
        candidates = [{"id": int(j), "cosine": float(score[i, j]), "inliers": int(inliers[i,j])} for j in top]
        first = next((int(j) for j in top if accepted[i,j]), None)
        diagnostic = int(top[0]) if first is None else first
        index = selected[diagnostic]
        depth = np.load(OUT / "survey" / f"{ref['stamps'][diagnostic]}.npy")
        pose = None if first is None else ref_pose[index] @ np.linalg.inv(solutions[i, first])
        pairs = diagnostic_match(model, geometry, ref["features"][diagnostic], query["features"][i],
                                 depth, ref["k"], query["k"])
        if first is not None:
            label = "relative_correct" if correct[i, first] else "relative_false"
            map_error_only += int(correct[i, first] and not metric_correct[i, first])
            if "support" in pairs:
                groups[label].append(pairs["support"])
            if not correct[i, first]:
                examples.append({"observation": i, "stamp": int(query["stamps"][i]), "reference": first,
                                 "pnp_inliers": int(inliers[i, first]), "cosine": float(score[i, first]),
                                 "relative_error_m_deg": relative[i, first].tolist(),
                                 "support": pairs.get("support")})
        tracks.append({"stamp": int(query["stamps"][i]), "candidates": candidates, "used": first,
                       "pose": None if pose is None else pose.tolist(), "diagnostic_id": diagnostic,
                       "error": None if first is None else absolute[i, first].tolist(),
                       "relative_error": None if first is None else relative[i, first].tolist(),
                       "pairs": pairs})
    write_json(OUT / "localization.json", tracks)
    np.save(OUT / "eval/diagnostic-world-aligned.npy", truth_world)
    write_json(OUT / "results.json", {"frames": len(query["stamps"]), "frozen_map_sha256": frozen_hash,
        "pnpransac_accepted_pairs": int(accepted.sum()), "false_relative_pairs": int((accepted & ~correct).sum()),
        "false_with_30_inliers": int(((inliers >= 30) & ~correct).sum()),
        "globally_wrong_with_correct_relative_pose": map_error_only,
        "threshold_sweep": sweep,
        "strongest_false_matches": sorted(examples, key=lambda a: -a["pnp_inliers"])[:8],
        "methods": metrics,
        "median_reprojection_support": {name: {"n": len(values), **{
            key: float(np.median([row[key] for row in values])) for key in values[0]}}
            for name, values in groups.items()}})


def native(sensor):
    """Запустить штатный LiteVLoc на выбранной карте с RGB или RGB-D запросом."""
    import runpy
    import cv2

    from rosbag_convert.bag_reader import Intrinsics
    from rosbag_convert.map_writer import Frame, frame_name
    from lab_litevloc import write_query_metadata

    chosen = sorted(read(OUT / "selection.json")["maps"]["max-top3"])
    index = {old: new for new, old in enumerate(chosen)}
    source = OUT / "map"
    dst = OUT / "native-map"
    dst.mkdir(exist_ok=True)
    (dst / "seq").mkdir(exist_ok=True)
    for name in ("poses.txt", "intrinsics.txt", "timestamps.txt", "gps_data.txt", "database_descriptors.txt"):
        lines = (source / name).read_text().splitlines()
        (dst / name).write_text("".join(f"{frame_name(new)} {lines[old].split(maxsplit=1)[1]}\n"
                                       for old, new in index.items()))
    for old, new in index.items():
        for suffix in ("color.jpg", "depth.png"):
            shutil.copyfile(source / f"seq/{old:06d}.{suffix}", dst / f"seq/{new:06d}.{suffix}")
    for layer in ("odom", "trav", "covis"):
        edges = [line.split() for line in (source / f"edges_{layer}.txt").read_text().splitlines()]
        (dst / f"edges_{layer}.txt").write_text("".join(
            f"{index[int(a)]} {index[int(b)]} {w}\n" for a, b, w in edges if int(a) in index and int(b) in index))
    query = OUT / f"native-query-{sensor}"
    (query / "seq").mkdir(parents=True, exist_ok=True)
    from vpr_descriptor import CosPlaceExtractor

    cosplace = CosPlaceExtractor(device="cpu")
    with np.load(OUT / "eval/inputs.npz") as data:
        k, (width, height) = data["k"], data["shape"]
        intr = Intrinsics(k[0, 0], k[1, 1], k[0, 2], k[1, 2], width, height)
        # Файл поз обязателен для CLI. Единичное преобразование служит заглушкой его встроенной оценки.
        frames = [Frame(frame_name(i), int(stamp), np.eye(4), np.eye(4))
                  for i, stamp in enumerate(data["stamps"])]
        write_query_metadata(query, frames, intr)
        with (query / "database_descriptors.txt").open("w") as f:
            for frame in frames:
                image = cv2.imread(str(OUT / "eval" / f"{frame.stamp_ns}.png"))
                desc = cosplace.extract(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                cv2.imwrite(str(query / frame.name), image, [cv2.IMWRITE_JPEG_QUALITY, 98])
                if sensor == "rgbd":
                    depth = np.load(OUT / "eval" / f"{frame.stamp_ns}.npy")
                    mm = np.round(np.clip(depth, 0, 65.5) * 1000).astype(np.uint16)
                    cv2.imwrite(str(query / frame.name.replace("color.jpg", "depth.png")), mm)
                f.write(frame.name + " " + " ".join(f"{v:.9g}" for v in desc) + "\n")
    entry = LITE / "run_vloc_offline_rerun.py"
    sys.argv = [str(entry), "--map_path", str(dst), "--query_data_path", str(query),
                "--output_rrd", str(OUT / f"native-litevloc-{sensor}.rrd"),
                "--results_json", str(OUT / f"native-litevloc-{sensor}.json"),
                "--device", "cpu", "--mode", "reloc", "--img_matcher", "xfeat", "--pose_solver", "pnp",
                "--image_size", "320", "240", "--gv_min_inliers_nodepth", "30", "--gv_min_inliers", "30",
                "--config_pose_solver", str(LITE / "config/dataset/matterport3d.yaml")]
    runpy.run_path(str(entry), run_name="__main__")


def summarize():
    """Собрать результаты проверки, сохранив оценку за пределами локализатора."""
    data = read(OUT / "results.json")
    frozen = read(OUT / "selection.json")
    with np.load(OUT / "map-poses.npz") as a:
        map_poses, raw_poses, wheel, keyframes = a["poses"], a["raw_poses"], a["wheel"], a["keyframes"]
    gt = np.load(OUT / "survey/evaluation-only-poses.npy")
    alignment = map_poses[0] @ np.linalg.inv(gt[0])
    gt_map = alignment @ gt
    queries = np.load(OUT / "eval/diagnostic-world-aligned.npy")
    chosen = sorted(frozen["maps"]["max-top3"])
    tracks = []
    for phase in ("survey", "dev", "eval"):
        motion = read(run_path(phase).parent.parent / "motion-evaluation-only.json")
        xy = np.array([[row["x"], row["y"]] for row in motion])
        sensor = np.load(OUT / phase / "inputs.npz")
        tracks.append({
            "phase": phase, "frames": len(sensor["stamps"]),
            "duration_s": motion[-1]["stamp"] - motion[0]["stamp"],
            "distance_m": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
            "waypoints": int(motion[-1]["segment"]),
        })
    data["captures"] = tracks
    data["map"] = read(OUT / "map-metrics.json")
    data["map"]["median_error_m"] = {
        name: float(np.median(np.linalg.norm(poses[:, :3, 3] - gt_map[:, :3, 3], axis=1)))
        for name, poses in (("rgbd_wheel_planar", map_poses), ("rgbd_wheel_se3", raw_poses), ("wheel", wheel))
    }
    keyframe_ns = np.load(OUT / "survey/inputs.npz")["stamps"][keyframes]
    covis_edges = [line.split()[:2] for line in (OUT / "map/edges_covis.txt").read_text().splitlines()]
    data["map"]["long_gap_covis"] = sum(
        bool(keyframe_ns[int(b)] - keyframe_ns[int(a)] > 15e9) for a, b in covis_edges
    )
    data["set_cover"] = {key: len(frozen["maps"][key]) for key in ("set-cover", "set-cover-top3")}
    data["set_cover"].update(coverable=frozen["geometry_coverable"],
                             coverable_top3=frozen["top3_coverable"], dev_frames=frozen["dev_frames"])
    data["litevloc"] = {}
    for sensor in ("rgb", "rgbd"):
        path = OUT / f"native-litevloc-{sensor}.json"
        if not path.exists():
            continue
        records = read(path)["records"]
        position_errors = [float(np.linalg.norm(np.array(rec["est_trans"]) - query[:3, 3]))
                           for rec, query in zip(records, queries, strict=True) if rec["localized"]]
        verified = [(chosen[rec["verified_global_node"]], query) for rec, query in
                    zip(records, queries, strict=True) if rec["vpr_verified"]]
        verified_errors = [float(np.linalg.norm(gt_map[keyframes[cam], :3, 3] - query[:3, 3]))
                           for cam, query in verified]
        data["litevloc"][sensor] = {
            "verified": len(verified), "keyframe_within_1.5m": sum(x <= 1.5 for x in verified_errors),
            "metric_poses": len(position_errors), "metric_within_0.5m": sum(x <= .5 for x in position_errors),
            "position_median_m": float(np.median(position_errors)) if position_errors else None,
        }
    write_json(OUT / "summary.json", data)


def main():
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("survey", "dev", "eval", "graph", "map", "select", "localize", "native", "summary"))
    parser.add_argument("--sensor", choices=("rgb", "rgbd"), default="rgb")
    args = parser.parse_args()
    stage = args.stage
    os.environ.setdefault("UIRS_LITEVLOC_COSPLACE_ONLY", "1")
    os.environ.setdefault("HF_HOME", str(WORK / "hf"))
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    upstream_paths()
    sys.path.insert(0, str(UPSTREAM / "litevloc_code/topo"))
    if stage in ("survey", "dev", "eval", "graph"):
        apply_author_patch("OpenNavMap", "author-rosbags.patch")
        capture_data(stage)
        if stage == "graph":
            audit_pairs(stage, candidate_limit=5)
    elif stage == "map":
        apply_author_patch("OpenNavMap", "author-graph.patch")
        build_map()
    elif stage == "select":
        audit_pairs("dev")
        select_map()
    elif stage == "localize":
        localization()
    elif stage == "native":
        native(args.sensor)
    else:
        summarize()


if __name__ == "__main__":
    main()
