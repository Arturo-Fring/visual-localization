#!/usr/bin/env python3
"""Запуск авторского OpenNavMap на уже записанных открытых обследованиях."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from lab_litevloc import ROOT, UPSTREAM, WORK, camera_extrinsic, read, route, upstream_paths

LAB = ROOT / ".lab"
OUT = LAB / "opennavmap"
HOUSE = {
    "map": (LAB / "datasets/house-sequences-v1", "reference"),
    "query": (LAB / "replay/development-input", "query"),
}
ESTIMATOR = UPSTREAM / "pose_estimation_models"
MAST3R = ESTIMATOR / "estimator/third_party/mast3r"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def odometry(session, frames):
    """Поза базы из записанного колёсного одометра на момент RGB."""
    trace = np.loadtxt(session / "derived/odom.csv", delimiter=",", skiprows=1, usecols=range(4))
    stamps = np.array([row["stamp"] for row in frames])
    hi = np.searchsorted(trace[:, 0], stamps).clip(1, len(trace) - 1)
    lo = hi - 1
    idx = np.where(stamps - trace[lo, 0] <= trace[hi, 0] - stamps, lo, hi)
    synced = trace[idx]
    max_dt = float(np.max(np.abs(synced[:, 0] - stamps)))
    if max_dt > 0.02:
        raise ValueError(f"{split}: одометрия отстоит от RGB на {max_dt:.3f} с")
    body = np.repeat(np.eye(4)[None], len(frames), axis=0)
    body[:, :2, 3] = synced[:, 1:3]
    body[:, :3, :3] = Rotation.from_euler("z", synced[:, 3:4]).as_matrix()
    return body, max_dt


def house_source(kind, selected, poses, local):
    from rosbag_convert.map_writer import Frame, frame_name

    data, split = HOUSE[kind]
    images, _, body_gt, camera_gt, intr = route(data, split)
    body = body_gt
    camera = camera_gt
    max_dt = None
    if poses == "odom":
        session = Path(read(data / f"{split}.json")["session"])
        body, max_dt = odometry(session, images)
        camera = body @ camera_extrinsic(session)
    by_id = {row["id"]: i for i, row in enumerate(images)}
    cache = WORK / "small-house"
    index = read(cache / "index.json")[kind]
    descriptors = dict(line.split(maxsplit=1) for line in
                       (cache / kind / "database_descriptors.txt").read_text().splitlines())
    rank = [by_id[index[i]["id"]] for i in selected]
    origin = np.linalg.inv(body[rank[0]]) if local else np.eye(4)
    rows = []
    for j, (i, ref) in enumerate(zip(rank, selected, strict=True)):
        source = cache / kind / index[ref]["key"]
        frame = Frame(frame_name(j), round(images[i]["stamp"] * 1e9), origin @ camera[i], origin @ body[i])
        rows.append((frame, camera_gt[i], source, None, descriptors[index[ref]["key"]], images[i]["id"]))
    return rows, intr, max_dt


def bookstore_source():
    import cv2
    from rosbag_convert.bag_reader import Intrinsics
    from rosbag_convert.map_writer import Frame, frame_name
    from vpr_descriptor import CosPlaceExtractor

    extractor = CosPlaceExtractor(device="cpu")
    root = LAB / "revision/bookstore-dataset"
    rows = []
    for split, indices in (
        ("reference", [8 * p + h for p in range(6) for h in (1, 3, 5, 7)]),
        ("query", range(12)),
    ):
        capture = root / f"{split}-capture"
        config = read(capture / "camera.json")
        k = config["K"]
        intr = Intrinsics(k[0], k[4], k[2], k[5], config["width"], config["height"])
        images = read(capture / "observations.json")
        # Шкалы времени независимых записей не синхронизированы.
        offset = 0 if not rows else rows[-1][0].stamp_ns + 10**9 - images[indices[0]]["stamp_ns"]
        for i in indices:
            image = images[i]
            gt = np.array(read(capture / "evaluation" / f"{image['id']}.json")["T_world_optical"])
            frame = Frame(frame_name(len(rows)), image["stamp_ns"] + offset, gt, gt)
            rgb = Path(image["rgb"])
            vector = extractor.extract(cv2.cvtColor(cv2.imread(str(rgb)), cv2.COLOR_BGR2RGB))
            descriptor = " ".join(f"{value:.9g}" for value in vector)
            rows.append((frame, gt, rgb, Path(image["depth"]), descriptor, image["id"]))
    return rows, intr, None


def write_map(out, rows, intr, driven):
    """Переиспользовать формат автора, записать рёбра подтверждённого проезда."""
    import cv2
    from rosbag_convert.map_writer import w2c_row, write_image, write_submap_metadata

    write_submap_metadata(out, [row[0] for row in rows], intr, anchor_to_first_body=False)
    (out / "edges_covis.txt").write_text("")
    if not driven:
        for layer in ("odom", "trav"):
            (out / f"edges_{layer}.txt").write_text("")
    with (out / "poses_abs_gt.txt").open("w") as truth, (
        out / "database_descriptors.txt"
    ).open("w") as descriptors:
        for frame, gt, rgb, depth, desc, _ in rows:
            truth.write(f"{frame.name} " + " ".join(f"{v:.8f}" for v in w2c_row(gt)) + "\n")
            descriptors.write(f"{frame.name} {desc}\n")
            target = out / frame.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if rgb.suffix == ".jpg":
                shutil.copyfile(rgb, target)
            else:
                write_image(out, frame.name, cv2.imread(str(rgb)), jpeg_quality=98)
            if depth:
                z = np.load(depth)
                mm = np.rint(np.where(np.isfinite(z) & (z > 0) & (z < 65), z * 1000, 0))
                target = out / frame.name.replace("color.jpg", "depth.png")
                if not cv2.imwrite(str(target), mm.astype(np.uint16)):
                    raise OSError(target)
    save_json(out / "observations.json", [row[-1] for row in rows])
    write_missing_iqa(out)


def write_missing_iqa(map_dir):
    """Штатный писатель требует числового значения даже при выключенном IQA."""
    iqa = map_dir / "iqa_data.txt"
    if not iqa.exists():
        names = [line.split()[0] for line in (map_dir / "timestamps.txt").read_text().splitlines()]
        iqa.write_text("".join(f"{name} nan\n" for name in names))


def graph(out, data, driven, groups, matcher, max_dt):
    from gen_covis_trav_edges import MAX_COVIS_DISTANCE, SUFF_EDGE_THRESH, process_map
    from map_manager import load_map
    from visualization.map_rerun_viz import visualize_map

    rows, intr, _ = data
    final = out / "map"
    write_map(final, rows, intr, driven)
    native = out / "author"
    start = time.perf_counter()
    process_map(argparse.Namespace(
        dataset_dir=out, scenes=["map"], output=native, image_size=(320, 240),
        device="cpu", matcher=matcher, n_kpts=2048,
    ))
    elapsed = time.perf_counter() - start
    pairs = read(native / "pair_results.json")
    failures = [row for row in pairs if row[2] is None]
    if failures:
        raise RuntimeError(f"{out.name}: {len(failures)} ошибок сопоставления, первая {failures[0]}")
    verified = {(a, b) for a, b, count in pairs if count > SUFF_EDGE_THRESH}
    raw = (native / "edges_covis.txt").read_text().splitlines()
    (final / "edges_covis.txt").write_text("".join(
        line + "\n" for line in raw if tuple(map(int, line.split()[:2])) in verified
    ))
    if len((final / "edges_covis.txt").read_text().splitlines()) != len(verified):
        raise RuntimeError("Число подтверждённых рёбер не совпадает с графом автора")
    visualize_map(load_map(final), out / "map.rrd")
    # Истинные позы используются здесь для разбиения результатов по разнице ракурса.
    optical = np.array([row[1][:3, 2] for row in rows])
    truth_xy = np.array([row[1][:2, 3] for row in rows])
    by_angle = {k: {"tested": 0, "verified": 0} for k in ("0–45°", "45–120°", "120–180°")}
    by_angle_near = {k: dict(v) for k, v in by_angle.items()}
    cross = []
    for a, b, count in pairs:
        angle = np.degrees(np.arccos(np.clip(optical[a] @ optical[b], -1, 1)))
        label = "0–45°" if angle < 45 else "45–120°" if angle < 120 else "120–180°"
        by_angle[label]["tested"] += 1
        by_angle[label]["verified"] += (a, b) in verified
        if np.linalg.norm(truth_xy[a] - truth_xy[b]) <= 0.6:
            by_angle_near[label]["tested"] += 1
            by_angle_near[label]["verified"] += (a, b) in verified
        if a in groups[0] and b in groups[1]:
            cross.append([a, b, count])
    result = {
        "nodes": len(rows), "pairs": len(pairs), "author_covis": len(raw), "verified": len(verified),
        "verified_nonadjacent": sum(b - a > 1 for a, b in verified),
        "author_trav": len((native / "edges_trav.txt").read_text().splitlines()),
        "recorded_trav": len((final / "edges_trav.txt").read_text().splitlines()),
        "between_visits": {"tested": len(cross), "verified": [p for p in cross if tuple(p[:2]) in verified]},
        "by_optical_angle": by_angle, "by_optical_angle_within_0.6m": by_angle_near,
        "max_odom_time_error_s": max_dt, "wall_time_s": round(elapsed, 2),
        "matcher": matcher, "keypoint_limit": 2048, "resized_wh": [320, 240],
        "faiss_sq_distance_limit_m2": MAX_COVIS_DISTANCE, "strict_inliers_threshold": SUFF_EDGE_THRESH,
        "observation_ids": [row[-1] for row in rows],
    }
    save_json(out / "results.json", result)
    print(out, {k: result[k] for k in ("nodes", "pairs", "verified", "verified_nonadjacent")}, flush=True)


def unknown():
    """Проверить смысл старой оценки unknown по открытым меткам и свободному пространству."""
    refs = read(HOUSE["map"][0] / "evaluation/reference.json")["labels"]
    queries = read(HOUSE["query"][0] / "evaluation/query.json")["labels"]
    grid = np.load(LAB / "revision/house-map/free_space2d.npz")
    ref = np.array([(row["x"], row["y"]) for row in refs])
    xy = np.array([(row["x"], row["y"]) for row in queries])
    start, vec = ref[:-1], np.diff(ref, axis=0)
    rel = xy[:, None] - start
    denom = np.einsum("ij,ij->i", vec, vec)
    fraction = (np.einsum("nij,ij->ni", rel, vec) / np.maximum(denom, 1e-20)).clip(0, 1)
    distance = np.linalg.norm(rel - fraction[:, :, None] * vec, axis=2).min(axis=1)
    ij = np.floor(xy / grid["resolution_m"]).astype(int) - grid["origin_xy_cell"]
    indices = [i for i, row in enumerate(queries) if row["place"] == "unknown"]
    data = []
    for i in indices:
        x, y = ij[i]
        state = grid["state"]
        cell = int(state[y, x]) if 0 <= y < state.shape[0] and 0 <= x < state.shape[1] else None
        data.append({"frame": i, "id": queries[i]["id"], "xy_m": xy[i].tolist(),
                     "cell_state": cell, "nearest_reference_track_m": round(float(distance[i]), 4)})
    slices = np.split(indices, np.where(np.diff(indices) != 1)[0] + 1)
    intervals = []
    for span in slices:
        lo, hi = int(span[0]), int(span[-1])
        before = queries[lo - 1]["place"] if lo else None
        after = queries[hi + 1]["place"] if hi < len(queries) - 1 else None
        intervals.append({"start": lo, "end": hi, "place_before": before, "place_after": after,
                          "between_distinct_places": before is not None and after is not None and before != after})
    summary = {"total": len(queries), "unknown": len(data), "intervals": intervals,
               "cell_counts": {str(v): sum(row["cell_state"] == v for row in data) for v in (0, 1, 2, None)},
               "nearest_reference_track_m": np.quantile(distance[indices], [0, .5, 1]).round(4).tolist(),
               "grid_resolution_m": float(grid["resolution_m"]), "frames": data}
    save_json(OUT / "unknown.json", summary)
    print({k: v for k, v in summary.items() if k != "frames"}, flush=True)


def direction_control():
    """Проверить влияние порядка тех же RGB на штатный VPR-DP."""
    from utils.vpr_dp import PlaceRecognitionGraphSearch

    cache = WORK / "small-house"
    index = read(cache / "index.json")
    db = np.loadtxt(cache / "map/database_descriptors.txt", dtype=str)[:, 1:].astype(np.float32)
    queries = np.loadtxt(cache / "query/database_descriptors.txt", dtype=str)[:, 1:].astype(np.float32)
    truth = {
        kind: {row["id"]: np.array([row["x"], row["y"]])
               for row in read(path / "evaluation" / f"{split}.json")["labels"]}
        for kind, (path, split) in HOUSE.items()
    }
    matcher = PlaceRecognitionGraphSearch()
    matcher.initialize_model(db)
    result = {}
    for name, order in (("recorded", list(range(0, 29, 4))), ("reversed", list(range(28, -1, -4)))):
        path, score = matcher.match(queries[order])
        errors = []
        for db_row, query_row in path:
            db_id = index["map"][db_row]["id"]
            query_id = index["query"][order[query_row]]["id"]
            errors.append(float(np.linalg.norm(truth["map"][db_id] - truth["query"][query_id])))
        result[name] = {
            "reference_rows": [int(a) for a, _ in path], "query_indices": order,
            "vpr_dp_score": float(score), "xy_error_m": errors,
            "median_xy_error_m": float(np.median(errors)),
        }
    save_json(OUT / "direction-control.json", result)
    print(result, flush=True)


def apply_author_patch(checkout, filename):
    patch = ROOT / "configs/opennavmap" / filename
    repo = UPSTREAM / checkout
    if subprocess.run(["git", "apply", "--unidiff-zero", "--reverse", "--check", str(patch)], cwd=repo,
                      capture_output=True).returncode:
        subprocess.run(["git", "apply", "--unidiff-zero", str(patch)], cwd=repo, check=True)


def merge(poses, weights, matcher):
    """Запустить авторские VPR-DP, геометрическую проверку, MASt3R и GNC."""
    import torch

    torch.set_num_threads(int(os.environ.get("OPENNAVMAP_CPU_THREADS", "2")))
    for checkout, expected in (
        (ESTIMATOR, "a78dfddc7508434c4b4160c18c7e4ca9ba5ca461"),
        (MAST3R, "26263045598428aab671ad5d177a9a877c6b6dac"),
    ):
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        if rev != expected:
            raise ValueError(f"{checkout}: ожидалась ревизия {expected}, получена {rev}")
    if not all((weights / name).is_file() for name in ("config.json", "model.safetensors")):
        raise FileNotFoundError(f"Нужен локальный HF checkpoint MASt3R: {weights}")
    apply_author_patch("litevloc_code", "author-vpr-imports.patch")
    sys.path.insert(0, str(ESTIMATOR))
    from estimator.models.master import Mast3rEstimator
    from map_merge_pipeline import MergePipeline, parse_arguments, run_incremental_merge

    # Тот же официальный checkpoint в локальном HF-формате.
    Mast3rEstimator.model_path = str(weights)
    Mast3rEstimator.download_weights = staticmethod(lambda: None)
    base = OUT / f"house-{poses}/map"
    if not (base / "edges_covis.txt").is_file():
        raise FileNotFoundError(f"Сначала требуется эксперимент house-{poses}")
    write_missing_iqa(base)
    out = OUT / f"merge-{poses}"
    # Отдельная запись, короткий отрезок движения с камерой на запад.
    query = house_source("query", range(0, 29, 4), poses, local=True)
    reference_ids = set(read(base / "observations.json"))
    if reference_ids & {row[-1] for row in query[0]}:
        raise ValueError("Подкарты содержат одинаковые наблюдения")
    graph(out / "query", query, True, ((), ()), matcher, query[2])
    order = out / "submaps.txt"
    order.write_text(f"{base}\n{out / 'query/map'}\n")
    results = out / "author"
    journal = results / "rerun_viz/demo_events.jsonl"
    if journal.exists():
        journal.rename(journal.with_name(f"demo_events.{time.time_ns()}.jsonl"))
    args = parse_arguments([
        "--submap_list", str(order), "--result_dir", str(results), "--step_dir_style", "indexed",
        "--scene", "small-house", "--device", "cpu", "--image_size", "320", "240", "--rerun-viz",
        "--pose_estimation_method", "master", "--pgo_robust", "gnc_gm",
    ])
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", force=True)
    merger = MergePipeline(args, results)
    merger.init_vpr_match_model()
    merger.init_pose_estimator()
    run_incremental_merge(merger, args)


def evaluate_pose_errors(manager, start_index):
    """Согласовать координаты по первому эталону только для оценки."""
    from utils.utils_geom import convert_vec_to_matrix

    nodes = list(manager.covis.nodes.values())
    estimates = [convert_vec_to_matrix(n.trans, n.quat, "xyzw") for n in nodes]
    ground_truth = [convert_vec_to_matrix(n.trans_gt, n.quat_gt, "xyzw") for n in nodes]
    alignment = ground_truth[0] @ np.linalg.inv(estimates[0])
    errors = []
    for estimate, truth in zip(estimates[start_index:], ground_truth[start_index:], strict=True):
        error = np.linalg.solve(truth, alignment @ estimate)
        errors.append({
            "translation_m": float(np.linalg.norm(error[:3, 3])),
            "rotation_deg": float(np.degrees(Rotation.from_matrix(error[:3, :3]).magnitude())),
        })
    return errors


def read_merge_events(event_dir):
    events = [json.loads(row) for row in (event_dir / "demo_events.jsonl").read_text().splitlines()]
    start = max(i for i, event in enumerate(events) if event["event_type"] == "recording_started")
    events = events[start:]
    if events[-1]["event_type"] != "recording_finished":
        raise RuntimeError(f"Авторский запуск не завершён: {event_dir}")
    return events, start


def review_merge(poses):
    """Экспортировать исходы автора и геометрию с рёбрами записанных проездов."""
    from map_manager import load_map
    from visualization.map_merge_runtime_events_to_rerun import main as render_events
    from visualization.map_rerun_viz import visualize_map

    out = OUT / f"merge-{poses}"
    author = out / "author"
    event_dir = author / "rerun_viz"
    events, start = read_merge_events(event_dir)
    commit = next(event["payload"] for event in reversed(events) if event["event_type"] == "map_committed")
    ref = OUT / f"house-{poses}/map"
    ref_count = len(read(ref / "observations.json"))
    source = (author / "merge_finalmap").resolve(strict=True)
    map_dir = out / "map"
    shutil.copytree(source, map_dir, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("preds", "submap_disc_*"))
    for layer in ("odom", "trav"):
        edge_file = map_dir / f"edges_{layer}.txt"
        # Межсессионные связи автора сохраняются в covis и в исходной карте.
        edge_file.write_text("".join(
            line + "\n" for line in edge_file.read_text().splitlines()
            if not int(line.split()[0]) < ref_count <= int(line.split()[1])
        ))
    timestamps = map_dir / "timestamps.txt"
    entries = [line.split() for line in timestamps.read_text().splitlines()]
    shift = float(entries[ref_count - 1][1]) + 1 - float(entries[ref_count][1])
    timestamps.write_text("".join(
        f"{name} {float(stamp) + (shift if i >= ref_count else 0):.9f}\n"
        for i, (name, stamp) in enumerate(entries)
    ))
    manager = load_map(map_dir)
    visualize_map(manager, out / "map.rrd")
    evidence = {
        event_type: [e["payload"] for e in events if e["event_type"] == event_type]
        for event_type in ("vpr_candidate", "gv_candidate", "metric_localization_result", "pgo_before", "pgo_after")
    }
    evidence.update({
        "reference_ids": read(ref / "observations.json"),
        "query_ids": read(out / "query/map/observations.json"),
        "final_nodes": commit["num_final_covis_nodes"],
        "edges": {layer: len(edges) for layer, edges in commit["edges"].items()},
        "retained_loop_pairs": [pair for pair in commit["edges"]["covis"] if pair[0] < ref_count <= pair[1]],
        "query_pose_errors_after_reference_anchor_alignment": evaluate_pose_errors(manager, ref_count),
        "recorded_trav": len((map_dir / "edges_trav.txt").read_text().splitlines()),
    })
    save_json(out / "results.json", evidence)
    if start:
        # Старые запуски автора дописывали несколько сеансов в один журнал.
        clean = out / "rerun_viz"
        clean.mkdir(exist_ok=True)
        shutil.copyfile(event_dir / "metadata.json", clean / "metadata.json")
        link = clean / "artifacts"
        if not link.exists():
            link.symlink_to(event_dir / "artifacts", target_is_directory=True)
        (clean / "demo_events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
        event_dir = clean
    render_events(["--event-dir", str(event_dir), "--rerun-output", str(out / "merge.rrd")])
    print(out, {"nodes": evidence["final_nodes"], "loops": len(evidence["retained_loop_pairs"])}, flush=True)


def pgo_control(poses):
    """Повторить только авторский решатель на тех же измерениях MASt3R."""
    import gtsam
    from map_manager import load_map

    apply_author_patch("litevloc_code", "author-vpr-imports.patch")
    sys.path.insert(0, str(ESTIMATOR))
    from map_merge_pipeline import MergePipeline, PGO_GNC_BARC_PROB, PGO_INLIER_WEIGHT_THRESHOLD, parse_arguments
    from utils.gtsam_pose_graph import PoseGraph
    from visualization.map_rerun_viz import visualize_map

    out = OUT / f"merge-{poses}"
    args = parse_arguments([
        "--submap_list", str(out / "submaps.txt"), "--result_dir", str(out / "author"),
        "--device", "cpu", "--pgo_robust", "gnc_gm",
    ])
    ref = load_map(OUT / f"house-{poses}/map")
    query = load_map(out / "query/map")
    events, _ = read_merge_events(out / "author/rerun_viz")
    loops = [e["payload"] for e in events if e["event_type"] == "metric_edge_added"]
    edges = [(ref.odom.get_node(e["db_node_id"]), query.odom.get_node(e["query_node_id"]),
              np.array(e["relative_pose"]), e["conf"]) for e in loops]
    merger = MergePipeline(args, out)
    merger.id_offset = ref.get_max_node_id() + 1
    pg, _, loop_indices, loop_keys = merger.create_pose_graph_from_map(ref.odom, query.odom, edges)
    graph, original = pg.get_factor_graph(), pg.get_initial_estimate()
    known_inliers = sorted(set(range(graph.size())) - set(loop_indices))

    a, b, relative, _ = max(edges, key=lambda edge: edge[3])
    alignment = original.atPose3(a.id).compose(gtsam.Pose3(relative)).compose(
        original.atPose3(b.id + merger.id_offset).inverse()
    )
    seeded = gtsam.Values(original)
    for node in query.odom.nodes.values():
        key = node.id + merger.id_offset
        seeded.update(key, alignment.compose(original.atPose3(key)))

    # GNC-GM использует тот же граф, шумы, относительные позы и порог автора.
    result = {
        "seed_loop": [int(a.id), int(b.id + merger.id_offset)],
        "reference_input_translation_errors_m": [
            row["translation_m"] for row in evaluate_pose_errors(ref, 0)
        ],
        "variants": {},
    }
    for name, initial in (("native_gnc_gm", original), ("seeded_gnc_gm", seeded), ("native_lm", original)):
        if name == "native_lm":
            solved = PoseGraph.optimize_pose_graph_with_LM(graph, initial, verbose=False)
            weights = np.ones(graph.size())
        else:
            solved, weights = PoseGraph.optimize_pose_graph_with_GNC(
                graph, initial, known_inlier_indices=known_inliers, loss="GM", barc_prob=PGO_GNC_BARC_PROB,
            )
        map_dir = out / "map"
        manager = load_map(map_dir)
        manager.update_node_poses(solved)
        supported = {key: weights[index] for key, index in zip(loop_keys, loop_indices, strict=True)
                     if weights[index] >= PGO_INLIER_WEIGHT_THRESHOLD}
        result["variants"][name] = {
            "initial_factor_error": float(graph.error(initial)),
            "final_factor_error": float(graph.error(solved)),
            "query_pose_errors": evaluate_pose_errors(manager, merger.id_offset),
            "retained_loop_pairs": [list(map(int, key)) for key in supported],
        }
        if name == "seeded_gnc_gm":
            for first, second in loop_keys:
                a, b = manager.covis.get_node(first), manager.covis.get_node(second)
                if (first, second) not in supported:
                    a.edges.pop(second, None)
                    b.edges.pop(first, None)
                elif second not in a.edges:
                    manager.covis.add_edge_undirected(a, b, supported[first, second])
            visualize_map(manager, out / "pgo-seeded.rrd")
    save_json(out / "pgo-control.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=(
        "house-gt", "house-odom", "bookstore-gt", "unknown", "merge-gt", "merge-odom",
        "review-gt", "review-odom", "pgo-gt", "pgo-odom", "direction-control",
    ))
    parser.add_argument("--matcher", default="xfeat")
    parser.add_argument("--weights", type=Path, default=Path.home() / "workbench/model-lab/weights/mast3r")
    args = parser.parse_args()
    if args.experiment == "unknown":
        unknown()
        return
    os.environ["UIRS_LITEVLOC_COSPLACE_ONLY"] = "1"
    os.environ.setdefault("HF_HOME", str(WORK / "hf"))
    upstream_paths()
    sys.path.insert(0, str(UPSTREAM / "litevloc_code/topo"))
    if args.experiment == "direction-control":
        direction_control()
        return
    if args.experiment.startswith("review"):
        review_merge(args.experiment.split("-")[1])
        return
    if args.experiment.startswith("pgo"):
        pgo_control(args.experiment.split("-")[1])
        return
    apply_author_patch("OpenNavMap", "author-graph.patch")
    if args.experiment.startswith("merge"):
        merge(args.experiment.split("-")[1], args.weights.resolve(), args.matcher)
        return
    if args.experiment.startswith("house"):
        data = house_source("map", range(44), args.experiment.split("-")[1], local=False)
        groups = range(20), range(25, 44)
    else:
        data = bookstore_source()
        groups = range(24), range(24, 36)
    graph(OUT / args.experiment, data, args.experiment.startswith("house"), groups, args.matcher, data[2])


if __name__ == "__main__":
    main()
