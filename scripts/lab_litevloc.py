#!/usr/bin/env python3
"""Подготовить открытый маршрут Small House и запустить авторский LiteVLoc."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".lab/upstream"
WORK = ROOT / ".lab/litevloc"
REVISIONS = {
    "litevloc_code": "97b1a98a442a493c841a4a4effaa5c278575e14a",
    "OpenNavMap": "66a106832b121834662550a650389712f40aebde",
    "VPR-methods-evaluation": "11830386b49557a8f3317c899af7e9bd07bec7c5",
    "vismatch": "46b1a6f07e1f458e628e749756f61421e43d4582",
}
LITE = UPSTREAM / "litevloc_code/python"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def upstream_paths():
    """Подключить закреплённые авторские checkout и только CPU-профиль."""
    for name, revision in REVISIONS.items():
        cwd = UPSTREAM / name
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
        if actual != revision:
            raise ValueError(f"{name}: ожидалась ревизия {revision}, получена {actual}")
    sys.path[:0] = [str(LITE), str(UPSTREAM / "OpenNavMap/python"), str(UPSTREAM / "vismatch"),
                    str(UPSTREAM / "VPR-methods-evaluation"), str(ROOT)]
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.hub.set_dir(str(WORK / "torch/hub"))


def camera_extrinsic(session):
    """Получить позу оптической системы в системе базы из URDF записи."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    urdf = ET.parse(session.parent.parent / "robot.urdf")
    joints = {joint.find("child").get("link"): joint for joint in urdf.getroot().findall("joint")}
    body_link = joints["uirs_camera_link"]
    optical_link = joints["uirs_camera_optical_frame"]
    extrinsic = np.eye(4)
    for joint in (body_link, optical_link):
        origin = joint.find("origin")
        offset = np.eye(4)
        offset[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        offset[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        extrinsic = extrinsic @ offset
    return extrinsic


def route(dataset, split):
    """Загрузить открытый RGB-индекс и выровненные оценочные метки проезда."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from rosbag_convert.bag_reader import Intrinsics

    index = read(dataset / f"{split}.json")
    truth = read(dataset / "evaluation" / f"{split}.json")["labels"]
    if [row["id"] for row in index["frames"]] != [row["id"] for row in truth]:
        raise ValueError(f"{split}: RGB и метки разошлись")
    session = Path(index["session"])
    calib = read(Path(index["camera_info"]))
    if any(calib["D"]):
        raise ValueError("Экспорт рассчитан на RGB без дисторсии")
    camera = calib["K"]
    intr = Intrinsics(camera[0], camera[4], camera[2], camera[5], calib["width"], calib["height"])
    body_poses = np.repeat(np.eye(4)[None], len(truth), axis=0)
    for i, row in enumerate(truth):
        body_poses[i, :2, 3] = row["x"], row["y"]
        body_poses[i, :3, :3] = Rotation.from_euler("z", row["yaw"]).as_matrix()
    return index["frames"], truth, body_poses, body_poses @ camera_extrinsic(session), intr


def write_query_metadata(path, frames, intr):
    from rosbag_convert.map_writer import w2c_row

    path.mkdir(parents=True, exist_ok=True)
    geometry = f"{intr.fx} {intr.fy} {intr.cx} {intr.cy} {intr.width} {intr.height}"
    with (path / "poses.txt").open("w") as poses, (path / "intrinsics.txt").open("w") as intrinsics:
        for frame in frames:
            poses.write(f"{frame.name} " + " ".join(f"{x:.8f}" for x in w2c_row(frame.T_w_c)) + "\n")
            intrinsics.write(f"{frame.name} {geometry}\n")


def prepare(output):
    """Построить семена карты по порядку кадров, без использования границ мест."""
    import cv2
    from rosbag_convert.keyframes import select_keyframes

    reference = route(ROOT / ".lab/datasets/house-sequences-v1", "reference")
    query = route(ROOT / ".lab/replay/development-input", "query")
    if {r["rgb_sha256"] for r in reference[0]} & {r["rgb_sha256"] for r in query[0]}:
        raise ValueError("Проезды имеют побайтовые дубликаты")
    kept = select_keyframes(reference[2], trans_thresh_m=.35, rot_thresh_deg=20.)
    write_experiment(output, reference, query, kept)


def camera_survey(split):
    """Адаптировать отдельные открытые RGB-D кадры с оценочной позой камеры."""
    import numpy as np
    from rosbag_convert.bag_reader import Intrinsics

    capture = ROOT / ".lab/revision/house-dataset" / f"{split}-capture"
    config = read(capture / "camera.json")
    k = config["K"]
    intr = Intrinsics(k[0], k[4], k[2], k[5], config["width"], config["height"])
    images, poses = [], []
    for row in read(capture / "observations.json"):
        rgb, depth = Path(row["rgb"]), Path(row["depth"])
        if sha(depth) != row["sha256"]["depth_m.npy"]:
            raise ValueError(f"Изменилась глубина {depth}")
        images.append({"id": row["id"], "stamp": row["stamp_ns"] * 1e-9, "rgb": str(rgb),
                       "rgb_sha256": row["sha256"]["rgb.png"], "depth": str(depth)})
        pose = read(capture / "evaluation" / (row["id"]+".json"))
        poses.append(pose["T_world_optical"])
    labels = [{"place": None} for _ in images]
    camera = np.asarray(poses, dtype=float)
    return images, labels, camera, camera, intr


def write_experiment(output, reference, query, kept, survey=False):
    """Сохранить RGB и переиспользовать формат ONM без подмены входов локализатора."""
    import cv2
    import numpy as np
    from rosbag_convert.map_writer import Frame, frame_name, write_image, write_submap_metadata
    from vpr_descriptor import CosPlaceExtractor

    extractor = CosPlaceExtractor(device="cpu")
    manifest = {}
    for kind, data, indices in [("map", reference, kept), ("query", query, list(range(len(query[0]))))]:
        images, labels, body, camera, intr = data
        out = output / kind
        records = [Frame(frame_name(j), round(images[i]["stamp"] * 1e9), camera[i], body[i])
                   for j, i in enumerate(indices)]
        if kind == "map":
            write_submap_metadata(out, records, intr, anchor_to_first_body=False)
            if survey:
                # Камеры переставлялись. Оставить только ранее измеренное перекрытие RGB-D.
                glass = read(ROOT / ".lab/revision/house-graphs/results.json")
                index = {images[i]["id"]: j for j, i in enumerate(indices)}
                overlap = next(row["edge_data"] for row in glass["rows"] if row["threshold"] == .2)
                rows = ((index[e["source"]], index[e["target"]], e["iou"]) for e in overlap)
                (out / "edges_covis.txt").write_text("".join(f"{a} {b} {w:.8f}\n" for a, b, w in rows))
                for layer in ("odom", "trav"):
                    (out / f"edges_{layer}.txt").write_text("")
        else:
            write_query_metadata(out, records, intr)
        manifest[kind] = []
        with (out / "database_descriptors.txt").open("w") as descriptors:
            for i, frame in zip(indices, records, strict=True):
                src = Path(images[i]["rgb"])
                if sha(src) != images[i]["rgb_sha256"]:
                    raise ValueError(f"Изменён открытый RGB {src}")
                im = cv2.imread(str(src))
                if (im.shape[1], im.shape[0]) != (intr.width, intr.height):
                    raise ValueError(f"Размер не соответствует CameraInfo {src}")
                write_image(out, frame.name, im, jpeg_quality=98)
                jpeg = cv2.imread(str(out / frame.name))
                vector = extractor.extract(cv2.cvtColor(jpeg, cv2.COLOR_BGR2RGB))
                descriptors.write(frame.name + " " + " ".join(f"{v:.9g}" for v in vector) + "\n")
                if survey:
                    z = np.load(images[i]["depth"])
                    z_mm = np.where(np.isfinite(z) & (z > 0) & (z < 65), z, 0)
                    target = out / frame.name.replace("color.jpg", "depth.png")
                    if not cv2.imwrite(str(target), np.rint(z_mm * 1000).astype(np.uint16)):
                        raise ValueError(f"Не удалось сохранить глубину {target}")
                manifest[kind].append({"key": frame.name, "id": images[i]["id"],
                                       "source_sha256": images[i]["rgb_sha256"], "place": labels[i]["place"]})
        print(kind, len(records), flush=True)
    (output / "index.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(args):
    """Вызвать настоящий офлайн-скрипт и его Rerun logger."""
    path = args.output.resolve()
    argv = [str(LITE / "run_vloc_offline_rerun.py"),
            "--map_path", str(args.map.resolve()), "--query_data_path", str(args.query.resolve()),
            "--output_rrd", str(path.with_suffix(".rrd")), "--results_json", str(path.with_suffix(".json")),
            "--device", "cpu", "--mode", "reloc", "--img_matcher", "xfeat", "--pose_solver", "pnp",
            "--config_pose_solver", str(LITE / "config/dataset/matterport3d.yaml")]
    if args.rgb_inliers is not None:
        argv.extend(["--gv_min_inliers_nodepth", str(args.rgb_inliers)])
    path.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")


def evidence(path):
    """Сравнить на одних и тех же кадрах и вынести RGB-D в отдельную строку."""
    import math
    import zipfile
    import numpy as np

    rgb_run = read(WORK / "small-house-xfeat.json")
    rgbd_run = read(WORK / "small-house-rgbd-xfeat.json")
    index = read(WORK / "small-house/index.json")
    baseline_archive = ROOT / "docs/lab_evidence/2026-12-11/small-house-replay.zip"
    with zipfile.ZipFile(baseline_archive) as bundle:
        baseline = json.loads(bundle.read("bundle.json"))
    if ([a["id"] for a in index["query"]] != [a["id"] for a in baseline["frames"]]
            or [a["key"] for a in index["query"]] != [a["key"] for a in rgb_run["records"]]):
        raise ValueError("Разные кадры для baseline и LiteVLoc")
    expected = [r["truth"] for r in baseline["evaluation"]["frames"]]
    if expected != [r["place"] for r in index["query"]]:
        raise ValueError("Разметка эталонного сравнения изменилась")
    known_places = set(expected) - {"unknown"}

    def metrics(p):
        return {"known_correct": sum(a == t and t in known_places for a, t in zip(p, expected, strict=True)),
                "unknown_rejected": sum(a == "unknown" and t not in known_places
                                        for a, t in zip(p, expected, strict=True)),
                "known_rejected": sum(a == "unknown" and t in known_places
                                      for a, t in zip(p, expected, strict=True))}

    def guess(row, field):
        node = row[field] if field in row else None
        return index["map"][node]["place"] if node is not None else "unknown"

    published = {method: metrics([frame[method]["node"] for frame in baseline["frames"]])
                 for method in ("independent", "tracker")}
    published.update({name: metrics([guess(r, field) for r in rgb_run["records"]])
                      for name, field in [("cosplace_top1", "vpr_top1_node"),
                                          ("litevloc_rgb", "verified_global_node")]})
    localized = [row for row in rgbd_run["records"] if row["localized"]]
    errors = [row["t_err"] for row in localized]
    angular = [row["r_err"] for row in localized]
    report = {
        "revisions": REVISIONS,
        "source": "Open Gazebo Small House development captures",
        "author_matterport3d": "Not executed: the direct documentation URL returns 404; "
                               "public release file downloads return Google Drive Quota exceeded.",
        "cosplace_ckpt_sha256": sha(WORK / "weights/ResNet18_256_cosplace.pth"),
        "xfeat_weight_sha256": "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b",
        "rgb": {
            "reference_frames": len(index["map"]), "query_frames": len(expected),
            "candidate_threshold_inliers": int(rgb_run["args"]["gv_min_inliers_nodepth"]),
            "known_frames": sum(t in known_places for t in expected),
            "unknown_frames": sum(t not in known_places for t in expected),
            "methods": published, "metric_poses": rgb_run["summary"]["num_localized"],
            "median_CPU_localization_s": rgb_run["summary"]["time_s_median"],
            "timing_scope": "offline LiteVLoc step with cached CosPlace, frame I/O/encoding excluded",
        },
        "rgbd_control": {
            "reference_frames": 32, "query_frames": len(rgbd_run["records"]), "metric_poses": len(localized),
            "median_translation_m": float(np.median(errors)),
            "translation_rmse_m": math.sqrt(sum(x*x for x in errors)/len(errors)),
            "p90_translation_m": float(np.percentile(errors, 90)),
            "median_rotation_deg": float(np.median(angular)),
            "median_CPU_localization_s": rgbd_run["summary"]["time_s_median"],
            "candidate_threshold_inliers": int(rgbd_run["args"]["gv_min_inliers"]),
            "errors_are_conditional_on_pose": True,
        },
        "rgb_frames": [{**q, "vpr_top1_node": row["vpr_top1_node"],
                        "verified_node": row.get("verified_global_node"),
                        "verify_inliers": row["vpr_max_inliers"], "time_s": row["time_s"]}
                       for q, row in zip(index["query"], rgb_run["records"], strict=True)],
        "rgbd_frames": [{k: row[k] for k in ("key", "localized", "ref_node", "gt_trans", "est_trans",
                                            "t_err", "r_err", "verify_inliers", "time_s")}
                        for row in rgbd_run["records"]],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("rgb", "rgbd_control")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("prepare")
    setup.add_argument("--output", type=Path, default=WORK / "small-house")
    rgbd = sub.add_parser("prepare-rgbd")
    rgbd.add_argument("--output", type=Path, default=WORK / "small-house-rgbd")
    replay = sub.add_parser("run")
    replay.add_argument("--map", type=Path, default=WORK / "small-house/map")
    replay.add_argument("--query", type=Path, default=WORK / "small-house/query")
    replay.add_argument("--output", type=Path, default=WORK / "small-house-xfeat")
    replay.add_argument("--rgb-inliers", type=int)
    summary = sub.add_parser("evidence")
    summary.add_argument("--output", type=Path, default=ROOT / "docs/lab_evidence/litevloc/results.json")
    args = parser.parse_args()
    if args.command == "evidence":
        evidence(args.output)
        return
    os.environ.setdefault("HF_HOME", str(WORK / "hf"))
    os.environ.setdefault("UIRS_LITEVLOC_COSPLACE_ONLY", "1")
    upstream_paths()
    if args.command == "prepare":
        prepare(args.output)
    elif args.command == "prepare-rgbd":
        reference, query = camera_survey("reference"), camera_survey("query")
        if {r["rgb_sha256"] for r in reference[0]} & {r["rgb_sha256"] for r in query[0]}:
            raise ValueError("RGB-D записи имеют побайтовые дубликаты")
        write_experiment(args.output, reference, query, list(range(len(reference[0]))), survey=True)
    else:
        run(args)


if __name__ == "__main__":
    main()
