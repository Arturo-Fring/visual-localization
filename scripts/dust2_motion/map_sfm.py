"""Калиброванный SfM на авторском инкрементальном решателе COLMAP."""

import sys
import time

import numpy as np
import pycolmap as pc
from common import D, K, key, name


def reconstruct(tag, seed=42):
    folder = "control_rgb" if tag == "control" else "rgb"
    start = time.monotonic()
    path = D / tag
    dbpath = path / "pairs.db"
    pairs = path / "pairs.txt"
    data = np.load(path / "matches.npz")
    ids = data["ids"]
    if not (path / "verified").exists():
        if dbpath.exists():
            dbpath.rename(path / f"interrupted-{time.time_ns()}.db")
        pc.Database.open(dbpath).close()
        pc.import_images(
            dbpath,
            D / folder,
            pc.CameraMode.SINGLE,
            [name(i) for i in ids],
            pc.ImageReaderOptions(
                camera_model="PINHOLE",
                camera_params=",".join(map(str, [K[0, 0], K[1, 1], 240, 180])),
            ),
        )
        db = pc.Database.open(dbpath)
        index = {int(im.name.split(".")[0]): im.image_id for im in db.read_all_images()}
        with pairs.open("w") as stream, pc.DatabaseTransaction(db):
            for i in ids:
                db.write_keypoints(index[i], key(i, folder)[0] + 0.5)
            for pair in data.files:
                if pair == "ids":
                    continue
                i, j = map(int, pair.split("_"))
                db.write_matches(index[i], index[j], data[pair])
                print(name(i), name(j), file=stream)
        db.close()
        opts = pc.TwoViewGeometryOptions()
        opts.ransac.max_error = 1.75
        opts.ransac.random_seed = 42
        opts.ransac.max_num_trials = 1200
        pc.verify_matches(dbpath, pairs, opts)
        (path / "verified").touch()
    print("verified", time.monotonic() - start, flush=True)
    options = pc.IncrementalPipelineOptions()
    options.num_threads = 6
    options.random_seed = seed
    options.ba_refine_focal_length = False
    options.ba_refine_extra_params = False
    options.ba_global_frames_ratio = 1.35
    options.ba_global_points_ratio = 1.35
    options.ba_global_max_num_iterations = 20
    options.ba_global_max_refinements = 2
    options.ba_local_max_num_iterations = 10
    options.ba_local_max_refinements = 1
    options.mapper.init_min_num_inliers = 55
    options.mapper.init_min_tri_angle = 6
    options.mapper.abs_pose_max_error = 4
    options.mapper.abs_pose_min_num_inliers = 20
    options.mapper.filter_max_reproj_error = 2.5
    options.min_model_size = 8
    options.max_num_models = 10
    (path / "sfm").mkdir(exist_ok=True)
    models = pc.incremental_mapping(dbpath, D / folder, path / "sfm", options)
    print(
        tag,
        "elapsed",
        time.monotonic() - start,
        "models",
        [(i, r.num_reg_images(), r.num_points3D()) for i, r in models.items()],
    )


if __name__ == "__main__":
    reconstruct(sys.argv[1])
