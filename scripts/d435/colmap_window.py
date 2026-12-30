"""Контроль SfM с общей известной камерой. Масштаб из глубины опорных точек."""

import tempfile
from pathlib import Path

import pycolmap as pc
from base import R, cv, load, np, points
from windows import image, root, windows


def run(name, ids, seq):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        p = Path(tmp)
        db = p / "database.db"
        im = p / "im"
        im.mkdir()
        (p / "out").mkdir()
        for k, key in enumerate(seq):
            cv.imwrite(str(im / f"{k}.png"), image(*key)[:, :, ::-1])
        reader = pc.ImageReaderOptions(
            camera_params=",".join(
                str(v) for v in [R[0, 0], R[1, 1], R[0, 2] + 0.5, R[1, 2] + 0.5]
            )
        )
        pc.extract_features(
            str(db),
            str(im),
            camera_mode=pc.CameraMode.SINGLE,
            camera_model="PINHOLE",
            reader_options=reader,
            extraction_options=pc.FeatureExtractionOptions(num_threads=2),
            device=pc.Device.cpu,
        )
        pc.match_exhaustive(
            str(db),
            matching_options=pc.FeatureMatchingOptions(num_threads=2),
            device=pc.Device.cpu,
        )
        opt = pc.IncrementalPipelineOptions(
            min_model_size=3,
            num_threads=2,
            random_seed=42,
            ba_refine_focal_length=False,
            ba_refine_extra_params=False,
            init_num_trials=20,
        )
        opt.mapper.init_min_num_inliers = 30
        opt.mapper.init_min_tri_angle = 3.0
        models = pc.incremental_mapping(str(db), str(im), str(p / "out"), options=opt)
        P = np.full((9, 4, 4), np.nan)
        ratio = []
        if models:
            m = max(models.values(), key=lambda model: model.num_reg_images())
            for v in m.images.values():
                if not v.has_pose:
                    continue
                k = int(Path(v.name).stem)
                t = np.eye(4)
                t[:3, :] = v.cam_from_world().matrix()
                P[k] = np.linalg.inv(t)
                kp = [q for q in v.points2D if q.has_point3D()]
                if not kp:
                    continue
                uv = np.array([q.xy for q in kp]) - 0.5
                with load(*seq[k]) as f:
                    metric = points(uv, cv.medianBlur(f["depth"], 3))[:, 2]
                z = np.array(
                    [t[2, :3] @ m.points3D[q.point3D_id].xyz + t[2, 3] for q in kp]
                )
                good = (metric > 0) & (z > 0)
                ratio.extend(metric[good] / z[good])
        print(name, len(ratio), sum(np.isfinite(P[:, 0, 0])))
        np.savez(
            root / f"sfm_{name}.npz",
            T=P,
            scale=np.median(ratio) if ratio else np.nan,
            ids=ids,
        )


for name, site, ids, seq in windows():
    run(name, ids, seq)
