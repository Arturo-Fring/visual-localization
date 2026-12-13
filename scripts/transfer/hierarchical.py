"""HLoc с адаптером хранения. Авторские объединение треков, PnP и уточнение."""

import sys
import time
from types import SimpleNamespace

import numpy as np
import pycolmap as pc
from workspace import KNOWN, ROOT, clips

sys.path.insert(0, str(ROOT / "hloc"))
sys.path.append(".lab/envs/limap-cpu/lib/python3.12/site-packages")
import hloc.localize_sfm as sfm


class Point:
    def __init__(self, k):
        self.point3D_id = int(k)

    def has_point3D(self):
        return True


class Control:
    def __init__(self, root, site):
        d = root / "atlas" / site
        h = root / "topology" / site
        bank = dict(np.load(d / "clean/sparse.npz"))
        self.frame = dict(np.load(h / "frame.npz"))
        self.lab = np.load(h / "regions.npz")["labels"]
        self.local = np.zeros(len(bank["d"]), int)
        images = {}
        for i, j in enumerate(np.flatnonzero(bank["valid"])):
            ix = np.flatnonzero(bank["view"] == j)
            self.local[ix] = np.arange(len(ix))
            images[i] = SimpleNamespace(
                points2D=[Point(k) for k in bank["track"][ix]],
                name=i,
                num_points3D=len(ix),
            )
        ids, ix = np.unique(bank["track"], return_index=True)
        landmarks = {
            int(i): SimpleNamespace(xyz=bank["xyz"][j])
            for i, j in zip(ids, ix, strict=True)
        }
        scene = SimpleNamespace(images=images, points3D=landmarks)
        self.solver = sfm.QueryLocalizer(
            scene,
            {
                "estimation": {
                    "ransac": {
                        "max_error": 3.0,
                        "random_seed": 42,
                        "max_num_trials": 1200,
                    }
                }
            },
        )
        f = np.load(d / "K.npy")[0, 0]
        self.cam = pc.Camera(
            model="PINHOLE", width=480, height=360, params=[f, f, 240.0, 180.0]
        )

    def solve(self, points, pairs, idx):
        if len(pairs) < 6:
            return [idx, -1, 0.0, 0.0, 0, 0.0]
        ids = np.unique(pairs[:, 0])
        matches = {
            i: np.c_[a[:, 1], self.local[a[:, 2]]]
            for i in ids
            for a in [pairs[pairs[:, 0] == i]]
        }
        ret, _ = sfm.pose_from_cluster(
            self.solver, "rgb", self.cam, ids, points, matches
        )
        if ret is None:
            return [idx, -1, 0.0, 0.0, 0, 0.0]
        f = self.frame
        xy = (
            ret["cam_from_world"].inverse().translation @ f["basis"] * f["scale"]
            - f["center"]
        )[:2]
        ij = np.rint((xy - f["origin"]) / 0.1).astype(int)
        place = (
            self.lab[tuple(ij)]
            if (ij >= 0).all() and (ij < self.lab.shape).all()
            else -1
        )
        return [
            idx,
            place,
            *xy,
            ret["num_inliers"],
            float(place >= 0 and ret["num_inliers"] >= 10),
        ]


# Входные массивы уже в памяти. Соглашение HLoc о сдвиге на 0,5 сохраняется.
sfm.get_keypoints = lambda features, name: features.copy()
sfm.get_matches = lambda matches, query, ref: (matches[ref], None)


def run(index):
    rows = []
    for tag, i in records[index]:
        with np.load(folder / tag / f"{i:05}.npz") as raw:
            pts = raw["p"]
            pairs = [raw[f"pair{k}"] for k in range(2)]
        t = time.perf_counter()
        answers = [m.solve(pts, pairs[k], k) for k, m in enumerate(models)]
        best = max(answers, key=lambda x: x[4])
        rows.append([*best, 1000 * (time.perf_counter() - t)])
    return rows


if __name__ == "__main__":
    from multiprocessing import Pool

    root = ROOT / sys.argv[1]
    models = [Control(root, s) for s in KNOWN]
    for split in sys.argv[2:]:
        folder = root / split
        records = clips(split)
        with Pool(4) as pool:
            result = np.vstack(pool.map(run, range(len(records))))
            pool.close()
            pool.join()
        np.save(folder / "hloc.npy", result)
        print(
            split, result.shape, result[:, 5].sum(), np.median(result[:, 6]), flush=True
        )
