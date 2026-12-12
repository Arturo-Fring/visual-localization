"""Два авторских решателя на одинаковых окнах. Измеряется также отказ трекера."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from common import D, K, name, rgb

U = Path.home() / "workbench/model-lab"
B = Path(".lab/dust2/atlas")
ROOT = Path(".lab/sources/MASt3R-SLAM")


def setup(method):
    if method == "mslam":
        sys.path[:0] = [
            str(B / "msdeps"),
            str(B / "native"),
            ".lab/sources/lietorch",
            str(ROOT),
            str(ROOT / "thirdparty/mast3r"),
        ]
        from mast3r_slam.config import load_config

        load_config(str(ROOT / "config/base.yaml"))
        from mast3r_slam.config import config

        config["use_calib"] = True
        import mast3r_slam.global_opt  # noqa: F401
        import mast3r_slam.tracker  # noqa: F401
    else:
        sys.path.insert(0, str(U / "mast3r"))
    from mast3r.model import AsymmetricMASt3R

    return (
        AsymmetricMASt3R.from_pretrained(
            str(U / "weights/mast3r"), local_files_only=True
        )
        .cuda()
        .eval()
    )


def sfm(model, seq):
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
    from scipy.cluster import hierarchy
    from scipy.spatial import distance

    if not hasattr(hierarchy, "distance"):
        hierarchy.distance = distance
    from dust3r.image_pairs import make_pairs
    from dust3r.utils.image import load_images

    files = [str(D / "rgb" / name(i)) for i in seq]
    views = load_images(files, size=320, verbose=False)
    pairs = make_pairs(views, scene_graph="swin-2-noncyclic", symmetrize=True)
    opt = sparse_global_alignment(
        files,
        pairs,
        str(D / "mast_cache"),
        model,
        shared_intrinsics=True,
        device="cuda",
        niter1=100,
        niter2=100,
    )
    _, z, c = opt.get_dense_pts3d(clean_depth=False)
    return (
        opt.get_im_poses().detach().cpu().numpy(),
        np.stack([t.detach().cpu().numpy().reshape(240, 320) for t in z]),
        np.stack([t.detach().cpu().numpy().reshape(240, 320) for t in c]),
    )


class Frames(list):
    def last_keyframe(self):
        return self[-1]

    def update_T_WCs(self, poses, ids):
        for i, j in enumerate(ids):
            self[int(j)].T_WC = poses[i]


@torch.no_grad()
def slam(model, seq):
    import lietorch
    from mast3r_slam.frame import create_frame
    from mast3r_slam.global_opt import FactorGraph
    from mast3r_slam.mast3r_utils import mast3r_inference_mono
    from mast3r_slam.tracker import FrameTracker

    k = K.copy()
    k[:2, 2] += 0.5
    k[:2] *= 512 / 480
    k[:2, 2] -= 0.5
    calib = torch.tensor(k, device="cuda", dtype=torch.float32)
    frames = Frames()
    tracker = FrameTracker(model, frames, "cuda")
    graph = FactorGraph(model, frames, K=calib, device="cuda")
    for j, i in enumerate(seq):
        init = frames[-1].T_WC if j else lietorch.Sim3.Identity(1, device="cuda")
        f = create_frame(j, rgb(i) / 255.0, init, 512, device="cuda")
        f.K = calib
        if not j:
            f.update_pointmap(*mast3r_inference_mono(model, f))
        else:
            _, _, lost = tracker.track(f)
            tracker.reset_idx_f2k()
            if lost:
                raise TrackingLost(j)
        frames.append(f)
        if j:
            graph.add_factors(list(range(max(0, j - 2), j)), [j] * min(2, j), 0.1)
    graph.solve_GN_calib()
    T = np.stack([f.T_WC.matrix()[0].cpu().numpy() for f in frames])
    scales = np.linalg.norm(T[:, :3, 0], axis=1)
    T[:, :3, :3] /= scales[:, None, None]
    z = (
        np.stack([f.X_canon[:, 2].reshape(384, 512).cpu().numpy() for f in frames])
        * scales[:, None, None]
    )
    c = np.stack([f.get_average_conf().reshape(384, 512).cpu().numpy() for f in frames])
    return T, z, c


class TrackingLost(Exception):
    pass


def run(method, n):
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    model = setup(method)
    print("loaded", time.monotonic() - start)
    out = D / method
    out.mkdir(exist_ok=True)
    ids = np.arange(0, len(list((D / "rgb").glob("*.png"))), 8)
    windows = sorted(set(range(0, len(ids) - 8, 4)) | {len(ids) - 9})
    for k in np.linspace(0, len(windows) - 1, 12, dtype=int)[:n]:
        i = windows[k]
        f = out / f"{i:04}.npz"
        if f.exists() or f.with_suffix(".lost").exists():
            continue
        seq = ids[i : i + 9]
        t = time.monotonic()
        try:
            T, z, c = (slam if method == "mslam" else sfm)(model, seq)
        except TrackingLost as e:
            f.with_suffix(".lost").write_text(str(e))
            continue
        assert np.isfinite(T).all() and np.isfinite(z).all() and np.isfinite(c).all()
        np.savez(
            f,
            T=T,
            ids=seq,
            z=z.astype("f2"),
            conf=c.astype("f2"),
            seconds=time.monotonic() - t,
        )
        print(
            method,
            i,
            T.shape,
            z.shape,
            np.median(z),
            time.monotonic() - t,
            torch.cuda.max_memory_reserved() / 2**30,
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
