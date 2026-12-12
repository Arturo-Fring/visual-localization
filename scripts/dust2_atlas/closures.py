"""Повторные виды для авторских двухкадровых подкарточных факторов VGGT-SLAM."""

import sqlite3

import numpy as np
from common import D, rgb


def pairs():
    with sqlite3.connect(f"file:{D}/fused/pairs.db?mode=ro", uri=True) as db:
        frames = {
            i: int(name.split(".")[0])
            for i, name in db.execute("select image_id,name from images")
        }
        result = {}
        for pair, count in db.execute(
            "select pair_id,rows from two_view_geometries where rows>=80 order by rows desc,pair_id"
        ):
            a, b = sorted(frames[k] for k in divmod(pair, 2147483647))
            if b - a > 8 * 32:
                result.setdefault((b - 8) // 64, (b, a, count))
    return result


def predict():
    import torch
    from infer import load

    torch.set_num_threads(2)
    torch.manual_seed(42)
    out = D / "closures"
    out.mkdir(exist_ok=True)
    windows = pairs()
    print(len(windows), flush=True)
    with torch.inference_mode():
        net = load("vggt")
        for k, (b, a, count) in windows.items():
            f = out / f"{k}.npz"
            if f.exists():
                continue
            t, z, c, K = net([rgb(b), rgb(a)])
            np.savez(f, T=t, z=z, conf=c, K=K, ids=[b, a], count=count)


def attach(solver, pred, sub, seen, ids):
    from types import SimpleNamespace

    import cv2
    import torch

    for i, frame in enumerate(ids):
        if i == 0:
            continue
        f = D / "closures" / f"{(frame - 8) // 64}.npz"
        if not f.exists():
            continue
        with np.load(f) as w:
            b, a = w["ids"]
            if b != frame:
                continue
            old, j = seen[a]
            pred.update(
                detected_loops=[
                    SimpleNamespace(
                        query_submap_id=sub,
                        query_submap_frame=i,
                        detected_submap_id=old,
                        detected_submap_frame=j,
                    )
                ],
                extrinsic_lc=np.linalg.inv(w["T"])[:, :3].astype("f"),
                intrinsic_lc=w["K"],
                depth_lc=w["z"][..., None],
                depth_conf_lc=w["conf"],
                frames_lc=torch.from_numpy(
                    np.stack([cv2.resize(rgb(v), (336, 252)) for v in [b, a]])
                ).permute(0, 3, 1, 2)
                / 255.0,
                frames_lc_names=[f"{v}.png" for v in [b, a]],
            )
            solver.graph.increment_loop_closure()
            return 2
    return 0


if __name__ == "__main__":
    predict()
