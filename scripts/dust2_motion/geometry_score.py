"""Оценка окон, ошибки масштаба, глубины и траекторий."""

import json

import cv2
import numpy as np
from evaluate import D, align, angular, apply, rotation, sim3, truth


def summary(values):
    return np.percentile(values, [5, 50, 95]).tolist()


def evaluate(tag):
    gt = truth(tag)
    stats = []
    for f in sorted((D / tag).glob("*.npz")):
        with np.load(f) as a:
            T = a["T"]
            g = gt[a["ids"]]
        tr = sim3(T[:, :3, 3], g[:, :3])
        err = np.linalg.norm(apply(T[:, :3, 3], tr) - g[:, :3], axis=1)
        ang = angular(tr[1].T @ T[:, :3, :3], rotation(g))
        stats.append([tr[0], np.sqrt(np.mean(err**2)), np.median(ang)])
    layer = D / (tag + "_layer")
    scale = align("loops")[0][0]
    depth = []
    for f in sorted(layer.glob("depth*.npz")):
        with np.load(f) as a:
            z = a["z"].astype("f") * scale
            c = a["conf"].astype("f")
        idx = int(f.stem[5:])
        gt_z = np.load(D / "z" / f"{idx:05}.npy").astype("f")
        pred = cv2.resize(z, (480, 360))
        conf = cv2.resize(c, (480, 360))
        keep = (gt_z < 15) & (gt_z > 0.25)
        diff = (abs(pred - gt_z) / gt_z)[keep]
        high = conf[keep] > 0.7
        depth.append(
            [
                np.mean(diff),
                np.median(diff),
                np.mean(diff < 0.1),
                np.mean(high),
                np.mean(diff[high]) if high.any() else np.nan,
            ]
        )
    chain = align(tag + "_chain", tag == "pix")[1]
    result = {
        "windows": len(stats),
        "scale": summary(np.array(stats)[:, 0]),
        "local_rmse": summary(np.array(stats)[:, 1]),
        "angle": summary(np.array(stats)[:, 2]),
        "depth_frames": len(depth),
        "depth": np.nanmean(depth, axis=0).tolist(),
        "chain": chain,
    }
    print(tag, result)
    np.savetxt(D / "eval" / f"{tag}_windows.csv", stats, delimiter=",")
    (D / "eval" / f"{tag}_geometry.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    for tag in ["pi", "pix"]:
        evaluate(tag)
