"""После раскрытия. Удвоение плотности только на отклонённых интервалах."""

import json
import sys

import cv2
import numpy as np
from common import D


def intervals(root):
    a = np.load(root / "bridge_pix/sparse.npz")
    return [(int(i), int(j)) for i, j, _, _, ok in a["log"] if not ok]


def infer(method):
    import torch

    torch.manual_seed(42)
    torch.set_num_threads(2)
    if method == "mslam":
        from mast import TrackingLost, setup, slam

        model = setup(method)
    else:
        from common import name
        from infer import load

        model = load("pix")
    for site in ("mid", "court", "vault"):
        root = D.parent / site
        out = root / "revisit"
        out.mkdir(exist_ok=True)
        for a, b in intervals(root):
            for stride in [8, 4]:
                for start in range(a * 8, b * 8, 8 * stride):
                    ids = np.arange(start, min(start + 8 * stride, b * 8) + 1, stride)
                    f = out / f"{method}_{stride}_{start}.npz"
                    if f.exists() or f.with_suffix(".lost").exists():
                        continue
                    if method == "mslam":
                        import mast

                        mast.rgb = lambda i, root=root: cv2.cvtColor(
                            cv2.imread(str(root / "rgb" / f"{i:05}.png")),
                            cv2.COLOR_BGR2RGB,
                        )
                        try:
                            T, _, _ = slam(model, ids)
                        except TrackingLost as err:
                            f.with_suffix(".lost").write_text(str(err))
                            continue
                    else:
                        with torch.inference_mode():
                            T, _, _ = model(
                                [
                                    cv2.cvtColor(
                                        cv2.imread(str(root / "rgb" / name(i))),
                                        cv2.COLOR_BGR2RGB,
                                    )
                                    for i in ids
                                ]
                            )
                    np.savez(f, T=T, ids=ids)
                    print(site, method, stride, start, len(ids), flush=True)


def combine(method, stride):
    from scipy.spatial.transform import Rotation

    source = np.load(D / "bridge_pix/sparse.npz")
    valid = source["valid"].copy()
    T = np.tile(np.eye(4), (len(valid), 1, 1))
    T[:, :3] = source["T"]
    fix = np.flatnonzero(source["anchor"])
    unit = np.median(
        np.linalg.norm(np.diff(T[fix, :3, 3], axis=0), axis=1) / np.diff(fix)
    )
    records = []
    for a, b in intervals(D):
        path = [T[a]]
        row = {"a": a, "b": b, "model": method, "stride": stride}
        records.append(row)
        for start in range(a * 8, b * 8, 8 * stride):
            f = D / "revisit" / f"{method}_{stride}_{start}.npz"
            if f.with_suffix(".lost").exists():
                row["lost"] = start + int(f.with_suffix(".lost").read_text()) * stride
                break
            u = np.load(f)["T"].astype(float)
            u[:, :3, 3] *= (
                unit
                * (stride / 8)
                / np.median(np.linalg.norm(np.diff(u[:, :3, 3], axis=0), axis=1))
            )
            path.extend(path[-1] @ np.linalg.inv(u[0]) @ u[1:])
        if "lost" in row:
            continue
        path = np.array(path)[:: 8 // stride]
        dr = Rotation.from_matrix(T[b, :3, :3] @ path[-1, :3, :3].T)
        residual = T[b, :3, 3] - path[-1, :3, 3]
        offset = np.linalg.norm(residual) / unit
        accepted = dr.magnitude() < 0.28 and offset < 0.42 + 0.07 * (b - a)
        t = np.linspace(0, 1, len(path))[:, None]
        path[:, :3, 3] += t * residual
        path[:, :3, :3] = (
            Rotation.from_rotvec(t * dr.as_rotvec()).as_matrix() @ path[:, :3, :3]
        )
        T[a + 1 : b] = path[1:-1]
        valid[a + 1 : b] = accepted
        row.update(
            accepted=bool(accepted),
            offset=offset,
            angle=float(np.rad2deg(dr.magnitude())),
        )
    return records, T[:, :3], valid, source["anchor"]


def assemble():
    out = D / "retry"
    out.mkdir(exist_ok=True)
    _, T, valid, anchor = combine("mslam", 4)
    T[~valid] = 0
    np.savez(
        out / "sparse.npz",
        ids=np.arange(len(valid)) * 8,
        T=T,
        valid=valid,
        anchor=anchor,
    )


def evaluate():
    from common import apply
    from score import GT, reg

    records = []
    for method in ["pix", "mslam"]:
        for stride in [8, 4]:
            rows, T, _, anchor = combine(method, stride)
            tr, _, _ = reg(T[anchor], 8 * np.flatnonzero(anchor))
            for row in rows:
                if "lost" in row:
                    continue
                a, b = row["a"], row["b"]
                delta = np.linalg.norm(
                    apply(T[a + 1 : b, :, 3], tr) - GT[(a + 1) * 8 : b * 8 : 8, :3],
                    axis=1,
                )
                row.update(median=np.median(delta), worst=delta.max())
            records.extend(rows)
    print(D, records)
    (D / "eval/revisit.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "evaluate":
        evaluate()
    elif sys.argv[1] == "assemble":
        assemble()
    else:
        infer(sys.argv[1])
