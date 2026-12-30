"""Сравнение глубины на движущейся стереокамере и непрямых межпроходных парах."""

import onnxruntime as rt
import stereo
from base import E, csv, csvfile, fb, load, np, out, read
from metrics import depth, score
from windows import root


def run():
    p = root / "lab2"
    keys = read(out / "lab2" / "keys.json")
    P = np.load(p / "aug.npz")["X"] @ E
    cfg = rt.SessionOptions()
    cfg.intra_op_num_threads = 2
    model = rt.InferenceSession(
        ".lab/room/ffs.onnx",
        cfg,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    def tensor(a):
        return np.repeat(a[None, None], 3, 1).astype("f")

    control = list(csv.DictReader((p / "indirect.csv").open()))
    rows = []
    for k, r in enumerate(control[::8]):
        i, j = int(r["i"]), int(r["j"])
        with load(*keys[i]) as f:
            l, b = f["ir_left"], f["ir_right"]
        disp = model.run(None, {"left_image": tensor(l), "right_image": tensor(b)})[0][
            0, 0
        ]
        maps = {
            "D4": depth(*keys[i]),
            "LR": stereo.stereo(l, b, fb),
            "FFS": np.divide(fb, disp, where=disp > 0, out=np.zeros_like(disp)),
        }
        if k in (0, 10, 20):
            np.savez(p / f"moving{k}.npz", i=i, j=j, **maps)
        common = np.all([(z > 0.16) & (z < 4) for z in maps.values()], axis=0)
        for m, d in maps.items():
            for mask in [False, True]:
                z = np.where(common, d, 0) if mask else d
                ct, med, w = score(z, depth(*keys[j]), np.linalg.inv(P[j]) @ P[i])
                rows.append(
                    {
                        "i": i,
                        "j": j,
                        "method": m,
                        "shared": mask,
                        "coverage": ((z > 0.16) & (z < 4)).mean(),
                        "count": ct,
                        "med": med,
                        "within": w,
                    }
                )
    csvfile(p / "moving.csv", rows)
    for mask in [False, True]:
        for m in ["D4", "LR", "FFS"]:
            a = [r for r in rows if r["method"] == m and r["shared"] == mask]
            v = [r for r in a if r["count"] >= 300]
            print(
                m,
                mask,
                len(a),
                len(v),
                np.mean([r["coverage"] for r in a]),
                np.median([r["med"] for r in v]),
                np.median([r["within"] for r in v]),
            )


if __name__ == "__main__":
    run()
