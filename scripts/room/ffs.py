"""Авторская C-Fast-FoundationStereo. Дальномер получает только две цветные проекции и калибровку."""

import sys
import time

import cv2
import numpy as np
import onnxruntime as rt
from room_data import ROOT, inputs, store


def predict(sess, site, limit):
    p = inputs("ffs", site)
    right = ROOT / "pairs" / site
    rig = np.load(right / "rig.npz")
    fb = rig["baseline"] * rig["K"][0, 0]

    def image(f):
        rgb = cv2.imread(str(f))[:, :, ::-1]
        return (
            np.pad(rgb, ((12, 12), (0, 0), (0, 0)), mode="edge")
            .transpose(2, 0, 1)[None]
            .astype("f")
        )

    files = sorted((p / "rgb").glob("?????.png"))[:limit]
    t = time.perf_counter()
    n = 0
    for i, f in enumerate(files):
        path = p / "depth" / f.with_suffix(".npy").name
        if path.exists():
            continue
        disp = sess.run(
            None, {"left_image": image(f), "right_image": image(right / f.name)}
        )[0][0, 0, 12:-12]
        assert disp.shape == (360, 480)
        z = np.divide(fb, disp, out=np.zeros_like(disp), where=disp > 0)
        store(path, z)
        n += 1
        if i % 200 == 0:
            print(
                site,
                i,
                np.percentile(disp, [10, 50, 90]),
                round(time.perf_counter() - t, 2),
                flush=True,
            )
    print(site, n, time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    cfg = rt.SessionOptions()
    cfg.intra_op_num_threads = 1
    sess = rt.InferenceSession(
        str(ROOT / "ffs.onnx"), cfg, providers=["CUDAExecutionProvider"]
    )
    assert sess.get_providers()[0] == "CUDAExecutionProvider"
    for s in sys.argv[2:]:
        predict(sess, s, int(sys.argv[1]))
