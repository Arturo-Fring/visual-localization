"""Перенос адаптеров Dust II Atlas на нативные цвета D435."""

import os
import sys
import tempfile
import time
from pathlib import Path

import torch
from base import R, cv, np
from windows import image, root, windows


def run(method):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    os.environ["MOTION_ROOT"] = str(root)
    if method in ("mast", "mapk"):
        from huggingface_hub import PyTorchModelHubMixin
        from lowram import local_model

        PyTorchModelHubMixin.from_pretrained = classmethod(local_model)
    if method == "mast":
        import mast

        net = mast.setup("sfm")
    else:
        import infer

        # Pi3X масштабирует калибровку от 480 пикселей в адаптере симуляции.
        if method == "pix":
            infer.K = R.copy()
            infer.K[:2, 2] += 0.5
            infer.K[:2] *= 0.75
            infer.K[:2, 2] -= 0.5
        predict = infer.load(method)
    for name, _, ids, seq in windows():
        path = root / f"{method}_{name}.npz"
        if path.exists():
            continue
        t = time.monotonic()
        ims = [image(*k) for k in seq]
        if method == "mast":
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                mast.D = Path(tmp)
                (mast.D / "rgb").mkdir()
                for i, im in enumerate(ims):
                    cv.imwrite(str(mast.D / "rgb" / mast.name(i)), im[:, :, ::-1])
                T, z, _ = mast.sfm(net, range(len(seq)))
        else:
            with torch.inference_mode():
                T, z, *_ = predict(ims)
        assert T.shape == (9, 4, 4) and np.isfinite(T).all() and np.isfinite(z).all()
        print(
            method,
            name,
            z.shape,
            round(time.monotonic() - t, 2),
            round(torch.cuda.max_memory_reserved() / 2**30, 2),
        )
        np.savez(path, T=T, ids=ids, z=z.astype("f2"))


if __name__ == "__main__":
    run(sys.argv[1])
