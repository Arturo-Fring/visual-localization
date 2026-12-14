"""Заданные до проверки искажения. Порядок кадров сохранён, контрольные позы не читаются."""

import cv2
import numpy as np
from visual import ROOT


def run(split, name):
    rng = np.random.default_rng(21614)
    out = ROOT / name
    out.mkdir(exist_ok=True)
    dt = np.load(ROOT / split / "dt.npy")
    np.save(out / "dt.npy", dt)
    gamma = np.arange(256) / 255
    for i in range(len(dt)):
        im = cv2.imread(str(ROOT / split / f"{i:05}.png"))
        # Медленно меняются экспозиция и баланс белого. В каждом клипе есть короткая потеря обзора.
        t = i % 80
        im = cv2.LUT(im, np.uint8(255 * gamma ** (1.25 + 0.25 * np.sin(0.07 * i))))
        size = 1 + 2 * round(2.5 + 2.5 * np.sin(i * 0.18))
        im = cv2.blur(im, (size, 1)).astype("f") * [0.84, 0.93, 1.0]
        im = np.uint8(np.clip(im + rng.normal(0, 3, im.shape), 0, 255))
        if 36 <= t < 42:
            im[:] = 32
        im = cv2.imdecode(
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 65])[1], 1
        )
        assert cv2.imwrite(
            str(out / f"{i:05}.png"), im, [cv2.IMWRITE_PNG_COMPRESSION, 1]
        )
    print(name, len(dt), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for s, tag in [("train", "aug"), ("dev", "noisy"), ("test", "stress")]:
        run(s, tag)
