"""Контроль геометрии и RGB при известных оценщику ракурсах."""

import json
import sys
import time

import cv2
import numpy as np
from control import align
from paint import Renderer
from room_data import ROOT

KINDS = ("point", "mesh", "texture", "gauss")


def run(mode, site):
    renderer = Renderer(mode, site)
    r, t, ate = align(mode, site)
    path = ROOT / "eval/novel" / mode / site
    path.mkdir(exist_ok=True, parents=True)
    stats = []
    begin = time.monotonic()
    for f in sorted((ROOT / "eval/targets" / site).glob("*.npz")):
        target = np.load(f)
        rgb = cv2.resize(target["rgb"], (240, 180), interpolation=cv2.INTER_AREA)
        z = cv2.resize(
            target["z"].astype("f"), (240, 180), interpolation=cv2.INTER_NEAREST_EXACT
        )
        pose = target["pose"]
        a, b = np.cos(pose[3]), np.sin(pose[3])
        u, v = np.cos(pose[4]), np.sin(pose[4])
        rot = np.array([[b, -a, 0], [-a * v, -b * v, -u], [a * u, b * u, -v]]) @ r.T
        c = (pose[:3] - t) @ r.T
        mask = (z > 0.2) & (z < 7)
        imgs = [rgb]
        common = mask.copy()
        rows = []
        for kind in KINDS:
            start = time.monotonic()
            im, d = renderer.render(c, rot, kind)
            ms = (time.monotonic() - start) * 1e3
            valid = (d > 0) & mask
            imgs.append(im)
            if kind != "point":
                common &= valid
            diff = np.abs(z - d)
            rows.append(
                [
                    valid.sum(),
                    mask.sum(),
                    np.sum(valid & (diff < 0.10)),
                    diff[valid].clip(max=1).sum(),
                    np.square(im.astype("f")[mask] - rgb[mask]).mean()
                    if mask.any()
                    else 0,
                    ms,
                ]
            )
        for row, im in zip(rows, imgs[1:], strict=True):
            row.extend(
                [
                    np.sum(np.square(im.astype("f")[common] - rgb[common])) / 3,
                    common.sum(),
                ]
            )
        stats.append(rows)
        if len(stats) in (1, 5, 12, 24, 36, 48):
            assert cv2.imwrite(str(path / f"{f.stem}.png"), np.hstack(imgs)[:, :, ::-1])
    raw = np.array(stats)
    result = {"ate": ate, "n": len(stats)}
    for k, name in enumerate(KINDS):
        hit, total, good, mae, mse, ms, sq, n = raw[:, k].sum(0)
        result[name] = {
            "coverage": hit / total,
            "hit10": good / total,
            "mae1": mae / hit,
            "common": n / total,
            "psnr_common": 10 * np.log10(255**2 * n / sq),
            "psnr_black": 10 * np.log10(255**2 * len(stats) / mse),
            "ms": ms / len(stats),
        }
    np.save(path / "raw.npy", raw)
    (path / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        mode,
        site,
        round(time.monotonic() - begin, 1),
        np.round(
            [
                [result[k][j] for j in ("coverage", "hit10", "psnr_common")]
                for k in KINDS
            ],
            3,
        ).tolist(),
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for a in sys.argv[1:]:
        run(*a.split("/"))
