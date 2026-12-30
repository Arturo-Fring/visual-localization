"""Раздельный кэш станций и запросов. У запроса только RGB."""

import sys
from concurrent.futures import ThreadPoolExecutor

import torch
from base import cv, load, np, out, points, read
from features import local
from modules.xfeat import XFeat
from PIL import Image
from windows import root, sites

sys.path.insert(0, "scripts/relay")
from encode import model

dev = ["query_01", "stereo_query"]


def fetch(key):
    n, i = key
    with load(n, i) as f:
        im = f["rgb_original"]
        z = None if n in dev else cv.medianBlur(f["depth"], 3)
    small = cv.resize(im, (480, 360), interpolation=cv.INTER_AREA)
    uv, d = local(small)
    return im, small, z, uv, d


@torch.inference_mode()
def run():
    torch.manual_seed(42)
    net = XFeat()
    enc = model(save=False)
    with ThreadPoolExecutor(3) as pool:
        for name in sites + dev:
            keys = (
                read(out / name / "keys.json")
                if name in sites
                else [(name, i) for i in range(read(out / name / "audit.json")["good"])]
            )
            folder = root / name / "features"
            folder.mkdir(exist_ok=True, parents=True)
            for start in range(0, len(keys), 6):
                if all(
                    (folder / f"{j}.npz").exists()
                    for j in range(start, min(len(keys), start + 6))
                ):
                    continue
                data = list(pool.map(fetch, keys[start : start + 6]))
                x = net.detectAndCompute(
                    torch.from_numpy(np.stack([v[0] for v in data]))
                    .cuda()
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255,
                    top_k=512,
                )
                vec = torch.stack(
                    [enc.transform(Image.fromarray(v[1])) for v in data]
                ).cuda()
                vec = enc.model.aggregation(enc.model.backbone(vec)).cpu().numpy()
                for j, ((_, small, z, u, d), xf, v) in enumerate(
                    zip(data, x, vec), start
                ):
                    a = xf["keypoints"].cpu().numpy()
                    b = xf["descriptors"].cpu().numpy()
                    val = {
                        "s": u,
                        "sd": d.astype("f2"),
                        "x": (a + 0.5) * 0.75 - 0.5,
                        "xd": b.astype("f2"),
                        "vec": v,
                    }
                    if z is not None:
                        yy, xx = np.mgrid[6:360:12, 6:480:12]
                        for k, p in [
                            ("s", u),
                            ("x", val["x"]),
                            ("tiles", np.stack([xx.ravel(), yy.ravel()], 1)),
                        ]:
                            val[k + "3"] = points((p + 0.5) / 0.75 - 0.5, z).astype("f")
                        val["luma"] = cv.cvtColor(small, cv.COLOR_RGB2GRAY)[
                            yy, xx
                        ].ravel()
                    tmp = folder / f"{j}.tmp.npz"
                    np.savez(tmp, **val)
                    tmp.replace(folder / f"{j}.npz")
                if start % 120 == 0:
                    print(name, start)


if __name__ == "__main__":
    run()
