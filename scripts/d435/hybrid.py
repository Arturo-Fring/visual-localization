"""Локальный контроль Pi3X только по RGB и K. Глубина участвует после вывода."""

import torch
from base import R, cv, groups, load, np, out
from neural import model


@torch.inference_mode()
def run():
    torch.manual_seed(42)
    net = model("pix")
    for site, seq in {
        "lab1": [(0, 90, 6), (0, 114, 6), (1, 530, 7)],
        "lab2": [(0, 225, 6), (0, 249, 6), (1, 450, 6)],
        "head": [(0, 10, 5), (0, 30, 5), (0, 50, 5), (0, 70, 5), (0, 90, 5)],
        "body": [(0, 440, 9), (0, 476, 9), (0, 512, 9), (0, 548, 9), (0, 584, 9)],
    }.items():
        for j, (idx, start, step) in enumerate(seq):
            n = groups[site][idx]
            ids = np.arange(9) * step + start
            imgs = []
            for i in ids:
                with load(n, i) as f:
                    imgs.append(
                        cv.resize(
                            f["rgb_original"], (336, 252), interpolation=cv.INTER_AREA
                        )
                    )
            k = R.copy()
            k[:2, 2] += 0.5
            k[:2] *= 336 / 640
            batch = (
                torch.from_numpy(np.stack(imgs))
                .cuda()
                .permute(0, 3, 1, 2)
                .float()[None]
                / 255.0
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = net(
                    batch,
                    intrinsics=torch.tensor(
                        k, dtype=torch.float32, device="cuda"
                    ).repeat(1, 9, 1, 1),
                )
            T = r["camera_poses"][0].float().cpu().numpy()
            z = r["local_points"][0, ..., 2].float().cpu().numpy()
            assert np.isfinite(T).all() and np.isfinite(z).all()
            np.savez(out / site / f"pix{j}.npz", name=n, ids=ids, T=T, z=z.astype("f2"))
            print(site, j, np.median(z), torch.cuda.max_memory_reserved() / 2**30)
            del r


if __name__ == "__main__":
    run()
