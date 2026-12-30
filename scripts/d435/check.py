from base import cv, depthcolor, load, np, out, panel, read

for n in ["self_head3", "self_body", "self_head4", "self_head4d"]:
    imgs = []
    for i in np.linspace(0, read(out / n / "audit.json")["good"] - 1, 24).astype(int):
        with load(n, i) as f:
            d = f["depth"] * 0.001
        imgs.append(panel(depthcolor(d, 0.75 if "head" in n else 1.6), i))
    cv.imwrite(
        str(out / (n + "_z.jpg")),
        np.vstack([np.hstack(imgs[i : i + 6]) for i in range(0, 24, 6)]),
    )
