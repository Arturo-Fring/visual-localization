"""Полный проход по кадрам и выборочная проверка сходства удалённых видов."""

import hashlib
import zipfile
from concurrent.futures import ProcessPoolExecutor

from base import (
    D,
    E,
    K,
    R,
    cal,
    csvfile,
    cv,
    depthcolor,
    np,
    out,
    panel,
    read,
    save,
    src,
)


def compare(a, b):
    (u, x), (v, y) = a, b
    if x is None or y is None or min(len(x), len(y)) < 6:
        return 0, 0.0
    m = [
        (p.queryIdx, p.trainIdx)
        for p, q in cv.BFMatcher(cv.NORM_HAMMING).knnMatch(x, y, k=2)
        if p.distance < 0.78 * q.distance
    ]
    if len(m) < 6:
        return 0, 0.0
    i, j = np.array(m).T
    _, mask = cv.findHomography(u[i], v[j], cv.RANSAC, 3, maxIters=200)
    if mask is None or not mask.any():
        return 0, 0.0
    sel = mask.ravel() > 0
    return int(sel.sum()), float(
        np.median(np.linalg.norm(u[i][sel] - v[j][sel], axis=1))
    )


def audit(d):
    cv.setRNGSeed(42)
    n = d.name
    p = out / n
    p.mkdir(exist_ok=True)
    files = sorted((d / "frames").glob("*.npz"))
    a = {"name": n, "files": len(files), "bad": [], "good": 0}
    if not files:
        return a
    c = cal(n)
    summary = d / "capture_summary.json"
    a.update(
        summary=read(summary) if summary.exists() and summary.stat().st_size else None,
        emitter=c.get("emitter_enabled"),
        fps=c["fps"],
    )
    assert (
        np.allclose(K(c["depth_intrinsics"]), D)
        and np.allclose(K(c["rgb_intrinsics"]), R)
        and np.isclose(c["depth_scale_m"], 0.001)
    )
    assert not any(c[s + "_intrinsics"]["coeffs"] != [0] * 5 for s in ("rgb", "depth"))
    if "extrinsics" in c:
        t = {k: np.array(v) for k, v in c["extrinsics"].items()}
        keys = list(c["intrinsics"])
        for k in ("ir_left", "ir_right"):
            assert np.allclose(K(c["intrinsics"][k]), D)

        def T(i, j):
            return t["T_" + i + "_from_" + j] if i != j else np.eye(4)

        a["closure"] = max(
            abs(T(i, j) @ T(j, k) - T(i, k)).max()
            for i in keys
            for j in keys
            for k in keys
        )
        assert all(
            abs(np.linalg.det(v[:3, :3]) - 1) < 1e-5
            and np.allclose(v[:3, :3].T @ v[:3, :3], np.eye(3), atol=1e-6)
            for v in t.values()
        )
        assert (
            np.allclose(T("rgb_original", "depth"), E)
            and np.allclose(T("depth", "ir_left"), np.eye(4))
            and np.isclose(-T("ir_right", "ir_left")[0, 3], c["baseline_m"])
        )
    else:
        keys = ["depth", "rgb_original"]
    orb = cv.ORB_create(400, fastThreshold=12)
    rows = []
    sample = {}
    pics = []
    hist = np.zeros(65536, np.int64)
    pick = np.linspace(0, sum(f.stat().st_size > 0 for f in files) - 1, 20).astype(int)
    prev = None
    for f in files:
        i = int(f.stem)
        try:
            with np.load(f) as z:
                arr = {k: z[k] for k in z}
            for k in [*keys, "rgb"]:
                assert arr[k].shape == (
                    (480, 640, 3) if "rgb" in k else (480, 640)
                ) and arr[k].dtype == ("uint16" if k == "depth" else "uint8")
        except (
            OSError,
            EOFError,
            ValueError,
            AssertionError,
            KeyError,
            zipfile.BadZipFile,
        ) as e:
            a["bad"].append([i, str(e)])
            continue
        im = arr["rgb_original"]
        z = arr["depth"]
        g = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
        hist += np.bincount(z.ravel(), minlength=65536)
        kp, des = orb.detectAndCompute(g, None)
        ft = np.float32([x.pt for x in kp]), des
        cnt, motion = compare(prev, ft) if prev else (0, 0)
        prev = ft
        if len(rows) % max(1, len(files) // 36) == 0:
            sample[i] = ft
        for _ in range(np.count_nonzero(pick == len(rows))):
            pics.append(
                np.vstack([panel(im[:, :, ::-1], i), panel(depthcolor(z * 0.001), i)])
            )
        rec = {
            "i": i,
            "host": float(arr["host_elapsed_s"]),
            "saturated": np.mean(z == 65535),
            "valid": np.mean((z > 0) & (z < 65535)),
            "usable": np.mean((z >= 250) & (z <= 4000)),
            "lap": cv.Laplacian(g, cv.CV_32F).var(),
            "gray": g.mean(),
            "dark": np.mean(g <= 10),
            "bright": np.mean(g >= 245),
            "keypoints": len(kp),
            "adj": cnt,
            "shift": motion,
        }
        for k in keys:
            rec[k + "_hash"] = hashlib.blake2b(arr[k], digest_size=12).hexdigest()
            rec[k + "_ms"] = float(
                arr[("color" if k == "rgb_original" else k) + "_timestamp_ms"]
            )
            if k + "_frame_number" in arr:
                rec[k + "_no"] = int(arr[k + "_frame_number"])
                rec[k + "_domain"] = str(arr[k + "_timestamp_domain"])
        rows.append(rec)
    csvfile(p / "frames.csv", rows)
    if not rows:
        return a
    a["good"] = len(rows)
    cv.imwrite(
        str(p / "sheet.jpg"),
        np.vstack([np.hstack(pics[j : j + 5]) for j in range(0, 20, 5)]),
    )

    def col(k):
        return np.array([r[k] for r in rows])

    def pct(x):
        return np.percentile(x, [10, 50, 90]).round(5)

    a.update(
        seconds=np.ptp(col("host")),
        rate=(len(rows) - 1) / np.ptp(col("host")) if len(rows) > 1 else None,
        depth_m=np.searchsorted(
            hist[1:-1].cumsum(), hist[1:-1].sum() * np.array([0.1, 0.5, 0.9])
        )
        * 0.001
        + 0.001,
        skew_ms=pct(col("rgb_original_ms") - col("depth_ms")),
        abs_skew95=np.percentile(abs(col("rgb_original_ms") - col("depth_ms")), 95),
    )
    for k in keys:
        dt = np.diff(col(k + "_ms"))
        numbered = k + "_no" in rows[0]
        di = np.diff(col(k + "_no")) if numbered else np.rint(dt * c["fps"] / 1000)
        a[k] = {
            "duplicates": len(rows) - len(set(col(k + "_hash"))),
            "repeats": int(sum(di == 0)),
            "drops": int(np.maximum(di - 1, 0).sum()),
            "back": int(sum(dt < 0)),
            "max_dt": max(dt, default=None),
            "domain": np.unique(col(k + "_domain")).tolist() if numbered else None,
            "max_skew": max(abs(col(k + "_ms") - col("depth_ms"))),
        }
    for k in [
        "saturated",
        "valid",
        "usable",
        "lap",
        "gray",
        "dark",
        "bright",
        "keypoints",
        "adj",
        "shift",
    ]:
        a[k] = pct(col(k))
    a["adj_weak"] = int(sum(col("adj")[1:] < 12))
    far = [
        {"i": i, "j": j, "H": compare(x, y)[0]}
        for i, x in sample.items()
        for j, y in sample.items()
        if j - i >= max(45, len(files) // 5)
    ]
    csvfile(p / "far.csv", far)
    a.update(
        far=len(far),
        far20=sum(r["H"] >= 20 for r in far),
        best=max(far, key=lambda r: r["H"], default=None),
    )
    save(p / "audit.json", a)
    print(n, a["good"], a["valid"], a["adj"], a["far20"])
    return a


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        save(
            out / "inventory.json",
            list(pool.map(audit, sorted(x.parent for x in src.glob("*/frames")))),
        )
