"""Два уровня фильтрации ROOM и C-FFS на нативных ИК-кадрах."""

import onnxruntime as rt
import stereo
from base import csvfile, cv, fb, load, np, out


def run():
    cfg = rt.SessionOptions()
    cfg.intra_op_num_threads = 2
    session = rt.InferenceSession(
        ".lab/room/ffs.onnx",
        cfg,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    print(session.get_providers())

    def tensor(im):
        return np.repeat(im[None, None], 3, 1).astype("f")

    result = []
    for n in ("active_stereo", "passive_stereo"):
        p = out / n
        rows = []
        buckets = {}
        samples = {}
        for i in range(75):
            with load(n, i) as f:
                l, r, d = f["ir_left"], f["ir_right"], f["depth"] * 0.001
            d[d > 65.534] = 0
            raw = (
                stereo.match().compute(
                    *[
                        cv.copyMakeBorder(x, 0, 0, 128, 0, cv.BORDER_REPLICATE)
                        for x in (l, r)
                    ]
                )[:, 128:]
                / 16.0
            )
            lr = stereo.stereo(l, r, fb)
            ff = session.run(None, {"left_image": tensor(l), "right_image": tensor(r)})[
                0
            ][0, 0]

            def depth(x):
                return np.divide(fb, x, where=x > 0, out=np.zeros_like(x))

            maps = {"D4": d, "raw": depth(raw), "lr": lr, "ffs": depth(ff)}
            if i in (0, 37, 74):
                np.savez_compressed(
                    p / f"pair{i}.npz", **{k: v.astype("f") for k, v in maps.items()}
                )
            for k, x in maps.items():
                valid = x > 0
                both = valid & (d > 0)
                rows.append(
                    {
                        "i": i,
                        "method": k,
                        "valid": valid.mean(),
                        "only_D4": ((~valid) & (d > 0)).mean(),
                        "only_method": (valid & (d == 0)).mean(),
                        "both": both.mean(),
                        "over10": np.mean(abs(x[both] - d[both]) > 0.1 * d[both]),
                        "med": np.median(abs(x[both] - d[both])),
                    }
                )
                samples.setdefault(k, []).append(x[::5, ::5].astype("f"))
                for lo, hi in zip(
                    [0, 0.75, 1, 1.5, 2, 2.5, 3, 4], [0.75, 1, 1.5, 2, 2.5, 3, 4, 10]
                ):
                    m = (d > lo) & (d <= hi)
                    if not m.any():
                        continue
                    err = (x - d)[m & valid]
                    if len(err):
                        buckets.setdefault((k, lo, hi), []).append(
                            [
                                m.sum(),
                                len(err),
                                np.median(err),
                                *np.percentile(abs(err), [50, 90]),
                            ]
                        )
        csvfile(p / "stereo.csv", rows)
        stats = []
        for (k, lo, hi), v in buckets.items():
            count, ok, bias, med, p90 = np.array(v).T
            a = np.array(samples[k])
            support = np.sum(a > 0, 0)
            a[a == 0] = np.nan
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                z = np.nanmedian(a, 0)
                mad = np.nanmedian(abs(a - z), 0) * 1.4826
            mask = (z > lo) & (z <= hi) & (support >= 60)
            stats.append(
                {
                    "method": k,
                    "lo": lo,
                    "hi": hi,
                    "frames": len(count),
                    "available": sum(ok) / sum(count),
                    "bias": np.median(bias),
                    "med": np.median(med),
                    "p90": np.median(p90),
                    "temporal_n": mask.sum(),
                    "temporal_mad": np.median(mad[mask]) if mask.any() else None,
                }
            )
        csvfile(p / "range.csv", stats)
        for k in maps:
            row = {
                j: np.mean([r[j] for r in rows if r["method"] == k])
                for j in rows[0]
                if j not in ("i", "method")
            }
            print(n, k, row)
            result.append(dict(name=n, method=k, **row))
    csvfile(out / "stereo.csv", result)


if __name__ == "__main__":
    run()
