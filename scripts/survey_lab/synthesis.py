"""Cross-check a rendered surface against a withheld photograph. No query data."""

import json
import sys

import numpy as np
from bank import project
from evaluate import truth
from infer import Policy
from inputs import ROOT, Frames
from vision import angle, extract, features, match


def measure(site, variant):
    folder = ROOT / site / variant
    policy = Policy(folder)
    m = policy.map
    f = Frames(site)
    # Poses of intermediate photos are used for diagnostics, never fed to the bank.
    real = truth(f, m["ids"])
    trials = []
    for a in range(0, len(real) - 3, 3):
        b = a + 3
        k = a + 1
        ids = [a, b]
        image = f.rgb(m["ids"][k])
        z = f.depth(m["ids"][k])
        p, d, _ = features(f, m["ids"][k], "xfeat")
        for method in ["single", "optimized", "local", "offset", "oracle"]:
            transforms = policy.neighbors(k)
            if method == "local" and not all(j in transforms for j in ids):
                continue
            frames = ids[:1] if method == "single" else ids
            poses = real if method == "oracle" else m["poses"]
            rel = np.linalg.inv(poses[k]) @ poses[frames]
            if method == "local":
                rel = np.array([transforms[j] for j in frames])
            if method == "offset":
                rel[1, 0, 3] += 0.12
            rgb, depth, votes = project(f, m["ids"][frames], rel, np.eye(4))
            uv, desc = extract(rgb, "xfeat")
            i, j = match(d, desc).T
            valid = (votes > 0) & (z > 0.25) & (z < 10)
            error = np.mean((rgb.astype(float) - image) ** 2, axis=2)

            def stats(mask, error=error, depth=depth, z=z):
                if not mask.any():
                    return None
                return {
                    "coverage": mask.mean(),
                    "psnr": 10 * np.log10(255**2 / max(0.001, error[mask].mean())),
                    "within": 0.0 + np.mean(abs(depth[mask] - z[mask]) < 0.08),
                }

            trials.append(
                {
                    "a": a,
                    "method": method,
                    "visible": stats(valid),
                    "confirmed": stats(valid & (votes > 1)),
                    "pairs": len(i),
                    "good": int((np.linalg.norm(p[i] - uv[j], axis=1) < 4).sum()),
                }
            )
    summary = {}
    for method in sorted({r["method"] for r in trials}):
        rows = [r for r in trials if r["method"] == method]
        summary[method] = {
            "n": len(rows),
            "median_matches": np.median([r["pairs"] for r in rows]),
            "median_aligned": np.median([r["good"] for r in rows]),
        }
        for key in ("visible", "confirmed"):
            values = [r[key] for r in rows if r[key]]
            if values:
                summary[method][key] = {
                    k: float(np.median([r[k] for r in values])) for k in values[0]
                }
    motion = np.linalg.inv(real[:-1]) @ real[1:]
    summary["turns"] = sum(
        int(np.linalg.norm(T[:3, 3]) < 0.05 and angle(T) > 10) for T in motion
    )
    print(site, summary, flush=True)
    (ROOT / f"{site}-synthesis.json").write_text(
        json.dumps({"summary": summary, "trials": trials})
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        measure(*job.split("/"))
