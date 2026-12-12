"""Измерение качества заранее вычисленного прогноза по сериям и направлениям."""

import json
import sys

import numpy as np
from field_data import N_DIR, RINGS, ROOT
from learn import labels, lookup
from sklearn.metrics import log_loss, roc_auc_score


def measure(site, version):
    p = ROOT / site
    tab = dict(np.load(p / "features.npz"))
    xy, yaw, d = labels(site, "probes")
    data = np.load(p / "eval/probes.npz")
    y = d < 0.25
    pred = {
        k: a[lookup(tab, xy, yaw)]
        for k, a in np.load(p / f"forecast{version}.npz").items()
    }
    report = {}
    limit = RINGS * N_DIR
    for group, idx in [
        ("rings", np.arange(limit)),
        ("runs", np.arange(limit, len(d))),
        ("clean", np.flatnonzero(~data["stress"])),
        ("stress", np.flatnonzero(data["stress"])),
    ]:
        t = y[idx]
        scores = {}
        for k, q in pred.items():
            a = q[idx]
            bins = []
            for j in range(10):
                ok = np.minimum(9, (a * 10).astype(int)) == j
                if ok.any():
                    bins.append(
                        [int(ok.sum()), float(a[ok].mean()), float(t[ok].mean())]
                    )
            scores[k] = {
                "brier": float(np.mean((a - t) ** 2)),
                "auc": float(roc_auc_score(t, a)),
                "logloss": float(
                    log_loss(t, np.clip(a, 1e-6, 1 - 1e-6), labels=[0, 1])
                ),
                "bins": bins,
                "ece": sum(n * abs(f - g) for n, f, g in bins) / len(t),
            }
            if group == "rings":
                truth = t.reshape(-1, N_DIR)
                guess = a.reshape(-1, N_DIR)
                positive = truth[:, :, None] & ~truth[:, None, :]
                delta = (guess[:, :, None] - guess[:, None, :])[positive]
                scores[k].update(
                    direction=float(np.mean((delta > 0) + 0.5 * (delta == 0))),
                    top=int(truth[np.arange(RINGS), guess.argmax(1)].sum()),
                    bottom=int(truth[np.arange(RINGS), guess.argmin(1)].sum()),
                )
        report[group] = {
            "n": len(idx),
            "success": int(t.sum()),
            "gross": int((d[idx] > 2).sum()),
            "valid": int(np.isfinite(d[idx]).sum()),
            "scores": scores,
        }
        if group in ("rings", "runs"):
            print(
                site,
                version,
                group,
                t.sum(),
                [
                    (
                        k,
                        round(v["brier"], 3),
                        round(v["auc"], 3),
                        round(v.get("direction", 0), 2),
                    )
                    for k, v in scores.items()
                    if k
                    in [
                        "constant",
                        "fisher",
                        "coverage",
                        "pose_trees",
                        "weighted",
                        "full",
                        "full_trees",
                        "no_dino_trees",
                    ]
                ],
            )
    (p / f"eval/calibration{version}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    for s in sys.argv[2:]:
        measure(s, int(sys.argv[1]))
