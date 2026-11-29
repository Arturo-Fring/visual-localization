#!/usr/bin/env python3
"""Plot evaluation summaries; RGB scaled reconstruction and metric RGB-D stay separate."""

from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reconstruction", "pgo", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    reconstruction = json.loads(a.reconstruction.read_text())["results"]
    pgo = json.loads(a.pgo.read_text())["results"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(
        [
            r["method"]
            + "\n"
            + str(r["registered"])
            + "/"
            + str(r["input"])
            + " registered"
            for r in reconstruction
        ],
        [r["median_scaled_position_m"] for r in reconstruction],
    )
    axes[0].set(
        title="RGB reconstruction: evaluation scale aligned",
        ylabel="Median non-root position error (m)",
    )
    for offset, kind in enumerate(("forest", "pgo")):
        rows = [r for r in pgo if r["method"].endswith("-" + kind)]
        axes[1].bar(
            [i + (offset - 0.5) * 0.35 for i in range(len(rows))],
            [r["median_position_m"] for r in rows],
            width=0.35,
            label=kind,
        )
    axes[1].set_xticks([0, 1], ["SIFT", "SuperPoint+LightGlue"])
    axes[1].set(
        title="RGB-D: same metric edges, five non-root poses",
        ylabel="Median position error (m)",
    )
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(a.output / "geometry-comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
