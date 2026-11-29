#!/usr/bin/env python3
"""Evaluation-only acquisition plots: true poses never feed localization."""

from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    data = json.loads(a.audit.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sheet = Image.new("RGB", (4 * 320, 3 * 260), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (split, record) in enumerate(data["splits"].items()):
        capture = Path(record["capture"])
        rows = json.loads((capture / "observations.json").read_text())
        poses = np.array(
            [
                json.loads((capture / "evaluation" / (r["id"] + ".json")).read_text())[
                    "actual_xyz_rpy"
                ]
                for r in rows
            ]
        )
        axes[0].scatter(poses[:, 0], poses[:, 1], label=split, alpha=0.6)
        axes[1].scatter(poses[:, 5] * 180 / np.pi, poses[:, 2], label=split, alpha=0.6)
        for col, i in enumerate(np.linspace(0, len(rows) - 1, 4, dtype=int)):
            image = Image.open(capture / rows[i]["rgb"])
            sheet.paste(image, (col * 320, index * 260))
            draw.text((col * 320 + 5, index * 260 + 242), rows[i]["id"], fill="black")
    axes[0].set(
        xlabel="World x (m)",
        ylabel="World y (m)",
        title="Acquisition positions; not traversability",
    )
    axes[1].set(
        xlabel="Camera yaw (degrees)",
        ylabel="Height (m)",
        title="Held-out directions and heights",
    )
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(a.output / "split-coverage.png", dpi=160)
    plt.close(fig)
    sheet.save(a.output / "contact-sheet.png")


if __name__ == "__main__":
    main()
