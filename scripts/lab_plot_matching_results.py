#!/usr/bin/env python3
"""Построить сравнение соответствий, инлайеров и ошибок из evaluation.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    """Сохранить PNG без повторного запуска извлечения признаков."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(args.evaluation.read_text())["summary"]
    names = [row["method"] for row in rows]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for axis, key, title in zip(
        axes,
        ("median_matches", "median_inliers", "median_direction_error_deg"),
        ("Matches", "RANSAC inliers", "Translation direction error (deg)"),
    ):
        axis.bar(names, [row[key] for row in rows])
        axis.set_title(title)
        axis.tick_params(axis="x", labelrotation=25)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(args.output, dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    main()
