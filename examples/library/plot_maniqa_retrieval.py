"""Построить график MANIQA из сохранённого отчёта без повторного inference."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(report: Path) -> Path:
    """Сопоставить IQA score и число верных query top-1 для двух VPR-моделей."""
    data = json.loads(report.read_text())
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    for axis, model in zip(axes, ("cosplace", "eigenplaces")):
        comparison = data["correlations_with_independent_query_utility"][model]
        hits = np.asarray(comparison["hits"])
        for place in sorted(set(data["places"])):
            mask = np.asarray(data["places"]) == place
            axis.scatter(np.asarray(data["scores"])[mask], hits[mask],
                         label=place, alpha=.8)
        axis.set(title=f"{model}: ρ={comparison['overall_spearman']:.2f}",
                 xlabel="MANIQA score", ylabel="Верные query top-1")
        axis.grid(alpha=.25)
    axes[1].legend(fontsize=7)
    figure.tight_layout()
    destination = report.with_suffix(".png")
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


if __name__ == "__main__":
    plot(Path("docs/lab_evidence/2026-12-07/maniqa-retrieval-32.json"))
