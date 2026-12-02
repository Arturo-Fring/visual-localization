#!/usr/bin/env python3
"""Выбрать по эталонному графу, настроить на validation и оценить фиксированный query."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json
from uirs.research.localization import select_views, rank_places, visual_graph


def predict(
    scores: np.ndarray, labels: list[str], chosen: list[int], minimum: int
) -> list[dict]:
    return [
        rank_places(row[chosen].tolist(), [labels[i] for i in chosen], minimum)
        for row in scores
    ]


def metrics(predictions: list[dict], truth: list[str]) -> dict:
    correct = [p["prediction"] == t for p, t in zip(predictions, truth)]
    accepted = [p["prediction"] != "unknown" for p in predictions]
    return {
        "n": len(truth),
        "accuracy": float(np.mean(correct)),
        "raw_top1_accuracy": float(
            np.mean(
                [
                    p["score"] > 0 and not p["tied"] and p["ranking"][0] == t
                    for p, t in zip(predictions, truth)
                ]
            )
        ),
        "macro_recall": float(
            np.mean(
                [
                    np.mean([c for c, t in zip(correct, truth) if t == label])
                    for label in sorted(set(truth))
                ]
            )
        ),
        "recall_at_3": float(
            np.mean([t in p["ranking"][:3] for p, t in zip(predictions, truth)])
        ),
        "rejected": int(len(truth) - sum(accepted)),
        "accepted_accuracy": sum(c and a for c, a in zip(correct, accepted))
        / sum(accepted)
        if any(accepted)
        else None,
        "confident_errors": sum(a and not c for c, a in zip(correct, accepted)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "reference_scores",
        "validation_scores",
        "query_scores",
        "reference_labels",
        "validation_labels",
        "query_labels",
    ):
        p.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    ref = np.load(a.reference_scores, allow_pickle=False)
    val = np.load(a.validation_scores, allow_pickle=False)
    ids = ref["reference_ids"].tolist()
    if ids != val["reference_ids"].tolist() or ids != ref["query_ids"].tolist():
        raise ValueError("Reference order mismatch")
    labels_map = json.loads(a.reference_labels.read_text())
    labels = [labels_map[i] for i in ids]
    val_map = json.loads(a.validation_labels.read_text())
    val_truth = [val_map[i] for i in val["query_ids"]]
    configurations = [
        {
            "method": "full",
            "budget": len(ids),
            "threshold": None,
            "selected": list(range(len(ids))),
        }
    ]
    for budget in (12, 24, 48):
        configurations.append(
            {
                "method": "uniform",
                "budget": budget,
                "threshold": None,
                "selected": select_views(ref["scores"], budget, "uniform", 8),
            }
        )
        for threshold in (8, 16, 32):
            configurations.append(
                {
                    "method": "greedy",
                    "budget": budget,
                    "threshold": threshold,
                    "selected": select_views(
                        ref["scores"], budget, "greedy", threshold
                    ),
                }
            )
    for config in configurations:
        alternatives = []
        for minimum in (8, 16, 32):
            preds = predict(val["scores"], labels, config["selected"], minimum)
            m = metrics(preds, val_truth)
            # Correct +1, accepted wrong -1, abstention 0; not calibrated probability.
            utility = (m["accuracy"] * m["n"] - m["confident_errors"]) / m["n"]
            alternatives.append({"minimum": minimum, "utility": utility, "metrics": m})
        best = max(alternatives, key=lambda r: (r["utility"], -r["minimum"]))
        config.update(
            minimum=best["minimum"],
            validation=alternatives,
            selected_ids=[ids[i] for i in config["selected"]],
        )
    # Freeze every configuration BEFORE query labels or query score matrix are opened.
    write_json(a.output / "frozen-configurations.json", configurations)
    query = np.load(a.query_scores, allow_pickle=False)
    if ids != query["reference_ids"].tolist():
        raise ValueError("Query reference order mismatch")
    predictions = [
        predict(query["scores"], labels, c["selected"], c["minimum"])
        for c in configurations
    ]
    write_json(
        a.output / "query-predictions-no-GT.json",
        {"query_ids": query["query_ids"].tolist(), "predictions": predictions},
    )
    query_map = json.loads(a.query_labels.read_text())
    truth = [query_map[i] for i in query["query_ids"]]
    reports = [
        {k: c[k] for k in ("method", "budget", "threshold", "minimum")}
        | metrics(pred, truth)
        for c, pred in zip(configurations, predictions)
    ]
    graph_stats = [
        {
            "threshold": t,
            "edges": sum(map(len, visual_graph(ref["scores"], t).values())) // 2,
        }
        for t in (8, 16, 32)
    ]
    write_json(
        a.output / "evaluation.json",
        {
            "results": reports,
            "graph_stats": graph_stats,
            "query_truth": truth,
            "inputs": {k: hash_file(v) for k, v in vars(a).items() if k != "output"},
            "limitations": "Controlled same-scene simulation; no unknown-place query and no physical graph inference; full reference has larger budget.",
        },
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for method, threshold in [
        ("uniform", None),
        ("greedy", 8),
        ("greedy", 16),
        ("greedy", 32),
    ]:
        rows = [
            r for r in reports if r["method"] == method and r["threshold"] == threshold
        ]
        ax.plot(
            [r["budget"] for r in rows],
            [r["accuracy"] for r in rows],
            "o-",
            label=f"{method}, edge={threshold}",
        )
    ax.axhline(reports[0]["accuracy"], color="k", ls="--", label=f"full ({len(ids)})")
    ax.set(
        xlabel="Reference budget",
        ylabel="Query place accuracy",
        ylim=(0, 1),
        title=f"RGB SIFT; {len(truth)} independent query views",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.output / "keyview-sensitivity.png", dpi=160)
    plt.close(fig)
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
