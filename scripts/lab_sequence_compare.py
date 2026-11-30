#!/usr/bin/env python3
"""Frozen-observation topological inference ablations; GT loaded only for metrics."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import hash_file, write_json
from uirs.workflows.sequence_localization import (
    aligned_reference_labels,
    node_scores,
    reference_visual_graph,
    infer_all,
)


def metrics(
    prediction: list[str], labels: list[str], posterior: np.ndarray | None
) -> dict:
    known = np.array([label != "unknown" for label in labels])
    accepted = np.array([label != "unknown" for label in prediction])
    correct = np.array(prediction) == np.array(labels)
    nodes = sorted(set(labels) - {"unknown"})
    result = {
        "frames": len(labels),
        "known_frames": int(known.sum()),
        "unknown_frames": int((~known).sum()),
        "known_accuracy": float(correct[known].mean()) if known.any() else None,
        "known_macro_accuracy": (
            float(np.mean([correct[np.array(labels) == n].mean() for n in nodes]))
            if nodes
            else None
        ),
        "accepted_known_accuracy": (
            float(correct[known & accepted].mean())
            if (known & accepted).any()
            else None
        ),
        "known_reject_rate": float((~accepted)[known].mean()) if known.any() else None,
        "unknown_recall": float((~accepted)[~known].mean()) if (~known).any() else None,
        "unknown_precision": (
            float((~known)[~accepted].mean()) if (~accepted).any() else None
        ),
    }
    if posterior is not None:
        result["mean_entropy_nats"] = float(
            -(posterior * np.log(posterior.clip(1e-300))).sum(axis=1).mean()
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    topology = json.loads((args.dataset / "map.json").read_text())
    nodes = [area["id"] for area in topology["areas"]]
    indexes, vectors = {}, {}
    for split in ("reference", "validation", "query"):
        indexes[split] = json.loads((args.dataset / f"{split}.json").read_text())[
            "frames"
        ]
        info = json.loads((args.features / f"{split}.json").read_text())
        if info["input_sha256"] != hash_file(args.dataset / f"{split}.json") or info[
            "ids"
        ] != [r["id"] for r in indexes[split]]:
            raise ValueError("Descriptor rows do not match sequence")
        if info["descriptors_sha256"] != hash_file(args.features / f"{split}.npy"):
            raise ValueError("Descriptor checksum mismatch")
        vectors[split] = np.load(args.features / f"{split}.npy", allow_pickle=False)
    reference_labels = aligned_reference_labels(
        topology["observations"], [row["id"] for row in indexes["reference"]]
    )
    lengths = np.zeros((len(nodes), len(nodes)))
    for edge in topology["physical_edges"]:
        a, b = nodes.index(edge["source"]), nodes.index(edge["target"])
        lengths[a, b] = lengths[b, a] = edge["length_m"]
    labels = {}
    summary = []
    # Budgets chosen before query evaluation, preserving at least one view per place.
    for budget in (None, 12):
        selected = []
        for node in nodes:
            candidates = np.array(
                [i for i, label in enumerate(reference_labels) if label == node]
            )
            take = (
                candidates
                if budget is None
                else candidates[
                    np.linspace(0, len(candidates) - 1, min(budget, len(candidates)))
                    .round()
                    .astype(int)
                ]
            )
            selected.extend(take.tolist())
        selected = sorted(selected)
        name = "all" if budget is None else f"uniform{budget}-per-place"
        selected_labels = [reference_labels[i] for i in selected]
        reference = vectors["reference"][selected]
        val_similarity = vectors["validation"] @ reference.T
        val_scores = node_scores(val_similarity, selected_labels, nodes)
        # Validation is known-only by route design. Quantile, not query-tuned.
        threshold = float(np.quantile(val_scores.max(axis=1), 0.05))
        write_json(
            args.output / f"{name}-selection.json",
            {
                "selected_ids": [indexes["reference"][i]["id"] for i in selected],
                "excluded_ids": [
                    row["id"]
                    for i, row in enumerate(indexes["reference"])
                    if i not in selected
                ],
                "rejection_threshold": threshold,
                "calibration": "validation max-cosine lower 5% quantile; known-only",
            },
        )
        for visual_threshold in (0.80, 0.90, 0.95):
            visual = reference_visual_graph(
                reference, selected_labels, nodes, visual_threshold
            )
            graph_name = f"{name}-visual{visual_threshold:.2f}"
            write_json(
                args.output / f"{graph_name}-graphs.json",
                {
                    "nodes": nodes,
                    "physical_lengths_m": lengths.tolist(),
                    "visual_adjacency": visual.tolist(),
                    "visual_threshold": visual_threshold,
                    "edge_semantics": "visual similarity != traversability",
                },
            )
            for split in ("validation", "query"):
                frames = indexes[split]
                similarity = vectors[split] @ reference.T
                scores = node_scores(similarity, selected_labels, nodes)
                times = [row["stamp"] for row in frames]
                output = infer_all(
                    scores,
                    times,
                    lengths,
                    visual,
                    [row["odom_distance_m"] for row in frames],
                )
                rejected = scores.max(axis=1) < threshold
                prefix = f"{graph_name}-{split}"
                np.savez_compressed(
                    args.output / f"{prefix}-scores.npz",
                    similarities=similarity,
                    node_scores=scores,
                    selected_indexes=np.array(selected),
                )
                # Produce predictions before opening evaluation labels.
                records = {}
                for method, result in output.items():
                    prediction = [nodes[i] for i in result["prediction"]]
                    emitted = [
                        "unknown" if reject else place
                        for reject, place in zip(rejected, prediction)
                    ]
                    records[method] = {
                        "ids": [r["id"] for r in frames],
                        "prediction": emitted,
                        "unrejected_prediction": prediction,
                        "causal": result["causal"],
                        "posterior": (
                            None
                            if result["posterior"] is None
                            else result["posterior"].tolist()
                        ),
                    }
                write_json(args.output / f"{prefix}-predictions.json", records)
                if split not in labels:
                    truth = json.loads(
                        (args.dataset / f"evaluation/{split}.json").read_text()
                    )["labels"]
                    if [r["id"] for r in truth] != [r["id"] for r in frames]:
                        raise ValueError("Evaluation identities disagree")
                    labels[split] = [row["place"] for row in truth]
                for method, result in output.items():
                    summary.append(
                        {
                            "selection": name,
                            "reference_count": len(selected),
                            "visual_threshold": visual_threshold,
                            "split": split,
                            "method": method,
                            "causal": result["causal"],
                            **metrics(
                                records[method]["prediction"],
                                labels[split],
                                result["posterior"],
                            ),
                        }
                    )
    write_json(args.output / "summary.json", summary)
    write_json(
        args.output / "provenance.json",
        {
            "dataset": str(args.dataset.resolve()),
            "features": str(args.features.resolve()),
            "map_sha256": hash_file(args.dataset / "map.json"),
            "dataset_hashes": {
                split: hash_file(args.dataset / f"{split}.json") for split in indexes
            },
            "model_sha256": hash_file(args.features / "model.json"),
            "parameters": {
                "temperature": 0.07,
                "time_rate_per_second": 0.2,
                "uniform_recovery": 0.02,
            },
            "rejection_policy": "shared observation-only rejection; hidden belief continues across unknown frames",
            "limitations": [
                "Single static house, only four route-conditioned places; correlated frames are not independent trials",
                "Similarity softmax is a pseudo-likelihood, not a calibrated posterior",
                "Viterbi uses future frames; compare separately from causal methods",
                "Edge length is authored route length, not measured query displacement",
                "No RGB-D or GT information supplied to visual scores or inference",
            ],
        },
    )
    for row in summary:
        if (
            row["split"] == "query"
            and row["selection"] == "all"
            and row["visual_threshold"] == 0.90
        ):
            print(
                row["method"],
                row["known_accuracy"],
                "unknown recall",
                row["unknown_recall"],
            )


if __name__ == "__main__":
    main()
