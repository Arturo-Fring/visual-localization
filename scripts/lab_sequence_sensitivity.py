#!/usr/bin/env python3
"""Post-hoc sensitivity and controlled belief-loss tests on saved emissions.

This exploratory query analysis does NOT select parameters for the main result.
A future confirmatory experiment must freeze choices and collect a new query.
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from uirs.methods.sequence_inference import filter_sequence
from uirs.research.lab import write_json, hash_file
from lab_sequence_compare import metrics


def first_stable_correct(
    prediction: list[str], truth: list[str], times: np.ndarray, start: int
) -> float | None:
    """Delay until three consecutive correct, non-unknown decisions (evaluation only)."""
    for index in range(start, len(truth) - 2):
        if all(
            truth[k] != "unknown" and prediction[k] == truth[k]
            for k in range(index, index + 3)
        ):
            return float(times[index] - times[start])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    read = lambda p: json.loads(p.read_text())
    graphs = read(args.results / "all-visual0.90-graphs.json")
    nodes = graphs["nodes"]
    lengths = np.array(graphs["physical_lengths_m"])
    physical = (lengths > 0).astype(float)
    complete = np.ones_like(physical) - np.eye(len(nodes))
    frames = read(args.dataset / "query.json")["frames"]
    times = np.array([r["stamp"] for r in frames])
    odom = np.array([r["odom_distance_m"] for r in frames])
    scores = np.load(args.results / "all-visual0.90-query-scores.npz")["node_scores"]
    threshold = read(args.results / "all-selection.json")["rejection_threshold"]
    evaluation = read(args.dataset / "evaluation/query.json")["labels"]
    provenance = read(args.results / "provenance.json")
    saved_predictions = read(args.results / "all-visual0.90-query-predictions.json")
    ids = [row["id"] for row in frames]
    if (
        len(ids) != len(set(ids))
        or [row["id"] for row in evaluation] != ids
        or any(result["ids"] != ids for result in saved_predictions.values())
    ):
        raise ValueError("Sensitivity sequence identities disagree")
    if provenance["map_sha256"] != hash_file(args.dataset / "map.json") or provenance[
        "dataset_hashes"
    ]["query"] != hash_file(args.dataset / "query.json"):
        raise ValueError("Sensitivity dataset differs from evaluated inputs")
    truth = [r["place"] for r in evaluation]
    rejected = scores.max(axis=1) < threshold
    summaries = []
    artifacts = {}
    for rate in (0.05, 0.2, 1.0):
        for graph_name, graph in [
            ("temporal", complete),
            ("physical", physical),
            ("no_edges", np.zeros_like(physical)),
        ]:
            posterior = filter_sequence(scores, times.tolist(), graph, rate=rate)
            prediction = [
                "unknown" if rejected[i] else nodes[n]
                for i, n in enumerate(posterior.argmax(axis=1))
            ]
            summaries.append(
                {
                    "experiment": "transition_rate",
                    "graph": graph_name,
                    "rate": rate,
                    **metrics(prediction, truth, posterior),
                }
            )
            artifacts[f"{graph_name}-rate{rate}"] = {
                "posterior": posterior.tolist(),
                "prediction": prediction,
            }
    # Controlled loss of belief at a fixed index; never select injection from GT.
    lost = len(frames) // 3
    for graph_name, graph in [("temporal", complete), ("physical", physical)]:
        for recovery in (0.0, 0.02, 0.1):
            for state in range(len(nodes)):
                initial = np.zeros(len(nodes))
                initial[state] = 1
                posterior = filter_sequence(
                    scores[lost:],
                    times[lost:].tolist(),
                    graph,
                    initial=initial,
                    recovery=recovery,
                )
                prediction = [
                    "unknown" if rejected[lost + i] else nodes[n]
                    for i, n in enumerate(posterior.argmax(axis=1))
                ]
                key = f"{graph_name}-lost-state{state}-recovery{recovery}"
                artifacts[key] = {
                    "start_index": lost,
                    "posterior": posterior.tolist(),
                    "prediction": prediction,
                }
                summaries.append(
                    {
                        "experiment": "belief_loss",
                        "graph": graph_name,
                        "recovery": recovery,
                        "injected_state": nodes[state],
                        "injection_index": lost,
                        "injection_was_wrong": truth[lost] != nodes[state],
                        "stable_recovery_s": first_stable_correct(
                            prediction, truth[lost:], times[lost:], 0
                        ),
                        **metrics(prediction, truth[lost:], posterior),
                    }
                )
    for scale in (0.0, 0.5, 1.0, 1.5):
        posterior = filter_sequence(
            scores, times.tolist(), lengths, distance_increments=(odom * scale).tolist()
        )
        prediction = [
            "unknown" if rejected[i] else nodes[n]
            for i, n in enumerate(posterior.argmax(axis=1))
        ]
        summaries.append(
            {
                "experiment": "odometry_scale",
                "scale": scale,
                **metrics(prediction, truth, posterior),
            }
        )
        artifacts[f"odometry-scale{scale}"] = {
            "posterior": posterior.tolist(),
            "prediction": prediction,
        }
    # Fixed missing-observation window; neutral likelihood, no fabricated image.
    start, stop = len(frames) // 2, len(frames) // 2 + 10
    masked = scores.copy()
    masked[start:stop] = 0
    for graph_name, graph in [("temporal", complete), ("physical", physical)]:
        posterior = filter_sequence(masked, times.tolist(), graph)
        prediction = [
            "unknown" if rejected[i] else nodes[n]
            for i, n in enumerate(posterior.argmax(axis=1))
        ]
        prediction[start:stop] = ["unknown"] * (stop - start)
        summaries.append(
            {
                "experiment": "image_dropout",
                "graph": graph_name,
                "window": [start, stop],
                "stable_recovery_after_window_s": first_stable_correct(
                    prediction, truth, times, stop
                ),
                **metrics(prediction, truth, posterior),
            }
        )
        artifacts[f"{graph_name}-dropout"] = {
            "posterior": posterior.tolist(),
            "prediction": prediction,
        }
    write_json(args.output / "summary.json", summaries)
    write_json(args.output / "predictions.json", artifacts)
    write_json(
        args.output / "provenance.json",
        {
            "scores_sha256": hash_file(
                args.results / "all-visual0.90-query-scores.npz"
            ),
            "parameters": "main settings unchanged; sweeps are exploratory query analysis",
            "unknown_policy": "shared validation threshold; no per-method tuning",
            "belief_loss": "reset to each possible state at N//3; report wrong and correct-prior controls; not a physical teleport",
            "dropout": "ten neutral-emission frames at N//2; reject during missing frames",
        },
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for name in ("temporal", "physical", "no_edges"):
        rows = [
            r
            for r in summaries
            if r["experiment"] == "transition_rate" and r["graph"] == name
        ]
        axes[0].plot(
            [r["rate"] for r in rows],
            [r["known_accuracy"] for r in rows],
            "o-",
            label=name,
        )
    axes[0].set(
        xlabel="departure rate [1/s]",
        ylabel="known query accuracy",
        title="Same emissions; different transitions",
        xscale="log",
    )
    axes[0].legend()
    rows = [r for r in summaries if r["experiment"] == "odometry_scale"]
    axes[1].plot([r["scale"] for r in rows], [r["known_accuracy"] for r in rows], "o-")
    axes[1].set(
        xlabel="wheel odometry distance multiplier",
        ylabel="known query accuracy",
        title="Physical graph + odometry sensitivity",
    )
    fig.savefig(args.output / "sensitivity.png", dpi=150)
    plt.close(fig)
    print(
        json.dumps([r for r in summaries if r["experiment"] == "belief_loss"], indent=2)
    )


if __name__ == "__main__":
    main()
