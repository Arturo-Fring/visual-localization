"""Evaluation-only metrics for place predictions, never used during inference."""

from __future__ import annotations

import numpy as np


def place_metrics(prediction: list[str], labels: list[str],
                  posterior: np.ndarray | None = None) -> dict:
    """Known accuracy, unknown rejection and uncertainty for aligned frame IDs.

    `unknown` is an explicit rejection/annotation category. Known rejections
    count as errors. Posterior entropy is in nats and is only descriptive;
    model softmax scores are not calibrated probabilities by default.
    """
    if len(prediction) != len(labels) or posterior is not None and posterior.shape[0] != len(labels):
        raise ValueError("Prediction, labels and posterior must align")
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
            if nodes else None
        ),
        "accepted_known_accuracy": (
            float(correct[known & accepted].mean()) if (known & accepted).any() else None
        ),
        "known_reject_rate": float((~accepted)[known].mean()) if known.any() else None,
        "unknown_recall": float((~accepted)[~known].mean()) if (~known).any() else None,
        "unknown_precision": float((~known)[~accepted].mean()) if (~accepted).any() else None,
    }
    if posterior is not None and len(posterior):
        result["mean_entropy_nats"] = float(
            -(posterior * np.log(posterior.clip(1e-300))).sum(axis=1).mean()
        )
    return result
