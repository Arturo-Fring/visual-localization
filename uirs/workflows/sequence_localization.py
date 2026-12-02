"""Сравнить независимые кадры, временную память и явные графовые ограничения."""

from __future__ import annotations
import numpy as np
from scipy.special import softmax
from uirs.methods.sequence_inference import filter_sequence, viterbi_sequence


def node_scores(
    similarities: np.ndarray, labels: list[str], nodes: list[str]
) -> np.ndarray:
    """Взять максимум cosine similarity по каждому месту при полном покрытии мест."""
    if similarities.ndim != 2 or similarities.shape[1] != len(labels):
        raise ValueError("Reference labels and similarity columns disagree")
    if (
        not np.isfinite(similarities).all()
        or not nodes
        or len(set(nodes)) != len(nodes)
    ):
        raise ValueError("Invalid scores or node identities")
    columns = []
    for node in nodes:
        indexes = [i for i, label in enumerate(labels) if label == node]
        if not indexes:
            raise ValueError(f"No reference observations for {node}")
        columns.append(similarities[:, indexes].max(axis=1))
    return np.stack(columns, axis=1)


def reference_visual_graph(
    descriptors: np.ndarray, labels: list[str], nodes: list[str], threshold: float
) -> np.ndarray:
    """Граф сходства мест только по эталонам; он не доказывает проходимость."""
    scores = node_scores(descriptors @ descriptors.T, labels, nodes)
    affinity = np.stack(
        [
            scores[[i for i, label in enumerate(labels) if label == node]].max(axis=0)
            for node in nodes
        ]
    )
    adjacency = (affinity >= threshold).astype(float)
    np.fill_diagonal(adjacency, 0)
    return adjacency


def infer_all(
    scores: np.ndarray,
    times: list[float],
    lengths: np.ndarray,
    visual_graph: np.ndarray,
    odometry: list[float],
    *,
    temperature: float = 0.07,
    rate: float = 0.2,
    recovery: float = 0.02,
) -> dict[str, dict]:
    """Сравнить методы на одинаковых наблюдениях, отдельно пометив непричинный Viterbi."""
    physical = (lengths > 0).astype(float)
    complete = np.ones_like(physical) - np.eye(len(physical))
    parameters = dict(temperature=temperature, rate=rate, recovery=recovery)
    posteriors = {"image": softmax(scores / temperature, axis=1)}
    for name, graph in [
        ("temporal", complete),
        ("physical", physical),
        ("visual", visual_graph),
    ]:
        posteriors[name] = filter_sequence(scores, times, graph, **parameters)
    posteriors["physical_odometry"] = filter_sequence(
        scores, times, lengths, distance_increments=odometry, **parameters
    )
    # Одинаковая одометрия при полном графе отделяет её вклад от топологии.
    mean_length = float(lengths[lengths > 0].mean())
    posteriors["temporal_odometry"] = filter_sequence(
        scores,
        times,
        complete * mean_length,
        distance_increments=odometry,
        **parameters,
    )
    output = {
        name: {"posterior": values, "prediction": values.argmax(axis=1), "causal": True}
        for name, values in posteriors.items()
    }
    output["physical_viterbi"] = {
        "posterior": None,
        "prediction": np.array(viterbi_sequence(scores, times, physical, **parameters)),
        "causal": False,
    }
    return output


def aligned_reference_labels(
    observations: list[dict], reference_ids: list[str]
) -> list[str]:
    """Запретить соединение по позициям без совпадения уникальных ID наблюдений."""
    ids = [row["id"] for row in observations]
    if ids != reference_ids or len(set(ids)) != len(ids):
        raise ValueError("Map observations do not align with reference descriptor IDs")
    return [row["place"] for row in observations]
