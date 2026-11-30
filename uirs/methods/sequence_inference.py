"""Interchangeable inference over saved visual scores, without image/GT dependencies."""

from __future__ import annotations
import numpy as np
from scipy.linalg import expm
from scipy.special import log_softmax, softmax


def transition_matrix(
    adjacency: np.ndarray, exposure: float, rate: float = 0.2
) -> np.ndarray:
    """Continuous-time random walk: exp(rate*exposure*Q), row-stochastic.

    Adjacency stores nonnegative transition affinities. Unit row sum before
    setting Q_ii=-1 gives equal departure rates across degrees. Isolated states
    retain mass. Multi-edge transitions arise from the matrix exponential.
    Exposure may be elapsed time, or travelled distance with inverse-length
    affinities using `distance_transition` below.
    """
    a = np.asarray(adjacency, float).copy()
    if (
        a.ndim != 2
        or a.shape[0] != a.shape[1]
        or not np.isfinite(a).all()
        or (a < 0).any()
        or not np.isfinite([exposure, rate]).all()
        or exposure < 0
        or rate < 0
    ):
        raise ValueError("Invalid transition graph/exposure")
    np.fill_diagonal(a, 0)
    degree = a.sum(axis=1)
    q = np.divide(a, degree[:, None], out=np.zeros_like(a), where=degree[:, None] > 0)
    np.fill_diagonal(q, -(degree > 0).astype(float))
    return expm(rate * exposure * q)


def distance_transition(lengths: np.ndarray, distance: float) -> np.ndarray:
    """Per-metre hazard 1/edge length, split across available edges; no GT travel."""
    lengths = np.asarray(lengths, float).copy()
    if (
        lengths.ndim != 2
        or lengths.shape[0] != lengths.shape[1]
        or not np.isfinite(lengths).all()
        or (lengths < 0).any()
        or not np.isfinite(distance)
        or distance < 0
    ):
        raise ValueError("Invalid edge lengths/distance")
    np.fill_diagonal(lengths, 0)
    present = lengths > 0
    degree = present.sum(axis=1)
    q = np.divide(
        present,
        lengths * np.maximum(degree[:, None], 1),
        out=np.zeros_like(lengths),
        where=present,
    )
    np.fill_diagonal(q, -q.sum(axis=1))
    return expm(distance * q)


def _inputs(
    scores: np.ndarray,
    times: list[float],
    adjacency: np.ndarray,
    temperature: float,
    recovery: float,
    rate: float,
):
    scores = np.asarray(scores, float)
    times = np.asarray(times, float)
    if (
        times.ndim != 1
        or scores.ndim != 2
        or len(scores) == 0
        or scores.shape[1] == 0
        or scores.shape[0] != len(times)
        or not np.isfinite(scores).all()
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError("Finite scores and strictly increasing times required")
    if (
        adjacency.shape != (scores.shape[1], scores.shape[1])
        or not np.isfinite(adjacency).all()
        or (adjacency < 0).any()
        or not np.isfinite(rate)
        or rate < 0
        or not np.isfinite(temperature)
        or temperature <= 0
        or not 0 <= recovery < 1
    ):
        raise ValueError("Invalid graph or inference parameters")
    scaled = scores / temperature
    if not np.isfinite(scaled).all():
        raise ValueError("Scaled scores exceed floating-point range")
    return log_softmax(scaled, axis=1), times


def filter_sequence(
    scores: np.ndarray,
    times: list[float],
    adjacency: np.ndarray,
    *,
    temperature: float = 0.07,
    rate: float = 0.2,
    recovery: float = 0.02,
    distance_increments: list[float] | None = None,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """Causal Bayes filter; default initial place is unknown (uniform prior).

    A uniform recovery mixture prevents permanent exclusion after a wrong
    hypothesis. Scores become pseudo-likelihoods, not calibrated probabilities.
    Unknown-place decisions are an external observation rejection policy.
    """
    log_likelihood, times = _inputs(scores, times, adjacency, temperature, recovery, rate)
    n = log_likelihood.shape[1]
    belief = np.ones(n) / n if initial is None else np.asarray(initial, float).copy()
    if (
        belief.shape != (n,)
        or (belief < 0).any()
        or not np.isfinite(belief).all()
        or belief.sum() <= 0
    ):
        raise ValueError("Invalid initial belief")
    belief /= belief.sum()
    output = []
    if distance_increments is not None and (
        len(distance_increments) != len(times)
        or not np.isfinite(distance_increments).all()
        or min(distance_increments) < 0
    ):
        raise ValueError("Invalid odometry increments")
    for i, row in enumerate(log_likelihood):
        if i:
            transition = (
                transition_matrix(adjacency, times[i] - times[i - 1], rate)
                if distance_increments is None
                else distance_transition(adjacency, distance_increments[i])
            )
            belief = belief @ transition
            belief = (1 - recovery) * belief + recovery / n
        # Log-space update preserves a hard prior even for very strong scores.
        with np.errstate(divide="ignore"):
            belief = softmax(np.log(belief) + row)
        output.append(belief.copy())
    return np.stack(output)


def viterbi_sequence(
    scores: np.ndarray,
    times: list[float],
    adjacency: np.ndarray,
    *,
    temperature: float = 0.07,
    rate: float = 0.2,
    recovery: float = 0.02,
) -> list[int]:
    """Offline maximum-probability path; explicitly noncausal comparison."""
    log_likelihood, times = _inputs(scores, times, adjacency, temperature, recovery, rate)
    n = log_likelihood.shape[1]
    logp = log_likelihood[0].copy()
    back = []
    for i in range(1, len(times)):
        transition = (1 - recovery) * transition_matrix(
            adjacency, times[i] - times[i - 1], rate
        ) + recovery / n
        with np.errstate(divide="ignore"):
            candidates = logp[:, None] + np.log(transition)
        parents = candidates.argmax(axis=0)
        back.append(parents)
        logp = candidates[parents, np.arange(n)] + log_likelihood[i]
    path = [int(logp.argmax())]
    for parent in reversed(back):
        path.append(int(parent[path[-1]]))
    return path[::-1]
