"""Двудольное покрытие и результат локализации после глобального поиска."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack


def exact_cover(edges, budget=None):
    """Решить Maximum Coverage либо минимальный Set Cover покрываемых строк."""
    edges = np.asarray(edges, dtype=bool)
    edges = edges[edges.any(axis=1)]
    queries, cameras = edges.shape
    if budget is None:
        if not queries:
            return []
        objective = np.ones(cameras)
        constraint = LinearConstraint(csr_matrix(edges.astype(float)), 1, np.inf)
    else:
        if not 0 <= budget <= cameras:
            raise ValueError("Недопустимый бюджет камер")
        objective = np.r_[np.zeros(cameras), -np.ones(queries)]
        cover = hstack([csr_matrix(edges.astype(float)), -eye(queries)])
        size = csr_matrix(np.r_[np.ones(cameras), np.zeros(queries)][None])
        constraint = LinearConstraint(vstack([cover, size]), np.r_[np.zeros(queries), budget],
                                      np.r_[np.full(queries, np.inf), budget])
    solved = milp(objective, integrality=np.ones(len(objective)),
                  bounds=Bounds(0, 1), constraints=constraint)
    if not solved.success:
        raise RuntimeError(solved.message)
    return np.flatnonzero(solved.x[:cameras] > .5).tolist()


def shortlist(similarity, accepted, correct, selected, k):
    """Вернуть 0 при отказе, 1 при ложном принятии и 2 при правильной позе."""
    selected = sorted(selected)
    if not selected:
        return np.zeros(len(similarity), dtype=np.int8)
    rank = np.argsort(-similarity[:, selected], axis=1, kind="stable")[:, :k]
    order = np.asarray(selected)[rank]
    valid = np.take_along_axis(accepted, order, axis=1)
    first = order[np.arange(len(order)), valid.argmax(axis=1)]
    return np.where(valid.any(axis=1), 1 + correct[np.arange(len(order)), first], 0)


def greedy_retrieval(similarity, accepted, correct, budget, k):
    """Жадный поиск по реальному Top-K с разрешением равенств по числу ошибок."""
    chosen = []
    remaining = set(range(similarity.shape[1]))
    for _ in range(budget):
        def objective(camera):
            result = shortlist(similarity, accepted, correct, [*chosen, camera], k)
            return (-np.count_nonzero(result == 2), np.count_nonzero(result == 1), camera)

        best = min(remaining, key=objective)
        remaining.remove(best)
        chosen.append(best)
    return chosen
