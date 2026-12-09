"""Диагностика поиска топологических мест по нормированным RGB-дескрипторам."""

from __future__ import annotations

from collections import Counter

import numpy as np


def place_scores(reference: np.ndarray, reference_places: list[str],
                 query: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Вернуть max-cosine для каждого места: входы R×D, Q×D, выход Q×P.

    Столбцы соответствуют отсортированным именам мест. Норма каждого
    дескриптора равна единице; transition исключается из известных мест.
    Максимум по ракурсам чувствителен к числу эталонов места, поэтому
    распределение ракурсов следует сообщать вместе с результатом.
    """
    ref = np.asarray(reference, dtype=float)
    qry = np.asarray(query, dtype=float)
    if (ref.ndim != 2 or qry.ndim != 2 or not len(ref)
            or ref.shape[1] != qry.shape[1] or len(ref) != len(reference_places)
            or not np.isfinite(ref).all() or not np.isfinite(qry).all()
            or not np.allclose(np.linalg.norm(ref, axis=1), 1, atol=1e-3)
            or not np.allclose(np.linalg.norm(qry, axis=1), 1, atol=1e-3)):
        raise ValueError("Ожидаются конечные единичные дескрипторы R×D и Q×D")
    if "transition" in reference_places:
        raise ValueError("transition нельзя объединять в одно известное место")
    places = sorted(set(reference_places))
    similarities = qry @ ref.T
    scores = np.stack([similarities[:, np.asarray(reference_places) == place].max(axis=1)
                       for place in places], axis=1)
    return places, scores


def retrieval_report(places: list[str], scores: np.ndarray,
                     query_places: list[str], query_ids: list[str]) -> dict:
    """Оценить Top-K по уникальным местам, матрицу ошибок и конкурентов.

    Строки матрицы — истинные места, столбцы — предсказанные; неизвестные
    истины сохраняются отдельными строками, но не входят в Top-K известных.
    Разность двух лучших cosine score — наблюдаемая неоднозначность,
    а не калиброванная вероятность правильного ответа.
    """
    values = np.asarray(scores, dtype=float)
    if (values.ndim != 2 or values.shape != (len(query_places), len(places))
            or len(query_ids) != len(query_places) or len(set(query_ids)) != len(query_ids)
            or not np.isfinite(values).all() or len(set(places)) != len(places)):
        raise ValueError("Несогласованные score, места или ID запросов")
    order = np.argsort(-values, axis=1, kind="stable")
    known = np.asarray([place in places for place in query_places], dtype=bool)
    actual = np.asarray(query_places)
    predicted = np.asarray(places)[order[:, 0]]
    labels = sorted(set(query_places) | set(places))
    confusion = [[int(np.sum((actual == truth) & (predicted == guess)))
                  for guess in labels] for truth in labels]
    topk = {str(k): float(np.mean([actual[i] in np.asarray(places)[order[i, :min(k, len(places))]]
                                   for i in np.flatnonzero(known)])) if known.any() else None
            for k in (1, 3, 5)}
    competitors = Counter((str(actual[i]), str(predicted[i]))
                          for i in np.flatnonzero(known & (actual != predicted)))
    rows = []
    for i, identifier in enumerate(query_ids):
        ranked = [str(places[j]) for j in order[i, :min(5, len(places))]]
        rows.append({"id": identifier, "truth": str(actual[i]),
                     "predicted": ranked[0], "top5": ranked,
                     "best_score": float(values[i, order[i, 0]]),
                     "margin": float(values[i, order[i, 0]] - values[i, order[i, 1]])
                     if len(places) > 1 else None})
    return {"known_count": int(known.sum()), "unknown_count": int((~known).sum()),
            "topk": topk, "labels": labels, "confusion": confusion,
            "competitors": [{"truth": a, "predicted": b, "count": n}
                            for (a, b), n in competitors.most_common()],
            "queries": rows}


def reference_subset_report(reference: np.ndarray, reference_places: list[str],
                            query: np.ndarray, query_places: list[str],
                            query_ids: list[str], selected: list[int]) -> dict:
    """Оценить сокращённую карту по всем query, включая пропавшие места.

    Максимальный cosine по эталонам каждого представленного места
    рассчитывается только из RGB-дескрипторов. Место без выбранного
    эталона невозможно предсказать и даёт ошибку на соответствующем
    query. Top-K делится на полное число запросов, а не только на классы,
    случайно оставшиеся после отбора. GT query используется лишь здесь.
    """
    if (not selected or not len(query) or len(selected) != len(set(selected))
            or min(selected) < 0 or max(selected) >= len(reference)
            or len(query_places) != len(query) or len(query_ids) != len(query)
            or set(query_places) - set(reference_places)):
        raise ValueError("Несогласованные индексы эталонов или метки query")
    chosen = np.asarray(selected, dtype=int)
    places, scores = place_scores(reference[chosen],
                                  [reference_places[i] for i in chosen], query)
    order = np.argsort(-scores, axis=1, kind="stable")
    predictions = [places[order[i, 0]] for i in range(len(query))]
    labels = sorted(set(reference_places))
    confusion = [[sum(truth == a and guess == b
                      for truth, guess in zip(query_places, predictions))
                  for b in labels] for a in labels]
    topk = {str(k): sum(query_places[i] in [places[j] for j in order[i, :k]]
                         for i in range(len(query))) / len(query)
            for k in (1, 3, 5)}
    return {"selected_count": len(selected), "represented_places": places,
            "missing_reference_places": sorted(set(reference_places) - set(places)),
            "reference_per_place": {place: sum(reference_places[i] == place
                                                for i in selected) for place in labels},
            "query_count": len(query), "topk": topk, "labels": labels,
            "confusion": confusion,
            "queries": [{"id": identifier, "truth": truth, "predicted": guess,
                         "ranked_places": [places[j] for j in order[index]],
                         "best_cosine": float(scores[index, order[index, 0]])}
                        for index, (identifier, truth, guess) in
                        enumerate(zip(query_ids, query_places, predictions))]}
