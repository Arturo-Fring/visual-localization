"""EXP-009: влияние числа эталонов Cloudy (35/70/140/280) на VPR.

Одинаковые 80 запросов Sunny для ORB и DINOv2, одна вложенная база Cloudy.
Сначала: uv run python scripts/prepare_exp009_cold.py
Затем:  uv run python scripts/exp009_reference_density.py

Метрики: Accuracy, Macro-F1, Recall@1m, median и P90 XY, unknown,
время поиска по готовым признакам. Дополнительно сохраняются CSV и графики.
"""

import csv
import hashlib
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF_CSV = ROOT / "data/processed/cold_cloudy_exp009/reference.csv"
QUERY_CSV = ROOT / "data/processed/cold_sunny_v1/query.csv"
OLD_REF_CSV = ROOT / "data/processed/cold_cloudy_v1/reference.csv"
OLD_DINO_NPZ = ROOT / "results/exp007_cold_cloudy_to_sunny/dinov2_embeddings.npz"
OLD_DINO_PRED = ROOT / "results/exp007_cold_cloudy_to_sunny/dinov2/predictions.csv"
OUT = ROOT / "results/exp009_reference_density"
CACHE = OUT / "cache"
BUDGETS = (35, 70, 140, 280)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Нет строк для записи: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment_id():
    """Ключ кэша зависит от ОБОИХ CSV и версии извлечения признаков."""
    h = hashlib.sha256()
    for file in (REF_CSV, QUERY_CSV):
        h.update(file.read_bytes())
    h.update(b"ORB-1500-ratio075-v1|DINOv2-vits14-518-cls-v1")
    return h.hexdigest()


def pose_errors(query, reference):
    dx = float(query["x"]) - float(reference["x"])
    dy = float(query["y"]) - float(reference["y"])
    delta = float(query["angle"]) - float(reference["angle"])
    angle = math.degrees(abs(math.atan2(math.sin(delta), math.cos(delta))))
    return math.hypot(dx, dy), angle


def evaluate(scores, references, queries, places, method, budget):
    """Матрица scores: все запросы × только первые `budget` эталонов.

    ORB — больше хороших соответствий = лучше.
    DINOv2 — больше cosine similarity = лучше.
    """
    refs = references[:budget]
    grouped = {p: [j for j, r in enumerate(refs) if r["place"] == p]
               for p in places}
    predictions = []
    confusion = {p: dict.fromkeys(places + ["unknown"], 0) for p in places}

    for i, query in enumerate(queries):
        # Для каждого помещения выбираем ЛУЧШИЙ эталон этого помещения.
        best = {p: max(grouped[p], key=lambda j: scores[i, j]) for p in places}
        place = max(places, key=lambda p: scores[i, best[p]])
        j = best[place]
        score = float(scores[i, j])
        predicted = "unknown" if method == "ORB" and score == 0 else place
        chosen = refs[j] if predicted != "unknown" else None
        xy, angle = pose_errors(query, chosen) if chosen else (None, None)
        ranked = sorted((float(scores[i, best[p]]) for p in places), reverse=True)

        predictions.append({
            "query": query["filename"],
            "true_place": query["place"],
            "predicted": predicted,
            "reference": chosen["filename"] if chosen else "",
            "correct": int(predicted == query["place"]),
            "score": round(score, 6),
            "margin_top2": round(ranked[0] - ranked[1], 6),
            "xy_error_m": round(xy, 5) if xy is not None else "",
            "angle_error_deg": round(angle, 3) if angle is not None else "",
            **{f"score_{p}": round(float(scores[i, best[p]]), 6) for p in places},
        })
        confusion[query["place"]][predicted] += 1

    per_class = []
    for p in places:
        tp = confusion[p][p]
        fp = sum(confusion[other][p] for other in places if other != p)
        fn = sum(confusion[p][other] for other in places + ["unknown"] if other != p)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"place": p, "support": tp + fn,
                          "precision": round(precision, 6),
                          "recall": round(recall, 6), "f1": round(f1, 6)})

    valid_xy = [r["xy_error_m"] for r in predictions if r["xy_error_m"] != ""]
    valid_count = len(valid_xy)
    N = len(queries)
    correct = sum(r["correct"] for r in predictions)
    summary = {
        "method": method, "reference_count": budget, "query_count": N,
        "correct": correct, "accuracy": round(correct / N, 6),
        "macro_f1": round(sum(float(row["f1"]) for row in per_class) / len(places), 6),
        "unknown": N - valid_count,
        # В знаменателе ВСЕ запросы, включая unknown как неудачу.
        "recall_at_0_5m": round(sum(e <= 0.5 for e in valid_xy) / N, 6),
        "recall_at_1m": round(sum(e <= 1.0 for e in valid_xy) / N, 6),
        "recall_at_2m": round(sum(e <= 2.0 for e in valid_xy) / N, 6),
        # Медиана/P90 только по запросам с найденным эталоном.
        "median_xy_m": round(float(np.median(valid_xy)), 5) if valid_xy else "",
        "p90_xy_m": round(float(np.percentile(valid_xy, 90)), 5) if valid_xy else "",
        "xy_coverage": round(valid_count / N, 6),
    }
    location = OUT / method.lower() / str(budget)
    write_csv(location / "predictions.csv", predictions)
    write_csv(location / "class_metrics.csv", per_class)
    write_csv(location / "confusion.csv", [
        {"true_place": p, **confusion[p]} for p in places
    ])
    return summary, predictions


def orb_scores(references, queries, signature):
    """Извлекаем ORB-дескрипторы 1 раз и считаем 80×280 пар 1 раз.

    Для баз 35/70/140 используем первые столбцы той же матрицы.
    Время сопоставления фиксируем на границах вложенных баз, отдельно
    от времени извлечения дескрипторов.
    """
    file = CACHE / "orb_matches.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            if str(z["signature"].item()) == signature:
                print("ORB: используем сохранённую матрицу совпадений")
                return z["scores"], z["search_seconds"], "кэш предыдущего запуска"

    orb = cv2.ORB_create(nfeatures=1500)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def descriptors(row):
        image = cv2.imread(str(ROOT / row["path"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(ROOT / row["path"])
        h, w = image.shape
        if max(h, w) > 1280:  # такой же ресайз, как в EXP-007
            scale = 1280 / max(h, w)
            image = cv2.resize(image, (round(w * scale), round(h * scale)),
                               interpolation=cv2.INTER_AREA)
        _, desc = orb.detectAndCompute(image, None)
        return desc

    t0 = time.perf_counter()
    rdesc = [descriptors(row) for row in references]
    qdesc = [descriptors(row) for row in queries]
    feature_s = time.perf_counter() - t0
    print(f"ORB: дескрипторы для {len(rdesc) + len(qdesc)} фото: {feature_s:.2f} с")

    def good_matches(q, ref):
        if q is None or ref is None or len(ref) < 2:
            return 0
        pairs = matcher.knnMatch(q, ref, k=2)
        return sum(len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
                   for pair in pairs)

    scores = np.zeros((len(queries), len(references)), dtype=np.int32)
    # Время для первых N эталонов в рамках одной обработки Query.
    match_seconds = np.zeros(len(BUDGETS), dtype=float)
    for i, q in enumerate(qdesc):
        started = time.perf_counter()
        for j, r in enumerate(rdesc):
            scores[i, j] = good_matches(q, r)
            if j + 1 in BUDGETS:
                k = BUDGETS.index(j + 1)
                match_seconds[k] += time.perf_counter() - started
        if (i + 1) % 20 == 0 or i + 1 == len(queries):
            print(f"ORB: Query {i + 1}/{len(queries)}")

    np.savez_compressed(file, scores=scores, search_seconds=match_seconds,
                        signature=np.array(signature))
    return scores, match_seconds, "измерено сейчас"


def dino_embeddings(references, queries, signature):
    """Один CLS-вектор из 384 чисел на фотографию, как в EXP-007.

    Можно переиспользовать уже рассчитанные 35 + 80 векторов EXP-007.
    Новые 245 референсов прогоняются через модель только один раз.
    """
    file = CACHE / "dinov2_embeddings.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            if str(z["signature"].item()) == signature:
                print("DINOv2: используем сохранённые эмбеддинги EXP-009")
                return z["reference"], z["query"]

    cached_r = cached_q = None
    if OLD_DINO_NPZ.is_file() and OLD_REF_CSV.is_file() and OLD_DINO_PRED.is_file():
        original = read_csv(OLD_REF_CSV)
        old_predictions = read_csv(OLD_DINO_PRED)
        # Тот же порядок 35 эталонов, те же 80 запросов; EXP-007 сохранял
        # эмбеддинги ровно в порядке этих CSV. Без проверки не используем кэш.
        if ([(r["path"], r["filename"]) for r in original] ==
                [(r["path"], r["filename"]) for r in references[:35]]
                and [r["query"] for r in old_predictions] ==
                [r["filename"] for r in queries]):
            with np.load(OLD_DINO_NPZ, allow_pickle=False) as z:
                if (z["reference"].shape == (35, 384)
                        and z["query"].shape == (len(queries), 384)):
                    cached_r = z["reference"].copy()
                    cached_q = z["query"].copy()
                    print("DINOv2: повторно используем 35 + 80 эмбеддингов EXP-007")

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    preprocess = transforms.Compose([
        transforms.Resize((518, 518)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    print(f"DINOv2: загружаем ViT-S/14 ({device})")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                           trust_repo=True).to(device).eval()

    @torch.inference_mode()
    def embed(row):
        with Image.open(ROOT / row["path"]) as image:
            x = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        cls = model.forward_features(x)["x_norm_clstoken"]
        return F.normalize(cls, p=2, dim=1)[0].cpu().numpy()

    def encode(rows, name):
        vectors = []
        for i, row in enumerate(rows, 1):
            vectors.append(embed(row))
            if i % 40 == 0 or i == len(rows):
                print(f"DINOv2: {name} {i}/{len(rows)}")
        return np.stack(vectors).astype(np.float32)

    r = (np.concatenate([cached_r, encode(references[35:], "новые Reference")])
         if cached_r is not None else encode(references, "Reference"))
    q = cached_q if cached_q is not None else encode(queries, "Query")
    np.savez_compressed(file, reference=r, query=q, signature=np.array(signature))
    return r, q


def dinov2_scores(reference_vectors, query_vectors, budget):
    """Нормализованные CLS-векторы: dot product = cosine similarity.

    Замеряем только ПОИСК (матрица сходства), без инференса ViT.
    """
    t0 = time.perf_counter()
    # Повторяем 20 раз: матричное умножение на 35 векторов очень быстрое,
    # одиночный замер был бы сильно зашумлён системными накладными расходами.
    for _ in range(20):
        scores = query_vectors @ reference_vectors[:budget].T
    seconds = (time.perf_counter() - t0) / 20
    return scores, seconds


def draw_plots(rows):
    """Графики создаём по summary.csv. Matplotlib — необязательная зависимость."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Графики не созданы: установи matplotlib командой uv add matplotlib")
        return

    data = {m: [r for r in rows if r["method"] == m]
            for m in ("ORB", "DINOv2")}

    def plot(keys, labels, filename, ylabel):
        fig, ax = plt.subplots(figsize=(8, 5))
        for method, group in data.items():
            if len(keys) == 1:
                ax.plot(BUDGETS, [float(r[keys[0]]) for r in group],
                        "o-", label=method)
            else:
                for key, label in zip(keys, labels):
                    ax.plot(BUDGETS, [float(r[key]) for r in group], "o-",
                            label=f"{method}: {label}")
        ax.set_xticks(BUDGETS)
        ax.set_xlabel("Reference images (Cloudy)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=160)
        plt.close(fig)

    plot(("accuracy", "macro_f1"), ("Accuracy", "Macro-F1"),
         "accuracy_f1.png", "Score")
    plot(("recall_at_1m",), ("Recall@1m",), "recall_at_1m.png", "Fraction of all queries")
    plot(("median_xy_m", "p90_xy_m"), ("Median XY", "P90 XY"),
         "xy_error.png", "Position error (m), known poses only")
    plot(("search_ms_per_query",), ("Search",), "search_time.png",
         "Search time (ms/query), descriptors precomputed")
    print("Графики сохранены: accuracy_f1.png, recall_at_1m.png, xy_error.png, search_time.png")


def main():
    references = read_csv(REF_CSV)
    queries = read_csv(QUERY_CSV)
    places = sorted({r["place"] for r in references[:35]})
    if len(references) != 280 or len(queries) != 80:
        raise RuntimeError(f"Ожидалось 280 Reference, 80 Query, найдено {len(references)}, {len(queries)}")
    if set(q["place"] for q in queries) != set(places):
        raise RuntimeError("Метки мест для Cloudy и Sunny не совпадают")
    for budget in BUDGETS:
        counts = Counter(r["place"] for r in references[:budget])
        if len(counts) != len(places):
            raise RuntimeError(f"В базе {budget} отсутствует часть помещений")
        print(f"Reference {budget}:", dict(sorted(counts.items())))

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    signature = experiment_id()
    print(f"\nEXP-009: {len(queries)} одинаковых Sunny Query; одна вложенная база Cloudy")

    # Важное ускорение: все пары ORB и все CLS считаем только один раз.
    orb_matrix, orb_times, orb_timing_origin = orb_scores(references, queries, signature)
    dino_refs, dino_queries = dino_embeddings(references, queries, signature)

    summary = []
    for k, budget in enumerate(BUDGETS):
        scores_dino, dino_search_time = dinov2_scores(dino_refs, dino_queries, budget)
        dino_result, dino_preds = evaluate(scores_dino, references, queries, places,
                                          "DINOv2", budget)
        orb_result, orb_preds = evaluate(orb_matrix[:, :budget], references, queries,
                                        places, "ORB", budget)
        dino_result["search_ms_per_query"] = round(dino_search_time * 1000 / len(queries), 5)
        orb_result["search_ms_per_query"] = round(float(orb_times[k]) * 1000 / len(queries), 5)
        summary.extend((orb_result, dino_result))

        comparison = []
        for a, b in zip(orb_preds, dino_preds):
            assert a["query"] == b["query"]
            comparison.append({
                "query": a["query"], "true_place": a["true_place"],
                "orb_prediction": a["predicted"], "dino_prediction": b["predicted"],
                "orb_correct": a["correct"], "dino_correct": b["correct"],
                "orb_xy_m": a["xy_error_m"], "dino_xy_m": b["xy_error_m"],
            })
        write_csv(OUT / f"comparison_{budget}.csv", comparison)

        print(f"\n{budget} Reference:")
        for row in (orb_result, dino_result):
            print(f"  {row['method']:6} | Accuracy={row['accuracy']:.1%} "
                  f"Macro-F1={row['macro_f1']:.3f} "
                  f"Recall@1m={row['recall_at_1m']:.1%} "
                  f"XY med/P90={row['median_xy_m']}/{row['p90_xy_m']} м "
                  f"unknown={row['unknown']} "
                  f"search={row['search_ms_per_query']:.3f} мс/кадр")

    write_csv(OUT / "summary.csv", summary)
    draw_plots(summary)
    print("\nГотово:", OUT)
    print("Общее сравнение:", OUT / "summary.csv")
    print("ORB search timings:", orb_timing_origin)
    print("Время поиска НЕ включает извлечение признаков / загрузку DINOv2.")
    print("P90 и медиана XY вычислены только там, где найдена поза;")
    print("Recall@1m считает unknown неудачей (знаменатель — все 80 Query).")


if __name__ == "__main__":
    main()
