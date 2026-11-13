"""EXP-006: ORB + BFMatcher на COLD Cloudy — сравнение с EXP-005 DINOv2.

Используем ТОЧНО те же reference.csv / query.csv из prepare_cold.py.
Запуск: uv run python scripts/exp006_cold_orb.py

Результаты: results/exp006_cold_orb/
"""

import csv
import math
import statistics
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/cold_cloudy_v1"
OUT = ROOT / "results/exp006_cold_orb"
DINO_RESULTS = ROOT / "results/exp005_cold_cloudy/predictions.csv"

# Те же настройки, что в EXP-001: максимум 1500 признаков ORB,
# расстояние Хэмминга для бинарных дескрипторов, порог Lowe 0.75.
orb = cv2.ORB_create(nfeatures=1500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def descriptors(row):
    """JPEG -> массив ORB-дескрипторов (N, 32), либо None, если точек нет."""
    image = cv2.imread(str(ROOT / row["path"]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(ROOT / row["path"])

    # Сохраняем подготовку изображения из первого ORB baseline.
    h, w = image.shape
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        image = cv2.resize(image, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)

    points, desc = orb.detectAndCompute(image, None)
    # points — список cv2.KeyPoint; desc — numpy-массив uint8 формы (N, 32).
    # Для сопоставления нам нужны только дескрипторы, не координаты точек.
    return desc


def good_matches(query_desc, ref_desc):
    """Количество пар ORB, прошедших Lowe's ratio test (без RANSAC)."""
    if query_desc is None or ref_desc is None or len(ref_desc) < 2:
        return 0

    # Для каждого дескриптора Query находим ДВА ближайших в одном Reference.
    # Каждый найденный кандидат — объект cv2.DMatch с полем distance.
    pairs = matcher.knnMatch(query_desc, ref_desc, k=2)
    good = 0
    for pair in pairs:
        if len(pair) == 2:
            first, second = pair
            if first.distance < 0.75 * second.distance:
                good += 1
    return good


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


references = read_csv(DATA / "reference.csv")
queries = read_csv(DATA / "query.csv")
places = sorted({row["place"] for row in references})
assert places == sorted({row["place"] for row in queries}), "Разные помещения в Reference/Query"
OUT.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()

# Вычисляем дескрипторы каждого изображения только ОДИН раз.
ref_desc = [descriptors(row) for row in references]
query_desc = [descriptors(row) for row in queries]
print(f"ORB: {len(references)} Reference, {len(queries)} Query, {len(places)} помещения")
print("Ключевых точек на первом эталоне:",
      0 if ref_desc[0] is None else len(ref_desc[0]))

predictions = []
confusion = {real: {pred: 0 for pred in (*places, "unknown")} for real in places}

for i, query in enumerate(queries):
    # Оценка каждого из 35 эталонов — число совпадений после ratio test.
    scores = [good_matches(query_desc[i], desc) for desc in ref_desc]

    # Оценка МЕСТА — максимум среди всех его эталонов (как в EXP-001).
    best_per_place = {}
    for place in places:
        indexes = [j for j, ref in enumerate(references) if ref["place"] == place]
        j = max(indexes, key=lambda index: scores[index])
        best_per_place[place] = (scores[j], j)

    best_place = max(places, key=lambda place: best_per_place[place][0])
    best_score, best_idx = best_per_place[best_place]

    # Если ORB не нашёл ни одного good match, честно отвечаем "unknown",
    # вместо произвольного выбора первого помещения при равенстве всех нулей.
    predicted = best_place if best_score > 0 else "unknown"
    confusion[query["place"]][predicted] += 1

    if predicted == "unknown":
        ref_name, xy_error, angle_error = "", "", ""
    else:
        ref = references[best_idx]
        ref_name = ref["filename"]
        xy_error = math.hypot(float(query["x"]) - float(ref["x"]),
                              float(query["y"]) - float(ref["y"]))
        delta = float(query["angle"]) - float(ref["angle"])
        angle_error = abs(math.degrees(math.atan2(math.sin(delta), math.cos(delta))))

    ranked = sorted((score for score, _ in best_per_place.values()), reverse=True)
    predictions.append({
        "query": query["filename"],
        "true_place": query["place"],
        "predicted": predicted,
        "reference": ref_name,
        "correct": int(predicted == query["place"]),
        "good_matches": best_score,
        "margin_top2": ranked[0] - ranked[1],
        "xy_error_m": round(xy_error, 4) if xy_error != "" else "",
        "angle_error_deg": round(angle_error, 2) if angle_error != "" else "",
        **{f"score_{place}": best_per_place[place][0] for place in places},
    })

    if (i + 1) % 10 == 0 or i + 1 == len(queries):
        print(f"Query: {i + 1}/{len(queries)}")

# Классические метрики; unknown считается ошибкой реального помещения.
class_metrics = []
for place in places:
    tp = confusion[place][place]
    fp = sum(confusion[real][place] for real in places if real != place)
    fn = sum(confusion[place][pred] for pred in (*places, "unknown") if pred != place)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    class_metrics.append({"place": place, "support": tp + fn,
                          "precision": round(precision, 4),
                          "recall": round(recall, 4), "f1": round(f1, 4)})

correct = sum(row["correct"] for row in predictions)
accuracy = correct / len(predictions)
macro_f1 = sum(row["f1"] for row in class_metrics) / len(class_metrics)
xy_errors = [row["xy_error_m"] for row in predictions if row["xy_error_m"] != ""]

print("\nМатрица ошибок (строки=истина, столбцы=предсказание):")
print(f"{'':8}" + " ".join(f"{p:>8}" for p in (*places, "unknown")))
for real in places:
    print(f"{real:8}" + " ".join(f"{confusion[real][p]:8d}" for p in (*places, "unknown")))

print(f"\nTop-1 Accuracy: {accuracy:.1%} ({correct}/{len(queries)})")
print(f"Macro-F1:       {macro_f1:.3f}")
print(f"Unknown:        {sum(r['predicted'] == 'unknown' for r in predictions)}")
if xy_errors:
    print(f"Median XY error of retrieved reference: {statistics.median(xy_errors):.2f} м")
print(f"Общее время (включая чтение и признаки): {time.perf_counter() - start:.1f} с")

print("\nПо помещениям:")
for row in class_metrics:
    print(f"  {row['place']:6} n={row['support']:3} "
          f"precision={row['precision']:.3f} recall={row['recall']:.3f} F1={row['f1']:.3f}")

write_csv(OUT / "predictions.csv", predictions)
write_csv(OUT / "class_metrics.csv", class_metrics)
write_csv(OUT / "confusion.csv", [{"true_place": real, **confusion[real]} for real in places])

# Сопоставляем ошибки ORB и DINOv2 ПО ИМЕНИ ТОГО ЖЕ ЗАПРОСА.
# Не сравниваем их численные scores: good_matches и cosine — разные шкалы.
if DINO_RESULTS.exists():
    dino = {row["query"]: row for row in read_csv(DINO_RESULTS)}
    comparison = []
    for row in predictions:
        if row["query"] not in dino:
            continue
        neural = dino[row["query"]]
        if row["true_place"] != neural["true_place"]:
            raise ValueError("Различаются метки Query в EXP-005 и EXP-006")
        comparison.append({
            "query": row["query"], "true_place": row["true_place"],
            "orb_predicted": row["predicted"], "dino_predicted": neural["predicted"],
            "orb_correct": row["correct"], "dino_correct": neural["correct"],
            "orb_good_matches": row["good_matches"], "dino_cosine": neural["cosine"],
        })

    write_csv(OUT / "comparison_with_dinov2.csv", comparison)
    both = sum(int(r["orb_correct"]) and int(r["dino_correct"]) for r in comparison)
    only_orb = sum(int(r["orb_correct"]) and not int(r["dino_correct"]) for r in comparison)
    only_dino = sum(not int(r["orb_correct"]) and int(r["dino_correct"]) for r in comparison)
    neither = len(comparison) - both - only_orb - only_dino
    print(f"\nСравнение с DINOv2 на {len(comparison)} одинаковых запросах:")
    print(f"  Оба правильны: {both}")
    print(f"  Только ORB:    {only_orb}")
    print(f"  Только DINOv2: {only_dino}")
    print(f"  Оба ошиблись:  {neither}")

print("\nРезультаты:", OUT)
