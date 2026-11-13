"""EXP-010: EigenPlaces ResNet18 на COLD Cloudy -> Sunny.

140 эталонов из EXP-009, те же 80 Sunny Query. Без дообучения.
Команда: uv run python scripts/exp010_eigenplaces_cold.py

Выход: results/exp010_eigenplaces/{predictions.csv,summary.csv,confusion.csv,embeddings.npz}
"""

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
REF_CSV = ROOT / "data/processed/cold_cloudy_exp009/reference.csv"
QUERY_CSV = ROOT / "data/processed/cold_sunny_v1/query.csv"
OUT = ROOT / "results/exp010_eigenplaces"
NUM_REFERENCES = 140
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


references = read_rows(REF_CSV)[:NUM_REFERENCES]
queries = read_rows(QUERY_CSV)
places = sorted({r["place"] for r in references})
OUT.mkdir(parents=True, exist_ok=True)

print(f"EigenPlaces: {len(references)} Cloudy Reference, {len(queries)} Sunny Query")
print("Устройство:", DEVICE)

# Официальный тест EigenPlaces использует ToTensor + ImageNet Normalize.
preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

model = torch.hub.load(
    "gmberton/eigenplaces", "get_trained_model",
    backbone="ResNet18", fc_output_dim=512, trust_repo=True,
).to(DEVICE).eval()


@torch.inference_mode()
def embed(row):
    with Image.open(ROOT / row["path"]) as image:
        x = preprocess(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    # В отличие от DINOv2, model(x) возвращает готовый дескриптор (N, 512).
    vector = model(x)[0]
    return vector.cpu().numpy()


def encode(rows, name):
    vectors = []
    for i, row in enumerate(rows, 1):
        vectors.append(embed(row))
        if i % 40 == 0 or i == len(rows):
            print(f"{name}: {i}/{len(rows)}")
    return np.stack(vectors).astype(np.float32)


# Вычисляем эмбеддинг для каждого кадра один раз.
t0 = time.perf_counter()
ref_vectors = encode(references, "Reference")
query_vectors = encode(queries, "Query")
feature_seconds = time.perf_counter() - t0
np.savez_compressed(OUT / "embeddings.npz", reference=ref_vectors, query=query_vectors)

# Модель уже L2-нормализует эмбеддинги. Поэтому скалярное произведение = cosine.
# scores[i, j] — сходство i-го запроса и j-го эталона.
t0 = time.perf_counter()
scores = query_vectors @ ref_vectors.T
search_seconds = time.perf_counter() - t0

predictions = []
confusion = {p: {q: 0 for q in places} for p in places}
correct = 0
xy_errors = []
for i, query in enumerate(queries):
    # Лучший из всех эталонов; метка найденного кадра — предсказание помещения.
    best_idx = int(np.argmax(scores[i]))
    best_ref = references[best_idx]
    predicted = best_ref["place"]
    score = float(scores[i, best_idx])

    dx = float(query["x"]) - float(best_ref["x"])
    dy = float(query["y"]) - float(best_ref["y"])
    xy_error = math.hypot(dx, dy)
    angle_delta = float(query["angle"]) - float(best_ref["angle"])
    angle_error = math.degrees(abs(math.atan2(math.sin(angle_delta), math.cos(angle_delta))))

    # R@5 по ПОМЕЩЕНИЮ: среди пяти наиболее похожих фотографий есть
    # хотя бы одна с правильной меткой. Это не Recall@5 по метровому порогу.
    top5 = np.argsort(scores[i])[-5:][::-1]
    place_in_top5 = any(references[j]["place"] == query["place"] for j in top5)

    ok = int(predicted == query["place"])
    correct += ok
    xy_errors.append(xy_error)
    confusion[query["place"]][predicted] += 1
    predictions.append({
        "query": query["filename"], "true_place": query["place"],
        "predicted": predicted, "reference": best_ref["filename"],
        "correct": ok, "score": round(score, 6),
        "xy_error_m": round(xy_error, 5),
        "angle_error_deg": round(angle_error, 3),
        "correct_place_in_top5": int(place_in_top5),
    })

# Macro-F1: отдельно считаем F1 для каждой комнаты, затем усредняем.
class_metrics = []
for p in places:
    tp = confusion[p][p]
    fp = sum(confusion[other][p] for other in places if other != p)
    fn = sum(confusion[p][other] for other in places if other != p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    class_metrics.append({"place": p, "precision": round(precision, 4),
                          "recall": round(recall, 4), "f1": round(f1, 4),
                          "support": tp + fn})

summary = [{
    "model": "EigenPlaces_ResNet18_512", "reference_count": len(references),
    "query_count": len(queries), "correct": correct,
    "accuracy": round(correct / len(queries), 6),
    "macro_f1": round(np.mean([m["f1"] for m in class_metrics]), 6),
    "recall_at_1m": round(np.mean(np.array(xy_errors) <= 1.0), 6),
    "median_xy_m": round(float(np.median(xy_errors)), 5),
    "p90_xy_m": round(float(np.percentile(xy_errors, 90)), 5),
    "place_recall_at_5": round(np.mean([r["correct_place_in_top5"] for r in predictions]), 6),
    "feature_seconds": round(feature_seconds, 4),
    "search_seconds": round(search_seconds, 6),
}]

save_rows(OUT / "predictions.csv", predictions)
save_rows(OUT / "summary.csv", summary)
save_rows(OUT / "class_metrics.csv", class_metrics)
save_rows(OUT / "confusion.csv", [
    {"true_place": p, **confusion[p]} for p in places
])

print("\nМатрица ошибок (строки=истина, столбцы=предсказание):")
print(f"{'':7}" + " ".join(f"{p:>7}" for p in places))
for p in places:
    print(f"{p:7}" + " ".join(f"{confusion[p][q]:7}" for q in places))
print(f"\nAccuracy: {summary[0]['accuracy']:.1%} ({correct}/{len(queries)})")
print(f"Macro-F1: {summary[0]['macro_f1']:.3f}")
print(f"Recall@1m: {summary[0]['recall_at_1m']:.1%}")
print(f"Median XY / P90 XY: {summary[0]['median_xy_m']:.2f} / {summary[0]['p90_xy_m']:.2f} м")
print(f"Place Recall@5: {summary[0]['place_recall_at_5']:.1%}")
print(f"Признаки (220 изображений): {feature_seconds:.2f} с; поиск: {search_seconds*1000:.3f} мс")
print("Результаты:", OUT)
