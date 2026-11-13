"""EXP-011. SALAD ViT-B/14 на COLD: 140 Cloudy Reference -> 80 Sunny Query.

Запуск: uv run python scripts/exp011_salad_cold.py

Выход: results/exp011_salad/{predictions.csv, summary.csv, confusion.csv,
                                class_metrics.csv, embeddings.npz, config.json}

Предобученные веса авторов, без дообучения/настройки по Sunny.
Сравнение с EXP-010 (EigenPlaces) и EXP-009 (DINOv2 CLS): та же выборка.
"""

import csv
import json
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
OUT = ROOT / "results/exp011_salad"
NUM_REFERENCES = 140
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows, fields=None):
    if not rows and fields is None:
        raise ValueError("Cannot write CSV without rows or explicit fields")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sync_gpu():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


references = read_rows(REF_CSV)[:NUM_REFERENCES]
queries = read_rows(QUERY_CSV)
if len(references) != NUM_REFERENCES or len(queries) != 80:
    raise ValueError(f"Expected 140 references + 80 queries; got {len(references)}+{len(queries)}")
places = sorted({r["place"] for r in references})
if set(places) != {r["place"] for r in queries}:
    raise ValueError("Reference and query room sets do not match")
OUT.mkdir(parents=True, exist_ok=True)

print(f"SALAD: {len(references)} Cloudy Reference, {len(queries)} Sunny Query")
print("Устройство:", DEVICE)

# Используем ту же обработку, что в официальном eval.py (322x322).
preprocess = transforms.Compose([
    transforms.Resize((322, 322), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

model = torch.hub.load(
    "serizba/salad", "dinov2_salad", trust_repo=True,
).to(DEVICE).eval()


@torch.inference_mode()
def embed(row):
    path = ROOT / row["path"]
    with Image.open(path) as photo:
        x = preprocess(photo.convert("RGB")).unsqueeze(0).to(DEVICE)
    # Выход модели уже L2-нормирован, поэтому cosine = скалярное произведение.
    descriptor = model(x)[0]
    return descriptor.float().cpu().numpy()


def encode(rows, name):
    sync_gpu()
    start = time.perf_counter()
    vectors = []
    for i, row in enumerate(rows, 1):
        vectors.append(embed(row))
        if i % 20 == 0 or i == len(rows):
            print(f"{name}: {i}/{len(rows)}")
    sync_gpu()
    return np.stack(vectors).astype(np.float32), time.perf_counter() - start


ref_vectors, ref_feature_sec = encode(references, "Reference")
query_vectors, query_feature_sec = encode(queries, "Query")

# Для последующего HMM нужны дескрипторы и точный порядок строк CSV.
np.savez_compressed(
    OUT / "embeddings.npz",
    reference=ref_vectors, query=query_vectors,
    reference_filenames=np.array([r["filename"] for r in references]),
    query_filenames=np.array([q["filename"] for q in queries]),
    reference_places=np.array([r["place"] for r in references]),
)

search_start = time.perf_counter()
scores = query_vectors @ ref_vectors.T
search_sec = time.perf_counter() - search_start

predictions = []
confusion = {p: {q: 0 for q in places} for p in places}
xy_errors = []
for i, query in enumerate(queries):
    ranked = np.argsort(scores[i])[::-1]
    best_idx = int(ranked[0])
    second_idx = int(ranked[1])
    ref = references[best_idx]
    predicted = ref["place"]
    cosine = float(scores[i, best_idx])
    margin = cosine - float(scores[i, second_idx])

    dx = float(query["x"]) - float(ref["x"])
    dy = float(query["y"]) - float(ref["y"])
    xy_error = math.hypot(dx, dy)
    da = float(query["angle"]) - float(ref["angle"])
    angle_error = math.degrees(abs(math.atan2(math.sin(da), math.cos(da))))

    # Place Recall@5: хотя бы один из 5 эталонов принадлежит верному помещению.
    place_top5 = any(references[int(j)]["place"] == query["place"] for j in ranked[:5])
    ok = int(predicted == query["place"])
    confusion[query["place"]][predicted] += 1
    xy_errors.append(xy_error)
    predictions.append({
        "query": query["filename"],
        "true_place": query["place"],
        "predicted": predicted,
        "reference": ref["filename"],
        "correct": ok,
        "score": round(cosine, 6),
        "margin": round(margin, 6),
        "xy_error_m": round(xy_error, 5),
        "angle_error_deg": round(angle_error, 3),
        "correct_place_in_top5": int(place_top5),
    })

class_metrics = []
for p in places:
    tp = confusion[p][p]
    fp = sum(confusion[other][p] for other in places if other != p)
    fn = sum(confusion[p][other] for other in places if other != p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    class_metrics.append({
        "place": p, "precision": round(precision, 4),
        "recall": round(recall, 4), "f1": round(f1, 4),
        "support": tp + fn,
    })

correct = sum(r["correct"] for r in predictions)
summary = [{
    "model": "SALAD_DINOv2_ViTB14_8448", "reference_count": len(references),
    "query_count": len(queries), "correct": correct,
    "accuracy": round(correct / len(queries), 6),
    "macro_f1": round(float(np.mean([m["f1"] for m in class_metrics])), 6),
    "recall_at_1m": round(float(np.mean(np.asarray(xy_errors) <= 1.0)), 6),
    "median_xy_m": round(float(np.median(xy_errors)), 5),
    "p90_xy_m": round(float(np.percentile(xy_errors, 90)), 5),
    "place_recall_at_5": round(float(np.mean([r["correct_place_in_top5"] for r in predictions])), 6),
    "feature_seconds": round(ref_feature_sec + query_feature_sec, 4),
    "reference_feature_seconds": round(ref_feature_sec, 4),
    "query_feature_seconds": round(query_feature_sec, 4),
    "search_seconds": round(search_sec, 6),
}]

save_rows(OUT / "predictions.csv", predictions)
save_rows(OUT / "summary.csv", summary)
save_rows(OUT / "class_metrics.csv", class_metrics)
save_rows(OUT / "confusion.csv", [
    {"true_place": p, **confusion[p]} for p in places
])
(OUT / "config.json").write_text(json.dumps({
    "experiment": "EXP-011", "model": "serizba/salad:dinov2_salad",
    "backbone": "dinov2_vitb14", "descriptor_dim": int(ref_vectors.shape[1]),
    "image_size": [322, 322], "normalization": "ImageNet RGB",
    "references_csv": str(REF_CSV.relative_to(ROOT)), "reference_rows_used": 140,
    "queries_csv": str(QUERY_CSV.relative_to(ROOT)), "query_rows_used": 80,
    "training": "none / official pretrained GSV-Cities weights",
}, ensure_ascii=False, indent=2), encoding="utf-8")

print("\nМатрица ошибок (строки=истина, столбцы=предсказание):")
print(f"{'':7}" + " ".join(f"{p:>7}" for p in places))
for p in places:
    print(f"{p:7}" + " ".join(f"{confusion[p][q]:7}" for q in places))
print(f"\nДескриптор: {ref_vectors.shape[1]} чисел")
print(f"Accuracy: {summary[0]['accuracy']:.1%} ({correct}/{len(queries)})")
print(f"Macro-F1: {summary[0]['macro_f1']:.3f}")
print(f"Recall@1m: {summary[0]['recall_at_1m']:.1%}")
print(f"Median XY / P90 XY: {summary[0]['median_xy_m']:.2f} / {summary[0]['p90_xy_m']:.2f} м")
print(f"Place Recall@5: {summary[0]['place_recall_at_5']:.1%}")
print(f"Признаки: {summary[0]['feature_seconds']:.2f} с "
      f"(Query 80: {query_feature_sec:.2f} с); "
      f"поиск всех Query: {search_sec * 1000:.3f} мс")
print("Результаты:", OUT)
