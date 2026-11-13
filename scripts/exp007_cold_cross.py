"""EXP-007: одни Cloudy Reference и одни Sunny Query для ORB и DINOv2.

Сначала: uv run python scripts/prepare_cold_sunny.py
Затем:  uv run python scripts/exp007_cold_cross.py

Параметры идентичны EXP-005 (DINOv2) и EXP-006 (ORB).
"""

import csv
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
REF_CSV = ROOT / "data/processed/cold_cloudy_v1/reference.csv"
QUERY_CSV = ROOT / "data/processed/cold_sunny_v1/query.csv"
OUT = ROOT / "results/exp007_cold_cloudy_to_sunny"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def pose_errors(query, reference):
    """Ошибка позы НАЙДЕННОГО эталона, а не оценка позы самой нейросетью."""
    xy = math.hypot(float(query["x"]) - float(reference["x"]),
                    float(query["y"]) - float(reference["y"]))
    delta = float(query["angle"]) - float(reference["angle"])
    angle = abs(math.degrees(math.atan2(math.sin(delta), math.cos(delta))))
    return round(xy, 4), round(angle, 2)


references = read_csv(REF_CSV)  # ровно те же 35 эталонов, что в EXP-005/006
queries = read_csv(QUERY_CSV)    # новые кадры из отдельного прохода Sunny
places = sorted({r["place"] for r in references})
if not references or not queries or set(places) != {q["place"] for q in queries}:
    raise RuntimeError("Reference/Query пусты или наборы помещений не совпадают")
OUT.mkdir(parents=True, exist_ok=True)
print(f"Cloudy -> Sunny: {len(references)} эталонов, {len(queries)} запросов, {len(places)} места")

# Индексы эталонов каждого места. Для места берём лучший из его эталонов.
ref_indexes = {
    place: [i for i, row in enumerate(references) if row["place"] == place]
    for place in places
}


def evaluate(scores, method):
    """Общая оценка для обоих методов: матрица (N_query, N_reference).

    ORB:    чем БОЛЬШЕ хороших совпадений, тем лучше.
    DINOv2: чем БОЛЬШЕ cosine similarity, тем лучше.
    """
    predictions = []
    columns = places + (["unknown"] if method == "ORB" else [])
    confusion = {real: {pred: 0 for pred in columns} for real in places}

    for i, query in enumerate(queries):
        best_per_place = {}
        for place in places:
            j = max(ref_indexes[place], key=lambda idx: scores[i, idx])
            best_per_place[place] = (float(scores[i, j]), j)

        best_place = max(places, key=lambda place: best_per_place[place][0])
        best_score, best_idx = best_per_place[best_place]
        predicted = "unknown" if method == "ORB" and best_score == 0 else best_place
        reference = references[best_idx] if predicted != "unknown" else None
        xy, angle = pose_errors(query, reference) if reference else ("", "")
        ranked = sorted((s for s, _ in best_per_place.values()), reverse=True)

        predictions.append({
            "query": query["filename"],
            "true_place": query["place"],
            "predicted": predicted,
            "reference": reference["filename"] if reference else "",
            "correct": int(predicted == query["place"]),
            "score": round(best_score, 5),  # ORB: matches; DINO: cosine
            "margin_top2": round(ranked[0] - ranked[1], 5),
            "xy_error_m": xy,
            "angle_error_deg": angle,
            **{f"score_{p}": round(best_per_place[p][0], 5) for p in places},
        })
        confusion[query["place"]][predicted] += 1

    class_metrics = []
    for place in places:
        tp = confusion[place][place]
        fp = sum(confusion[other][place] for other in places if other != place)
        fn = sum(confusion[place][p] for p in columns if p != place)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        class_metrics.append({"place": place, "support": tp + fn,
                              "precision": round(precision, 4),
                              "recall": round(recall, 4), "f1": round(f1, 4)})

    correct = sum(r["correct"] for r in predictions)
    macro_f1 = sum(r["f1"] for r in class_metrics) / len(places)
    errors = [r["xy_error_m"] for r in predictions if r["xy_error_m"] != ""]
    method_dir = OUT / method.lower()
    method_dir.mkdir(parents=True, exist_ok=True)
    write_csv(method_dir / "predictions.csv", predictions)
    write_csv(method_dir / "class_metrics.csv", class_metrics)
    write_csv(method_dir / "confusion.csv", [
        {"true_place": real, **confusion[real]} for real in places
    ])

    print(f"\n{method}: {correct}/{len(queries)} = {correct / len(queries):.1%}, Macro-F1={macro_f1:.3f}")
    print("Матрица ошибок (строки=истина, столбцы=предсказание):")
    print(f"{'':7}" + " ".join(f"{p:>8}" for p in columns))
    for real in places:
        print(f"{real:7}" + " ".join(f"{confusion[real][p]:8}" for p in columns))
    if errors:
        print(f"Median XY: {statistics.median(errors):.2f} м "+
              f"(координаты определены для {len(errors)}/{len(queries)} запросов)")
    print("По помещениям (Recall):", ", ".join(
        f"{m['place']}={m['recall']:.1%}" for m in class_metrics
    ))
    return predictions


# ---------------- DINOv2: как в EXP-005 ----------------
preprocess = transforms.Compose([
    transforms.Resize((518, 518)),  # сохраняем прежний baseline, хотя пропорции искажаются
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)),
])
print(f"\nЗагружаем DINOv2 ViT-S/14 ({DEVICE})...")
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
model = model.to(DEVICE).eval()


@torch.inference_mode()
def dino_vector(row):
    with Image.open(ROOT / row["path"]) as im:
        x = preprocess(im.convert("RGB")).unsqueeze(0).to(DEVICE)
    cls = model.forward_features(x)["x_norm_clstoken"]  # (1, 384)
    return F.normalize(cls, p=2, dim=1)[0]               # (384,)


def dino_encode(rows, name):
    vectors = []
    for i, row in enumerate(rows, 1):
        vectors.append(dino_vector(row))
        if i % 20 == 0 or i == len(rows):
            print(f"  {name}: {i}/{len(rows)}")
    return torch.stack(vectors)                           # (N, 384)


t0 = time.perf_counter()
ref_vectors = dino_encode(references, "Reference")
query_vectors = dino_encode(queries, "Query")
# Нормализованные векторы -> матричное умножение равно cosine similarity.
dino_scores = (query_vectors @ ref_vectors.T).cpu().numpy()
np.savez_compressed(OUT / "dinov2_embeddings.npz",
                    reference=ref_vectors.cpu().numpy(),
                    query=query_vectors.cpu().numpy())
dino_predictions = evaluate(dino_scores, "DINOv2")
print(f"DINOv2: признаки + поиск = {time.perf_counter() - t0:.1f} с (без загрузки модели)")
del model, ref_vectors, query_vectors

# ---------------- ORB: как в EXP-006 ----------------
orb = cv2.ORB_create(nfeatures=1500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def orb_desc(row):
    img = cv2.imread(str(ROOT / row["path"]), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(ROOT / row["path"])
    h, w = img.shape
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        img = cv2.resize(img, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_AREA)
    _, desc = orb.detectAndCompute(img, None)  # (N, 32) бинарных ORB-дескрипторов
    return desc


def count_matches(q, ref):
    if q is None or ref is None or len(ref) < 2:
        return 0
    pairs = matcher.knnMatch(q, ref, k=2)
    return sum(1 for pair in pairs if len(pair) == 2
               and pair[0].distance < 0.75 * pair[1].distance)


t0 = time.perf_counter()
reference_desc = [orb_desc(r) for r in references]
query_desc = [orb_desc(q) for q in queries]
orb_scores = np.zeros((len(queries), len(references)), dtype=np.int32)
for i, q in enumerate(query_desc):
    for j, ref in enumerate(reference_desc):
        orb_scores[i, j] = count_matches(q, ref)
    if (i + 1) % 20 == 0 or i + 1 == len(queries):
        print(f"  ORB Query: {i + 1}/{len(queries)}")
orb_predictions = evaluate(orb_scores, "ORB")
print(f"ORB: признаки + поиск = {time.perf_counter() - t0:.1f} с")

# ---------------- Сравнение на тех же запросах ----------------
comparison = []
for orb_row, dino_row in zip(orb_predictions, dino_predictions):
    assert orb_row["query"] == dino_row["query"]  # одна и та же Query
    comparison.append({
        "query": orb_row["query"], "true_place": orb_row["true_place"],
        "orb_predicted": orb_row["predicted"], "dino_predicted": dino_row["predicted"],
        "orb_correct": orb_row["correct"], "dino_correct": dino_row["correct"],
        "orb_matches": orb_row["score"], "dino_cosine": dino_row["score"],
        "orb_xy_error_m": orb_row["xy_error_m"],
        "dino_xy_error_m": dino_row["xy_error_m"],
    })
write_csv(OUT / "comparison.csv", comparison)
both = sum(r["orb_correct"] and r["dino_correct"] for r in comparison)
only_orb = sum(r["orb_correct"] and not r["dino_correct"] for r in comparison)
only_dino = sum(not r["orb_correct"] and r["dino_correct"] for r in comparison)
print(f"\nСравнение: оба правильны={both}, только ORB={only_orb}, "+
      f"только DINOv2={only_dino}, оба ошиблись={len(comparison) - both - only_orb - only_dino}")
print("Результаты:", OUT)
