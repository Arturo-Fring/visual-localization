"""EXP-016: DINOv3 ViT-S/16 CLS на COLD и OpenLORIS-Location.

Протоколы те же, что в EXP-012 / EXP-013; веса ТОЛЬКО facebook/*.

  python scripts/exp016_dinov3.py --inspect
  python scripts/exp016_dinov3.py --intro
  python scripts/exp016_dinov3.py --dataset cold
  python scripts/exp016_dinov3.py --dataset openloris
  python scripts/exp016_dinov3.py --dataset all

Нужен одобренный доступ к https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m
и локальная авторизация: hf auth login
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import time
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_COLD = ROOT / "data/processed"
DATA_LORIS = DATA_COLD / "openloris_location_exp013"
OUT = ROOT / "results/exp016_dinov3"
MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"
MODEL_DIM = 384
# Опираемся на официальный config/preprocessor_config, а не смешиваем с v2 (518x518).
CACHE_VERSION = "exp016-dinov3-hf-cls-v1"


def load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_rows(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or (list(dict.fromkeys(k for row in rows for k in row)) if rows else None)
    if not columns:
        raise ValueError(f"Невозможно сохранить пустую таблицу: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def get_dataset(name: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Эталоны 1, эталоны 2, запросы; для COLD обе эталонные базы одинаковые."""
    if name == "cold":
        refs = load_rows(DATA_COLD / "cold_cloudy_exp009/reference.csv")[:140]
        queries = load_rows(DATA_COLD / "cold_sunny_full/query.csv")
        if len(refs) != 140 or len(queries) != 753:
            raise ValueError("COLD: ожидаются 140 Cloudy Reference и 753 Sunny Query")
        if {r["place"] for r in refs} != {q["place"] for q in queries}:
            raise ValueError("COLD: несовпадение набора меток")
        if len(set(r["filename"] for r in refs)) != 140 or len(set(q["filename"] for q in queries)) != 753:
            raise ValueError("COLD: дублирующиеся файлы")
        if any(float(queries[i]["time"]) > float(queries[i + 1]["time"]) for i in range(752)):
            raise ValueError("COLD: Query не упорядочены по времени")
        return refs, refs, queries

    if name == "openloris":
        ref1 = load_rows(DATA_LORIS / "reference_1.csv")
        ref2 = load_rows(DATA_LORIS / "reference_2.csv")
        queries = load_rows(DATA_LORIS / "query.csv")
        if (len(ref1), len(ref2), len(queries)) != (29, 58, 503):
            raise ValueError("OpenLORIS: ожидается 29/58 Reference и 503 Query")
        s1 = {r["image_id"] for r in ref1}
        s2 = {r["image_id"] for r in ref2}
        sq = {q["image_id"] for q in queries}
        if not s1.issubset(s2) or s2 & sq or len(s1) != 29 or len(s2) != 58 or len(sq) != 503:
            raise ValueError("OpenLORIS: пересечение или повторы между выборками")
        labels = {r["place"] for r in ref1}
        if labels != {r["place"] for r in ref2} or labels != {q["place"] for q in queries}:
            raise ValueError("OpenLORIS: набор меток различается")
        if any(Counter(r["place"] for r in ref2)[p] != 2 for p in labels):
            raise ValueError("OpenLORIS: не по два эталона на место")
        return ref1, ref2, queries

    raise ValueError(name)


def key(row: dict, name: str) -> str:
    return row["image_id"] if name == "openloris" else row["filename"]


def prepare_unique(name: str, a: list[dict], b: list[dict]) -> list[dict]:
    items = {key(r, name): r for r in a + b}
    return list(items.values())


def signature(name: str, rows: list[dict]) -> str:
    h = hashlib.sha256(f"{CACHE_VERSION}|{MODEL_ID}|{name}".encode())
    for r in rows:
        if name == "cold":
            p = ROOT / r["path"]
            stat = p.stat()
            part = (key(r, name), r["path"], r["place"], str(stat.st_size), str(stat.st_mtime_ns))
        else:
            p = ROOT / r["archive"]
            stat = p.stat()
            part = (key(r, name), r["archive"], r["member"], r["place"],
                    r["crc32"], r["bytes"], str(stat.st_size), str(stat.st_mtime_ns))
        h.update(("|".join(part) + "\n").encode())
    return h.hexdigest()


def load_network(device: str):
    """Загружает только ОФИЦИАЛЬНЫЕ одобренные веса через Hugging Face."""
    try:
        import torch
        from transformers import AutoModel, AutoImageProcessor
    except ImportError as exc:
        raise SystemExit('Зависимости: uv pip install "transformers>=4.56,<5" huggingface_hub') from exc

    print(f"Загрузка модели: {MODEL_ID}")
    try:
        processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    except Exception as exc:
        raise SystemExit(
            "Не удалось загрузить официальные веса DINOv3.\n"
            "1. Открой https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m\n"
            "2. Прими условия и дождись предоставления доступа.\n"
            "3. Выполни `hf auth login` в терминале (ТОКЕН НЕ ПРИСЫЛАЙ).\n"
            f"Первоначальная ошибка: {type(exc).__name__}: {exc}"
        ) from exc
    if getattr(model.config, "hidden_size", None) != MODEL_DIM:
        raise ValueError(f"Не та модель, размерность: {model.config.hidden_size}")
    print("Preprocessor:", getattr(processor, "size", None), "normalization:",
          getattr(processor, "image_mean", None))

    @torch.inference_mode()
    def encode(image):
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        output = model(**inputs)
        # В официальной HF-реализации pooler_output = нормализованный CLS.
        vector = getattr(output, "pooler_output", None)
        if vector is None:
            vector = output.last_hidden_state[:, 0, :]
        vector = torch.nn.functional.normalize(vector.float(), dim=-1)
        if tuple(vector.shape) != (1, MODEL_DIM):
            raise ValueError(f"DINOv3: неожиданная форма выхода {tuple(vector.shape)}")
        result = vector[0].cpu().numpy().astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("DINOv3: получен NaN/Inf")
        return result

    return model, encode


def collect_vectors(name: str, rows: list[dict], device: str, force: bool) -> tuple[np.ndarray, float, str]:
    import torch
    from PIL import Image
    output = OUT / name
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "embeddings.npz"
    expected = [key(r, name) for r in rows]
    fp = signature(name, rows)

    if cache.exists() and not force:
        try:
            with np.load(cache, allow_pickle=False) as data:
                if (str(data["signature"].item()) == fp and
                    list(data["image_id"]) == expected and
                    data["vectors"].shape == (len(rows), MODEL_DIM) and
                    np.isfinite(data["vectors"]).all()):
                    print(f"{name}: проверенный кэш эмбеддингов ({cache})")
                    return data["vectors"].copy(), float(data["feature_seconds"]), "cache"
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            print(f"{name}: неверный/повреждённый кэш, пересчёт")

    model, encode = load_network(device)
    vectors = []
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    if name == "openloris":
        with ExitStack() as stack:
            handles = {
                archive: stack.enter_context(zipfile.ZipFile(ROOT / archive))
                for archive in sorted({row["archive"] for row in rows})
            }
            for i, row in enumerate(rows, 1):
                with handles[row["archive"]].open(row["member"]) as stream:
                    png = stream.read()
                with Image.open(io.BytesIO(png)) as im:
                    vectors.append(encode(im))
                if i % 100 == 0 or i == len(rows):
                    print(f"{name}: признаки {i}/{len(rows)}")
    else:
        for i, row in enumerate(rows, 1):
            with Image.open(ROOT / row["path"]) as im:
                vectors.append(encode(im))
            if i % 100 == 0 or i == len(rows):
                print(f"{name}: признаки {i}/{len(rows)}")
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    matrix = np.stack(vectors).astype(np.float32)
    assert matrix.shape == (len(rows), MODEL_DIM)
    # Атомарное сохранение: не оставлять повреждённый NPZ при сбое.
    tmp = cache.with_name(cache.name + ".tmp")
    with tmp.open("wb") as output_stream:
        np.savez_compressed(output_stream, vectors=matrix, image_id=np.asarray(expected),
                            signature=np.array(fp), feature_seconds=np.array(seconds))
    os.replace(tmp, cache)
    del model, encode
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"{name}: эмбеддинги сохранены за {seconds:.2f} с")
    return matrix, seconds, "new"


def confusion_metrics(truth: list[str], pred: list[str], places: list[str]):
    cm = {p: Counter() for p in places}
    for t, g in zip(truth, pred):
        cm[t][g] += 1
    per_place = []
    for p in places:
        tp = cm[p][p]
        fp = sum(cm[other][p] for other in places if other != p)
        fn = sum(cm[p][other] for other in places if other != p)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_place.append({"place": p, "support": tp + fn, "precision": round(precision, 6),
                          "recall": round(recall, 6), "f1": round(f1, 6)})
    accuracy = sum(t == g for t, g in zip(truth, pred)) / len(truth)
    return accuracy, float(np.mean([r["f1"] for r in per_place])), cm, per_place



def error_episodes(queries: list[dict], pred: list[str]) -> list[dict]:
    """Как в EXP-012: ошибочный эпизод делится сменой истины и паузой >2 с."""
    episodes = []
    start = None

    def finish(end):
        nonlocal start
        if start is None:
            return
        episodes.append({
            "episode": len(episodes) + 1, "start_index": start, "end_index": end,
            "start_time": queries[start]["time"], "end_time": queries[end]["time"],
            "duration_s": round(float(queries[end]["time"]) - float(queries[start]["time"]), 4),
            "frames": end - start + 1, "true_place": queries[start]["place"],
            "predicted_places": ",".join(sorted(set(pred[start:end+1]))),
            "start_frame": queries[start]["filename"],
            "end_frame": queries[end]["filename"],
        })
        start = None

    for i, (row, prediction) in enumerate(zip(queries, pred)):
        wrong = row["place"] != prediction
        if start is not None and (
            not wrong or row["place"] != queries[i - 1]["place"]
            or float(row["time"]) - float(queries[i - 1]["time"]) > 2.0
        ):
            finish(i - 1)
        if wrong and start is None:
            start = i
    finish(len(queries) - 1)
    return episodes

def evaluate(name: str, label: str, refs: list[dict], queries: list[dict],
             vectors: np.ndarray, positions: dict[str, int], feature_s: float, cache_source: str):
    folder = OUT / name / label
    folder.mkdir(parents=True, exist_ok=True)
    places = sorted({r["place"] for r in refs})
    ref_labels = np.asarray([r["place"] for r in refs])
    true = [q["place"] for q in queries]
    ref_features = vectors[[positions[key(r, name)] for r in refs]]
    query_features = vectors[[positions[key(q, name)] for q in queries]]
    start = time.perf_counter()
    sim = query_features @ ref_features.T
    search_s = time.perf_counter() - start
    best_ref = np.argmax(sim, axis=1)
    pred = ref_labels[best_ref].tolist()
    acc, f1, cm, per_place = confusion_metrics(true, pred, places)
    place_scores = np.column_stack([sim[:, ref_labels == p].max(axis=1) for p in places])
    by_place_top = np.argsort(-place_scores, axis=1, kind="stable")
    # OpenLORIS EXP-013: top-5 УНИКАЛЬНЫХ мест. COLD EXP-012: top-5 ЭТАЛОНОВ.
    if name == "openloris":
        recall5 = [true[i] in [places[j] for j in by_place_top[i, :5]] for i in range(len(queries))]
    else:
        by_ref = np.argsort(-sim, axis=1, kind="stable")[:, :5]
        recall5 = [true[i] in ref_labels[by_ref[i]] for i in range(len(queries))]
    margins = np.sort(place_scores, axis=1)[:, -1] - np.sort(place_scores, axis=1)[:, -2]

    predictions, xy_errors = [], []
    for i, query in enumerate(queries):
        winner = refs[int(best_ref[i])]
        row = {
            "image_id": key(query, name),
            "true_place": query["place"], "predicted_place": pred[i],
            "correct": int(query["place"] == pred[i]),
            "reference_id": key(winner, name),
            "cosine": round(float(sim[i, best_ref[i]]), 6),
            "place_margin": round(float(margins[i]), 6),
            "correct_place_in_top5": int(recall5[i]),
        }
        if name == "cold":
            row["time"] = query["time"]
            row["index"] = i
            xy = math.hypot(float(query["x"]) - float(winner["x"]),
                            float(query["y"]) - float(winner["y"]))
            row["xy_error_m"] = round(xy, 6)
            xy_errors.append(xy)
        else:
            row["scene"] = query["scene"]
        predictions.append(row)

    save_rows(folder / "predictions.csv", predictions)
    save_rows(folder / "class_metrics.csv", per_place)
    save_rows(folder / "confusion.csv",
              [{"true_place": p, **{other: cm[p][other] for other in places}} for p in places],
              ["true_place", *places])
    np.savez_compressed(folder / "place_scores.npz", scores=place_scores.astype(np.float32),
                        places=np.asarray(places), query_ids=np.asarray([key(q, name) for q in queries]),
                        truth=np.asarray(true))
    summary = {
        "experiment": "EXP-016", "dataset": name, "config": label,
        "model": "DINOv3_ViTS16_CLS_384", "reference_count": len(refs),
        "query_count": len(queries), "correct": sum(p["correct"] for p in predictions),
        "accuracy": round(acc, 6), "macro_f1": round(f1, 6),
        "place_recall_at_5": round(float(np.mean(recall5)), 6),
        "feature_seconds_all_unique": round(feature_s, 3),
        "search_seconds_all_queries": round(search_s, 6), "feature_source": cache_source,
    }
    if name == "cold":
        # Понятные метрики для сопоставления с EXP-012/015.
        old_csv = DATA_COLD / "cold_sunny_v1/query.csv"
        if old_csv.is_file():
            old_ids = {r["filename"] for r in load_rows(old_csv)}
            subset = [p for p in predictions if p["image_id"] in old_ids]
            summary["old_80_found"] = len(subset)
            summary["old_80_correct"] = sum(p["correct"] for p in subset)
        summary["recall_at_1m"] = round(float(np.mean(np.asarray(xy_errors) <= 1)), 6)
        summary["median_xy_m"] = round(float(np.median(xy_errors)), 6)
        summary["p90_xy_m"] = round(float(np.percentile(xy_errors, 90)), 6)
        episodes = error_episodes(queries, pred)
        times = [float(q["time"]) for q in queries]
        spurious = sum(pred[i] != pred[i-1] and true[i] == true[i-1]
                       and (times[i] - times[i-1]) <= 2.0 for i in range(1, len(queries)))
        summary["error_episodes"] = len(episodes)
        summary["spurious_switches_inside_place"] = spurious
        save_rows(folder / "error_episodes.csv", episodes,
                  ["episode", "start_index", "end_index", "start_time", "end_time", "duration_s",
                   "frames", "true_place", "predicted_places", "start_frame", "end_frame"])
        # Не делаем вывода о корректности будущего HMM только по этим метрикам.
    else:
        scene_metrics = []
        for scene in sorted({q["scene"] for q in queries}):
            subset = [p for p in predictions if p["scene"] == scene]
            scene_metrics.append({"scene": scene, "query": len(subset),
                                  "correct": sum(p["correct"] for p in subset),
                                  "accuracy": round(float(np.mean([p["correct"] for p in subset])), 6)})
        save_rows(folder / "scene_metrics.csv", scene_metrics)
    save_rows(folder / "summary.csv", [summary])
    (folder / "config.json").write_text(json.dumps({
        "model_id": MODEL_ID, "feature": "pooler_output / normalized CLS", "preprocessing":
        "official HF image processor (default 224x224)", "cosine_normalized": True,
        "dataset": name, "config": label,
        "notes": "Top-1 one best reference, place_scores are NOT calibrated probabilities; "
                 "OpenLORIS PlaceRecall@5 uses distinct PLACES; COLD uses top5 REFERENCE images",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  {label}: Accuracy {acc:.2%} ({summary['correct']}/{len(queries)}), "
          f"Macro-F1 {f1:.3f}, PlaceRecall@5 {summary['place_recall_at_5']:.2%}")
    if name == "cold":
        print(f"  Recall@1m {summary['recall_at_1m']:.2%}; "
              f"ошибочных эпизодов {summary['error_episodes']}; ложных переключений {spurious}")
    else:
        print("  По средам:", ", ".join(f"{s['scene']} {s['accuracy']:.1%}" for s in scene_metrics))
    return summary


def run_one(name: str, device: str, force: bool):
    ref1, ref2, query = get_dataset(name)
    rows = prepare_unique(name, ref2, query)
    if len(rows) != len(ref2) + len(query):
        raise ValueError("Неправильные ID датасета или пересечение")
    print(f"\n{name.upper()}: {len(ref1)}/{len(ref2)} эталонов, {len(query)} запросов, "
          f"{len(set(r['place'] for r in query))} мест")
    vecs, seconds, source = collect_vectors(name, rows, device, force)
    positions = {key(r, name): i for i, r in enumerate(rows)}
    summaries = []
    if name == "cold":
        summaries.append(evaluate(name, "ref140", ref1, query, vecs, positions, seconds, source))
    else:
        for n, refs in [(1, ref1), (2, ref2)]:
            summaries.append(evaluate(name, f"ref{n}", refs, query, vecs, positions, seconds, source))
    save_rows(OUT / name / "comparison.csv", summaries)
    return summaries


def inspect():
    for name in ("cold", "openloris"):
        a, b, q = get_dataset(name)
        print(f"{name}: {len(a)}/{len(b)} Ref, {len(q)} Query, "
              f"places={len({r['place'] for r in q})}")
        if name == "openloris":
            for row in a[:1]:
                with zipfile.ZipFile(ROOT / row["archive"]) as z:
                    if row["member"] not in z.namelist():
                        raise ValueError("OpenLORIS: PNG отсутствует в ZIP")
        else:
            assert all((ROOT / r["path"]).is_file() for r in a[:1] + q[:1])
    print("Проверка данных пройдена. Веса DINOv3 не загружались.")


def intro(device: str):
    import torch
    from PIL import Image
    a, b, qs = get_dataset("cold")
    _, encode = load_network(device)
    with Image.open(ROOT / qs[0]["path"]) as im:
        v = encode(im)
    print("DINOv3 ViT-S/16, CLS:", v.shape,
          "L2:", round(float(np.linalg.norm(v)), 6),
          "первые 8:", np.round(v[:8], 4).tolist())


def main():
    parser = argparse.ArgumentParser(description="EXP-016: official DINOv3 ViT-S/16 CLS")
    parser.add_argument("--inspect", action="store_true", help="Только проверка CSV и архивов, без модели")
    parser.add_argument("--intro", action="store_true", help="1 фотография COLD, форма эмбеддинга")
    parser.add_argument("--dataset", choices=("cold", "openloris", "all"), default="all")
    parser.add_argument("--force", action="store_true", help="Пересчитать признаки, игнорируя кэш")
    args = parser.parse_args()
    if args.inspect:
        inspect()
        return
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство:", device)
    if args.intro:
        intro(device)
        return
    names = ("cold", "openloris") if args.dataset == "all" else (args.dataset,)
    all_rows = []
    for name in names:
        all_rows.extend(run_one(name, device, args.force))
    # Сохраняем только строки текущего и ранее завершённых датасетов.
    combined = []
    for name in ("cold", "openloris"):
        path = OUT / name / "comparison.csv"
        if path.exists():
            combined.extend(load_rows(path))
    if combined:
        save_rows(OUT / "comparison.csv", combined, list(combined[0]))
    print("\nEXP-016 завершён. Результаты:", OUT)


if __name__ == "__main__":
    main()
