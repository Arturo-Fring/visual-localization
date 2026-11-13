"""EXP-015: AnyLoc-style на COLD (140 Cloudy Reference -> 753 Sunny Query).

Точная конфигурация нашего EXP-014, перенесённая на COLD:
  - DINOv2 ViT-S/14, слой 11, facet=value, 322x322, 529x384 патчей;
  - VLAD с 8 центрами, hard assignment, cosine distance;
  - словарь обучается только на 140 Cloudy Reference (НИ ОДНОГО Sunny кадра).

Это облегчённая AnyLoc-style адаптация, НЕ официальный ViT-G/14 AnyLoc.

Запуск из корня проекта:
    python scripts/exp015_anyloc_cold.py --inspect
    python scripts/exp015_anyloc_cold.py
    python scripts/exp015_anyloc_cold.py --force
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF_CSV = ROOT / "data/processed/cold_cloudy_exp009/reference.csv"
QUERY_CSV = ROOT / "data/processed/cold_sunny_full/query.csv"
OLD_QUERY_CSV = ROOT / "data/processed/cold_sunny_v1/query.csv"
OUT = ROOT / "results/exp015_anyloc_cold"
OFFICIAL_UTILS = ROOT / "third_party/anyloc/utilities.py"
MODEL_ID = "AnyLoc_style_DINOv2_ViTS14_Value_L11_VLAD8_3072"
VERSION = "exp015-v1"
INPUT_SIZE = (322, 322)
N_PATCHES, PATCH_DIM, K = 529, 384, 8
CONFIG = {
    "experiment": "EXP-015",
    "model": MODEL_ID,
    "version": VERSION,
    "backbone": "dinov2_vits14",
    "facet": "value",
    "layer": 11,
    "input_size": list(INPUT_SIZE),
    "patches": N_PATCHES,
    "patch_dim": PATCH_DIM,
    "num_clusters": K,
    "vlad_mode": "hard",
    "distance": "cosine",
    "num_references": 140,
    "vocabulary_fit": "Only 140 Cloudy references; no Sunny queries",
    "protocol": "COLD seq3_cloudy1 references -> seq3_sunny1 all queries",
    "note": "AnyLoc-style adaptation, not original ViT-G/14 configuration",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or (list(rows[0]) if rows else None)
    if not columns:
        raise ValueError(f"Неизвестны столбцы для сохранения {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def inspect_data():
    if not REF_CSV.is_file() or not QUERY_CSV.is_file():
        raise FileNotFoundError("Нет CSV COLD; должны быть выполнены EXP-009 и EXP-012")
    refs = read_csv(REF_CSV)[:140]
    queries = read_csv(QUERY_CSV)
    if len(refs) != 140 or len(queries) != 753:
        raise ValueError(f"Ожидаются 140 Cloudy / 753 Sunny, получены {len(refs)} / {len(queries)}")
    needed = {"path", "filename", "place", "x", "y", "angle"}
    for split_name, rows in (("Reference", refs), ("Query", queries)):
        if not needed.issubset(rows[0]):
            raise ValueError(f"В {split_name} CSV отсутствуют поля: {needed - set(rows[0])}")
        names = [r["filename"] for r in rows]
        if len(names) != len(set(names)):
            raise ValueError(f"В {split_name} имеются дубликаты")
        missing = [r["path"] for r in rows if not (ROOT / r["path"]).is_file()]
        if missing:
            raise FileNotFoundError(f"В {split_name} не найден файл: {missing[0]}")
    if {r["place"] for r in refs} != {q["place"] for q in queries}:
        raise ValueError("Наборы мест не совпадают")
    if set(r["path"] for r in refs) & set(q["path"] for q in queries):
        raise ValueError("Reference/Query имеют общие файлы")
    times = [float(row["time"]) for row in queries]
    if any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("Sunny Query не отсортированы по времени")
    old = {r["filename"] for r in read_csv(OLD_QUERY_CSV)} if OLD_QUERY_CSV.is_file() else set()
    if old and not old.issubset({q["filename"] for q in queries}):
        raise ValueError("Из 753 Sunny Query исчезли кадры прежнего эксперимента")
    print(f"EXP-015: {len(refs)} Cloudy Reference -> {len(queries)} Sunny Query; "+
          f"из прежней выборки: {len(old)}")
    print("Места Query:", dict(sorted(Counter(r["place"] for r in queries).items())))
    print("VLAD-словарь: только Cloudy Reference; метки Sunny НЕ участвуют в обучении")
    return refs, queries, old


def fingerprint(rows, split):
    """Кэш привязан к файлам, обработке и версии официального модуля AnyLoc."""
    h = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode())
    h.update(split.encode())
    if not OFFICIAL_UTILS.is_file():
        raise FileNotFoundError("Нет third_party/anyloc/utilities.py из EXP-014")
    h.update(hashlib.sha256(OFFICIAL_UTILS.read_bytes()).digest())
    for row in rows:
        path = ROOT / row["path"]
        st = path.stat()
        h.update(f"{row['path']}|{row['filename']}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def save_npz_safely(path, **arrays):
    """Не оставляет частично записанный кэш после прерванной работы."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def patch_features(rows, split, device, force=False):
    """Извлечение и отдельное кэширование патчей по Reference и Query."""
    cache = OUT / f"patches_{split}.npz"
    stamp = fingerprint(rows, split)
    names = [r["filename"] for r in rows]
    expected_shape = (len(rows), N_PATCHES, PATCH_DIM)
    if cache.is_file() and not force:
        try:
            with np.load(cache, allow_pickle=False) as z:
                if (z["patches"].shape == expected_shape and
                        str(z["fingerprint"].item()) == stamp and
                        list(z["filenames"]) == names):
                    arr = z["patches"].copy()
                    if np.isfinite(arr).all():
                        print(f"Патчи {split}: используем кэш ({len(rows)} кадров)")
                        return arr, 0.0, "cached"
        except (OSError, ValueError, KeyError, EOFError):
            pass
        print(f"Патчи {split}: неверный/повреждённый кэш, пересчитываем")

    import torch
    from PIL import Image
    from torchvision import transforms

    sys.path.insert(0, str(OFFICIAL_UTILS.parent))
    from utilities import DinoV2ExtractFeatures

    extractor = DinoV2ExtractFeatures(
        "dinov2_vits14", 11, facet="value", use_cls=False,
        norm_descs=True, device=device,
    )
    preprocess = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    patches = []
    for i, row in enumerate(rows, 1):
        with Image.open(ROOT / row["path"]) as img:
            x = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            item = extractor(x)[0].cpu().numpy().astype(np.float16)
        if item.shape != (N_PATCHES, PATCH_DIM):
            raise ValueError(f"Неверная размерность патчей: {item.shape}")
        patches.append(item)
        if i % 100 == 0 or i == len(rows):
            print(f"AnyLoc: {split} {i}/{len(rows)}")
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    arr = np.stack(patches)
    if not np.isfinite(arr).all():
        raise ValueError("Патч-дескрипторы содержат NaN/Inf")
    save_npz_safely(cache, patches=arr, filenames=np.asarray(names),
                    fingerprint=np.array(stamp))
    print(f"Патчи {split} сохранены: {cache.name}, {seconds:.1f} с")
    del extractor, patches
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return arr, seconds, "computed"


def encode_vlad(ref_patches, query_patches):
    """Кластеры VLAD обучаются СТРОГО по Cloudy, используются для обоих наборов."""
    import torch
    sys.path.insert(0, str(OFFICIAL_UTILS.parent))
    from utilities import VLAD

    torch.manual_seed(42)
    np.random.seed(42)
    vlad = VLAD(num_clusters=K, desc_dim=PATCH_DIM, cache_dir=None,
                dist_mode="cosine", vlad_mode="hard")
    train = torch.from_numpy(ref_patches.reshape(-1, PATCH_DIM).astype(np.float32))
    print(f"Обучаем VLAD-{K}: {len(ref_patches)} Cloudy кадров, "+
          f"{len(train)} патчей; Sunny не используется")
    start = time.perf_counter()
    vlad.fit(train)
    centers = vlad.c_centers.detach().cpu().numpy().astype(np.float32)
    np.save(OUT / "centers_cloudy140.npy", centers)
    train_seconds = time.perf_counter() - start

    def generate(patches, tag):
        output = []
        start_generate = time.perf_counter()
        for i, patch in enumerate(patches, 1):
            desc = vlad.generate(torch.from_numpy(patch.astype(np.float32)))
            vec = desc.detach().cpu().numpy().astype(np.float32)
            if vec.shape != (K * PATCH_DIM,):
                raise ValueError(f"Неверный VLAD-дескриптор: {vec.shape}")
            length = np.linalg.norm(vec)
            if length <= 1e-12 or not np.isfinite(length):
                raise ValueError("Нулевой или некорректный VLAD-дескриптор")
            output.append(vec / length)
            if i % 100 == 0 or i == len(patches):
                print(f"AnyLoc VLAD: {tag} {i}/{len(patches)}")
        return np.stack(output), time.perf_counter() - start_generate

    rv, rt = generate(ref_patches, "Reference")
    qv, qt = generate(query_patches, "Query")
    print(f"VLAD: обучение словаря {train_seconds:.2f} с; "+
          f"генерация дескрипторов {rt + qt:.2f} с")
    return rv, qv, train_seconds, rt + qt


def get_embeddings(refs, queries, device, force=False):
    cache = OUT / "embeddings.npz"
    stamp = hashlib.sha256((fingerprint(refs, "Reference") +
                            fingerprint(queries, "Query")).encode()).hexdigest()
    if cache.is_file() and not force:
        try:
            with np.load(cache, allow_pickle=False) as z:
                if (str(z["fingerprint"].item()) == stamp and
                        list(z["ref_names"]) == [r["filename"] for r in refs] and
                        list(z["query_names"]) == [q["filename"] for q in queries] and
                        z["reference"].shape == (140, 3072) and
                        z["query"].shape == (753, 3072)):
                    print("AnyLoc: используем готовые VLAD-эмбеддинги")
                    return z["reference"].copy(), z["query"].copy(), {
                        "reference_feature_s": 0, "query_feature_s": 0,
                        "vlad_fit_s": 0, "vlad_generate_s": 0,
                        "timing_source": "cached",
                    }
        except (OSError, ValueError, KeyError, EOFError):
            pass
    rp, rt, source_r = patch_features(refs, "Reference", device, force)
    qp, qt, source_q = patch_features(queries, "Query", device, force)
    rv, qv, fit_time, gen_time = encode_vlad(rp, qp)
    save_npz_safely(
        cache, reference=rv, query=qv,
        ref_names=np.asarray([r["filename"] for r in refs]),
        query_names=np.asarray([q["filename"] for q in queries]),
        fingerprint=np.array(stamp),
    )
    print("AnyLoc: готовые эмбеддинги сохранены:", cache)
    return rv, qv, {
        "reference_feature_s": rt, "query_feature_s": qt,
        "vlad_fit_s": fit_time, "vlad_generate_s": gen_time,
        "timing_source": f"Reference:{source_r};Query:{source_q}",
    }


def evaluate(refs, queries, ref_vectors, query_vectors, old_names, timings):
    """Повторяет правила метрик EXP-012, не изменяя исходные результаты."""
    import exp012_cold_full as baseline

    places = sorted({r["place"] for r in refs})
    truth = [q["place"] for q in queries]
    ref_places = np.asarray([r["place"] for r in refs])
    start = time.perf_counter()
    cosine = query_vectors @ ref_vectors.T
    elapsed_search = time.perf_counter() - start
    nearest = cosine.argmax(axis=1)
    predictions = ref_places[nearest].tolist()
    accuracy, macro_f1, confusion, by_place = baseline.calc_metrics(truth, predictions, places)

    place_scores = np.stack([cosine[:, ref_places == p].max(axis=1) for p in places], axis=1)
    sorted_scores = np.sort(place_scores, axis=1)
    margins = sorted_scores[:, -1] - sorted_scores[:, -2]
    top5 = np.argsort(-cosine, axis=1)[:, :5]
    top5_correct = np.any(ref_places[top5] == np.asarray(truth)[:, None], axis=1)

    segments = baseline.truth_segments(queries)
    transitions = [s["start_index"] for s in segments[1:]]
    times = np.asarray([float(q["time"]) for q in queries])
    transition_times = times[transitions] if transitions else np.array([])
    if len(transition_times):
        near = np.any(np.abs(times[:, None] - transition_times[None, :]) <= 2.0, axis=1)
    else:
        near = np.zeros(len(queries), dtype=bool)

    rows = []
    xy_errors = []
    for i, (query, ref_idx) in enumerate(zip(queries, nearest)):
        ref = refs[int(ref_idx)]
        xy = math.hypot(float(query["x"]) - float(ref["x"]),
                        float(query["y"]) - float(ref["y"]))
        dangle = float(query["angle"]) - float(ref["angle"])
        angle_error = math.degrees(abs(math.atan2(math.sin(dangle), math.cos(dangle))))
        xy_errors.append(xy)
        rows.append({
            "index": i, "time": query["time"], "query": query["filename"],
            "true_place": query["place"], "predicted": predictions[i],
            "reference": ref["filename"], "correct": int(predictions[i] == truth[i]),
            "score": round(float(cosine[i, ref_idx]), 6),
            "margin_top2_places": round(float(margins[i]), 6),
            "correct_place_in_top5": int(top5_correct[i]),
            "xy_error_m": round(xy, 5), "angle_error_deg": round(angle_error, 3),
            "near_true_transition_2s": int(near[i]),
            "in_previous_80_queries": int(query["filename"] in old_names),
            **{f"score_{p}": round(float(place_scores[i, k]), 6)
               for k, p in enumerate(places)},
        })

    episodes = baseline.error_episodes(queries, predictions)
    spurious = sum(
        predictions[i] != predictions[i - 1]
        and truth[i] == truth[i - 1]
        and times[i] - times[i - 1] <= baseline.EPISODE_GAP_S
        for i in range(1, len(queries))
    )
    old_subset = [r for r in rows if r["in_previous_80_queries"]]
    summary = {
        "model": MODEL_ID,
        "reference_count": len(refs), "query_count": len(queries),
        "correct": sum(r["correct"] for r in rows),
        "accuracy": round(accuracy, 6), "macro_f1": round(macro_f1, 6),
        "place_recall_at_5": round(float(top5_correct.mean()), 6),
        "recall_at_1m": round(float((np.asarray(xy_errors) <= 1).mean()), 6),
        "median_xy_m": round(float(np.median(xy_errors)), 6),
        "p90_xy_m": round(float(np.percentile(xy_errors, 90)), 6),
        "true_transitions": len(transitions),
        "spurious_switches_inside_place": spurious,
        "error_episodes": len(episodes),
        "longest_error_episode_frames": max((e["frames"] for e in episodes), default=0),
        "accuracy_near_true_transition_2s":
            round(float(np.mean([r["correct"] for r in rows if r["near_true_transition_2s"]])), 6)
            if near.any() else "",
        "accuracy_away_from_true_transition_2s":
            round(float(np.mean([r["correct"] for r in rows if not r["near_true_transition_2s"]])), 6)
            if (~near).any() else "",
        "old_80_found": len(old_subset),
        "old_80_correct": sum(r["correct"] for r in old_subset),
        "old_80_accuracy": round(float(np.mean([r["correct"] for r in old_subset])), 6)
            if old_subset else "",
        "reference_feature_seconds": round(timings["reference_feature_s"], 4),
        "query_feature_seconds": round(timings["query_feature_s"], 4),
        "vlad_fit_seconds": round(timings["vlad_fit_s"], 4),
        "vlad_generate_seconds": round(timings["vlad_generate_s"], 4),
        "search_seconds_all_queries": round(elapsed_search, 6),
        "timing_source": timings["timing_source"],
    }

    save_csv(OUT / "predictions.csv", rows)
    save_csv(OUT / "confusion.csv", [{"true_place": p, **confusion[p]} for p in places])
    save_csv(OUT / "class_metrics.csv", by_place)
    save_csv(OUT / "error_episodes.csv", episodes, columns=[
        "episode", "start_index", "end_index", "start_time", "end_time",
        "duration_s", "frames", "true_place", "predicted_places", "start_frame", "end_frame",
    ])
    per_segment = []
    for s in segments:
        start, end = s["start_index"], s["end_index"] + 1
        hits = sum(predictions[i] == truth[i] for i in range(start, end))
        per_segment.append({**s, "correct": hits,
                            "accuracy": round(hits / (end - start), 6)})
    save_csv(OUT / "segment_metrics.csv", per_segment)
    save_csv(OUT / "summary.csv", [summary])
    save_npz_safely(OUT / "place_scores.npz", scores=place_scores.astype(np.float32),
                    places=np.asarray(places), timestamps=times,
                    query_filenames=np.asarray([r["filename"] for r in queries]),
                    true_places=np.asarray(truth))

    comparisons = []
    for candidate in ("dinov2", "eigenplaces", "salad"):
        file = ROOT / f"results/exp012_cold_full/{candidate}/summary.csv"
        if file.is_file():
            comparisons += read_csv(file)
    comparisons.append(summary)
    # Для новых столбцов в AnyLoc заполняем отсутствующие значения пустыми.
    keys = list(dict.fromkeys(key for row in comparisons for key in row))
    save_csv(OUT / "comparison_with_exp012.csv", comparisons, columns=keys)

    print(f"\nAnyLoc-style COLD: Accuracy={accuracy:.2%} "+
          f"({summary['correct']}/{len(queries)}), Macro-F1={macro_f1:.3f}")
    print(f"Recall@1m={summary['recall_at_1m']:.2%}; "+
          f"Place Recall@5={summary['place_recall_at_5']:.2%}")
    print(f"Ошибочных эпизодов: {summary['error_episodes']}; "+
          f"ложных переключений: {spurious}")
    print(f"Из прежних 80 кадров: {summary['old_80_correct']}/{summary['old_80_found']}")
    print("По помещениям:", ", ".join(
        f"{r['place']} {r['recall']:.1%}" for r in by_place))
    print("Сводное сравнение:", OUT / "comparison_with_exp012.csv")
    return summary


def main():
    parser = argparse.ArgumentParser(description="EXP-015: AnyLoc-style COLD Cloudy -> Sunny")
    parser.add_argument("--inspect", action="store_true", help="Проверить данные без запуска модели")
    parser.add_argument("--force", action="store_true", help="Игнорировать кэш и пересчитать эмбеддинги")
    args = parser.parse_args()

    refs, queries, old_names = inspect_data()
    if not OFFICIAL_UTILS.is_file():
        raise SystemExit("Не найден third_party/anyloc/utilities.py. "+
                         "Он уже использовался в EXP-014, проверь наличие.")
    if args.inspect:
        print("Проверка пройдена. Нейросеть не запускалась.")
        return
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Устройство:", device)
    refs_vec, queries_vec, timings = get_embeddings(refs, queries, device, args.force)
    evaluate(refs, queries, refs_vec, queries_vec, old_names, timings)
    print("EXP-015 завершён:", OUT)


if __name__ == "__main__":
    main()
