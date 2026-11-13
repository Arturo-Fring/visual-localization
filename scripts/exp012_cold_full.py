"""EXP-012: три VPR-модели на ВСЕХ размеченных Sunny кадрах COLD.

Cloudy: первые 140 reference.csv EXP-009. Sunny: полный хронологический проход.
Пример: python scripts/exp012_cold_full.py --model all
Повторные запуски переиспользуют эмбеддинги, если входы не изменились.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Подавляет предупреждение matplotlib о недоступном ~/.config/matplotlib.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

REF_CSV = ROOT / "data/processed/cold_cloudy_exp009/reference.csv"
QUERY_CSV = ROOT / "data/processed/cold_sunny_full/query.csv"
OLD_QUERY_CSV = ROOT / "data/processed/cold_sunny_v1/query.csv"
OUT = ROOT / "results/exp012_cold_full"
N_REFS = 140
MODELS = ("dinov2", "eigenplaces", "salad")
MODEL_INFO = {
    "dinov2": {"id": "DINOv2_ViTS14_CLS_384", "dim": 384, "preprocess": "Resize(518,518); ImageNetNormalize"},
    "eigenplaces": {"id": "EigenPlaces_ResNet18_512", "dim": 512, "preprocess": "RGB native resolution; ImageNetNormalize"},
    "salad": {"id": "SALAD_DINOv2_ViTB14_8448", "dim": 8448, "preprocess": "Resize(322,322); ImageNetNormalize"},
}
TRANSITION_WINDOW_S = 2.0  # только для описательного анализа, не настройка модели
EPISODE_GAP_S = 2.0
CACHE_VERSION = "exp012-embed-v1"


def read_csv(file):
    with file.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(file, rows, fields=None):
    file.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fields:
        raise ValueError(f"Нет данных для записи: {file}")
    with file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(references, queries, model_name):
    """Защита от использования эмбеддингов другой выборки или версии препроцессинга."""
    h = hashlib.sha256()
    h.update((CACHE_VERSION + "|" + model_name + "|" + MODEL_INFO[model_name]["preprocess"]).encode())
    for rows in (references, queries):
        for row in rows:
            path = ROOT / row["path"]
            stat = path.stat()
            h.update(f"{row['filename']}|{row['path']}|{stat.st_size}|{stat.st_mtime_ns}|{row['place']}\n".encode())
    return h.hexdigest()


def load_model(model_name, device):
    import torch
    import torch.nn.functional as F
    from torchvision import transforms

    normalizer = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    if model_name == "dinov2":
        preprocess = transforms.Compose([
            transforms.Resize((518, 518)), transforms.ToTensor(), normalizer,
        ])
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)

        @torch.inference_mode()
        def forward(x):
            return model.forward_features(x)["x_norm_clstoken"]

    elif model_name == "eigenplaces":
        preprocess = transforms.Compose([transforms.ToTensor(), normalizer])
        model = torch.hub.load(
            "gmberton/eigenplaces", "get_trained_model",
            backbone="ResNet18", fc_output_dim=512, trust_repo=True,
        )

        @torch.inference_mode()
        def forward(x):
            return model(x)

    elif model_name == "salad":
        preprocess = transforms.Compose([
            transforms.Resize((322, 322)), transforms.ToTensor(), normalizer,
        ])
        model = torch.hub.load("serizba/salad", "dinov2_salad", trust_repo=True)

        @torch.inference_mode()
        def forward(x):
            return model(x)

    else:
        raise ValueError(model_name)

    model = model.to(device).eval()

    @torch.inference_mode()
    def encode_one(row):
        from PIL import Image
        with Image.open(ROOT / row["path"]) as im:
            x = preprocess(im.convert("RGB")).unsqueeze(0).to(device)
        # Все три метода сравниваем по cosine; повторная L2-нормализация безопасна.
        vector = F.normalize(forward(x).float(), dim=1)[0]
        return vector.cpu().numpy()

    return model, encode_one


def compute_or_read_embeddings(model_name, references, queries, device, force=False):
    import torch

    folder = OUT / model_name
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "embeddings.npz"
    signature = fingerprint(references, queries, model_name)
    if file.is_file() and not force:
        with np.load(file, allow_pickle=False) as z:
            valid = (
                str(z["fingerprint"].item()) == signature
                and list(z["reference_filenames"]) == [r["filename"] for r in references]
                and list(z["query_filenames"]) == [q["filename"] for q in queries]
                and z["reference"].shape == (len(references), MODEL_INFO[model_name]["dim"])
                and z["query"].shape == (len(queries), MODEL_INFO[model_name]["dim"])
            )
            if valid:
                print(f"{model_name}: корректный кэш эмбеддингов ({file})")
                return (z["reference"].copy(), z["query"].copy(),
                        float(z["reference_seconds"].item()), float(z["query_seconds"].item()), "cached")
        print(f"{model_name}: старый кэш не соответствует данным — пересчитываем")

    print(f"{model_name}: загружаем предобученную модель ({device})")
    model, encode_one = load_model(model_name, device)

    def encode(rows, label):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        vecs = []
        for i, row in enumerate(rows, 1):
            vecs.append(encode_one(row))
            if i % 100 == 0 or i == len(rows):
                print(f"{model_name}: {label} {i}/{len(rows)}")
        if device == "cuda":
            torch.cuda.synchronize()
        return np.stack(vecs).astype(np.float32), time.perf_counter() - start

    refs, ref_time = encode(references, "Reference")
    qs, query_time = encode(queries, "Query")
    assert np.isfinite(refs).all() and np.isfinite(qs).all()
    assert refs.shape[1] == MODEL_INFO[model_name]["dim"]
    np.savez_compressed(
        file, reference=refs, query=qs,
        reference_filenames=np.asarray([r["filename"] for r in references]),
        query_filenames=np.asarray([r["filename"] for r in queries]),
        fingerprint=np.array(signature),
        reference_seconds=np.array(ref_time), query_seconds=np.array(query_time),
    )
    del model, encode_one
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"{model_name}: эмбеддинги сохранены ({file.name})")
    return refs, qs, ref_time, query_time, "measured"


def calc_metrics(truth, predicted, places):
    """Строгий расчёт: support, precision, recall, macro-F1, confusion."""
    confusion = {p: {q: 0 for q in places} for p in places}
    for actual, guess in zip(truth, predicted):
        confusion[actual][guess] += 1
    by_place = []
    for p in places:
        tp = confusion[p][p]
        fp = sum(confusion[other][p] for other in places if other != p)
        fn = sum(confusion[p][other] for other in places if other != p)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        by_place.append({
            "place": p, "support": tp + fn, "precision": round(precision, 6),
            "recall": round(recall, 6), "f1": round(f1, 6),
        })
    accuracy = sum(a == b for a, b in zip(truth, predicted)) / len(truth)
    return accuracy, float(np.mean([r["f1"] for r in by_place])), confusion, by_place


def truth_segments(queries):
    """Непрерывные отрезки прохода с одинаковой топологической меткой."""
    segments = []
    first = 0
    for end in range(1, len(queries) + 1):
        if end < len(queries) and queries[end]["place"] == queries[first]["place"]:
            continue
        segments.append({
            "segment_id": len(segments), "start_index": first, "end_index": end - 1,
            "place": queries[first]["place"], "frames": end - first,
            "start_time": float(queries[first]["time"]),
            "end_time": float(queries[end - 1]["time"]),
        })
        first = end
    return segments


def error_episodes(queries, predicted):
    """Непрерывные ошибки; делим по границе помещения и большим пропускам времени."""
    runs, start = [], None

    def finish(last):
        nonlocal start
        if start is None:
            return
        chunk = list(range(start, last + 1))
        runs.append({
            "episode": len(runs) + 1,
            "start_index": start, "end_index": last,
            "start_time": queries[start]["time"], "end_time": queries[last]["time"],
            "duration_s": round(float(queries[last]["time"]) - float(queries[start]["time"]), 4),
            "frames": len(chunk), "true_place": queries[start]["place"],
            "predicted_places": ",".join(sorted({predicted[i] for i in chunk})),
            "start_frame": queries[start]["filename"],
            "end_frame": queries[last]["filename"],
        })
        start = None

    for i, (q, pred) in enumerate(zip(queries, predicted)):
        is_wrong = q["place"] != pred
        if start is not None and (
            not is_wrong or q["place"] != queries[i - 1]["place"]
            or float(q["time"]) - float(queries[i - 1]["time"]) > EPISODE_GAP_S
        ):
            finish(i - 1)
        if is_wrong and start is None:
            start = i
    finish(len(queries) - 1)
    return runs


def evaluate(model_name, references, queries, ref_vec, query_vec, ref_time, q_time, source, old_query_set):
    folder = OUT / model_name
    places = sorted({r["place"] for r in references})
    truth = [r["place"] for r in queries]
    ref_places = np.asarray([r["place"] for r in references])
    t0 = time.perf_counter()
    scores = query_vec @ ref_vec.T
    search_seconds = time.perf_counter() - t0
    nearest = np.argmax(scores, axis=1)
    predicted = ref_places[nearest].tolist()
    accuracy, macro_f1, confusion, by_place = calc_metrics(truth, predicted, places)

    # Для будущего HMM: одна оценка на помещение = максимум cosine среди его эталонов.
    # Это НЕ апостериорные вероятности — калибровки здесь нет.
    place_scores = np.stack([scores[:, ref_places == p].max(axis=1) for p in places], axis=1)
    sorted_place_scores = np.sort(place_scores, axis=1)
    margins = sorted_place_scores[:, -1] - sorted_place_scores[:, -2]
    top5 = np.argsort(-scores, axis=1)[:, :5]
    top5_correct = np.any(ref_places[top5] == np.asarray(truth)[:, None], axis=1)

    segments = truth_segments(queries)
    transition_indexes = [s["start_index"] for s in segments[1:]]
    transition_times = np.asarray([float(queries[i]["time"]) for i in transition_indexes])
    times = np.asarray([float(q["time"]) for q in queries])
    if len(transition_times):
        near_transition = np.any(abs(times[:, None] - transition_times[None, :]) <= TRANSITION_WINDOW_S, axis=1)
    else:
        near_transition = np.zeros(len(queries), dtype=bool)

    preds, xy_errors = [], []
    for i, (q, j) in enumerate(zip(queries, nearest)):
        ref = references[int(j)]
        xy = math.hypot(float(q["x"]) - float(ref["x"]), float(q["y"]) - float(ref["y"]))
        da = float(q["angle"]) - float(ref["angle"])
        angle = math.degrees(abs(math.atan2(math.sin(da), math.cos(da))))
        xy_errors.append(xy)
        preds.append({
            "index": i, "time": q["time"], "query": q["filename"],
            "true_place": q["place"], "predicted": predicted[i],
            "reference": ref["filename"], "correct": int(q["place"] == predicted[i]),
            "score": round(float(scores[i, j]), 6),
            "margin_top2_places": round(float(margins[i]), 6),
            "correct_place_in_top5": int(top5_correct[i]),
            "xy_error_m": round(xy, 5), "angle_error_deg": round(angle, 3),
            "near_true_transition_2s": int(near_transition[i]),
            "in_previous_80_queries": int(q["filename"] in old_query_set),
            **{f"score_{p}": round(float(place_scores[i, k]), 6)
               for k, p in enumerate(places)},
        })

    errors = error_episodes(queries, predicted)
    spurious = sum(
        predicted[i] != predicted[i - 1] and truth[i] == truth[i - 1]
        and (times[i] - times[i - 1]) <= EPISODE_GAP_S
        for i in range(1, len(queries))
    )
    true_transition_rows = []
    for i in transition_indexes:
        t = float(queries[i]["time"])
        near = [j for j in range(len(queries)) if abs(times[j] - t) <= TRANSITION_WINDOW_S]
        true_transition_rows.append({
            "index": i, "time": t, "from_place": truth[i - 1], "to_place": truth[i],
            "frames_near_2s": len(near),
            "wrong_near_2s": sum(predicted[j] != truth[j] for j in near),
        })

    subset = [r for r in preds if r["in_previous_80_queries"]]
    summary = {
        "model": MODEL_INFO[model_name]["id"],
        "reference_count": len(references), "query_count": len(queries),
        "correct": sum(r["correct"] for r in preds),
        "accuracy": round(accuracy, 6), "macro_f1": round(macro_f1, 6),
        "place_recall_at_5": round(float(np.mean(top5_correct)), 6),
        "recall_at_1m": round(float(np.mean(np.array(xy_errors) <= 1.0)), 6),
        "median_xy_m": round(float(np.median(xy_errors)), 6),
        "p90_xy_m": round(float(np.percentile(xy_errors, 90)), 6),
        "true_transitions": len(transition_indexes),
        "spurious_switches_inside_place": spurious,
        "error_episodes": len(errors),
        "longest_error_episode_frames": max((r["frames"] for r in errors), default=0),
        "accuracy_near_true_transition_2s": round(float(np.mean([r["correct"] for r in preds if r["near_true_transition_2s"]])), 6) if np.any(near_transition) else "",
        "accuracy_away_from_true_transition_2s": round(float(np.mean([r["correct"] for r in preds if not r["near_true_transition_2s"]])), 6) if np.any(~near_transition) else "",
        "old_80_found": len(subset),
        "old_80_correct": sum(r["correct"] for r in subset),
        "old_80_accuracy": round(float(np.mean([r["correct"] for r in subset])), 6) if subset else "",
        "reference_feature_seconds": round(ref_time, 4),
        "query_feature_seconds": round(q_time, 4),
        "search_seconds_all_queries": round(search_seconds, 6),
        "timing_source": source,
    }

    write_csv(folder / "predictions.csv", preds)
    write_csv(folder / "class_metrics.csv", by_place)
    write_csv(folder / "confusion.csv", [{"true_place": p, **confusion[p]} for p in places])
    write_csv(folder / "error_episodes.csv", errors, fields=[
        "episode", "start_index", "end_index", "start_time", "end_time", "duration_s",
        "frames", "true_place", "predicted_places", "start_frame", "end_frame",
    ])
    write_csv(folder / "true_transitions.csv", true_transition_rows, fields=[
        "index", "time", "from_place", "to_place", "frames_near_2s", "wrong_near_2s",
    ])
    per_segment = []
    for seg in segments:
        start, end = seg["start_index"], seg["end_index"] + 1
        per_segment.append({**seg, "correct": sum(predicted[i] == truth[i] for i in range(start, end)),
                            "accuracy": round(float(np.mean([predicted[i] == truth[i] for i in range(start, end)])), 6)})
    write_csv(folder / "segment_metrics.csv", per_segment)
    write_csv(folder / "summary.csv", [summary])
    np.savez_compressed(folder / "place_scores.npz",
        scores=place_scores.astype(np.float32), places=np.asarray(places),
        timestamps=times, query_filenames=np.asarray([q["filename"] for q in queries]),
        true_places=np.asarray(truth))
    (folder / "config.json").write_text(json.dumps({
        "experiment": "EXP-012", "model": MODEL_INFO[model_name],
        "reference_csv": str(REF_CSV.relative_to(ROOT)), "reference_rows": N_REFS,
        "query_csv": str(QUERY_CSV.relative_to(ROOT)),
        "near_true_transition_seconds": TRANSITION_WINDOW_S,
        "preprocessing": MODEL_INFO[model_name]["preprocess"],
        "note": "place_scores are cosine similarities, NOT calibrated probabilities",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{model_name}: Accuracy={accuracy:.2%} ({summary['correct']}/{len(queries)}); "
          f"Macro-F1={macro_f1:.3f}; Recall@1m={summary['recall_at_1m']:.2%}")
    print(f"  Ошибочных эпизодов: {len(errors)}, ложных переключений внутри узла: {spurious}")
    print(f"  Проверка прежних 80: {summary['old_80_correct']}/{summary['old_80_found']}")
    expected_previous = {"dinov2": 69, "eigenplaces": 75, "salad": 73}
    if summary["old_80_found"] == 80 and summary["old_80_correct"] != expected_previous[model_name]:
        print(f"  ВНИМАНИЕ: ранее было {expected_previous[model_name]}/80. "
              "Проверь неизменность preprocessing и эталонов (и численную воспроизводимость).")
    print("  По узлам:", ", ".join(f"{m['place']} {m['recall']:.1%}" for m in by_place))
    return summary


def write_overview(selected):
    """Собираем сравнение только из уже рассчитанных моделей."""
    rows = []
    for model in MODELS:
        file = OUT / model / "summary.csv"
        if file.is_file():
            rows.extend(read_csv(file))
    if rows:
        write_csv(OUT / "comparison.csv", rows)
        print("\nСводное сравнение:", OUT / "comparison.csv")
    if not rows:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.5))
        names = [r["model"].split("_")[0] for r in rows]
        values = [100 * float(r["accuracy"]) for r in rows]
        bars = ax.bar(names, values)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width()/2, b.get_height()+0.5, f"{v:.1f}%", ha="center")
        ax.set_ylim(0, 105)
        ax.set_ylabel("Top-1 Accuracy, %")
        ax.set_title("COLD: 140 Cloudy Reference → full Sunny Query")
        fig.tight_layout()
        fig.savefig(OUT / "accuracy.png", dpi=170)
        plt.close(fig)
        print("График:", OUT / "accuracy.png")

        # Покадровая последовательность: видно ложные переключения и серии ошибок.
        pred_by_model = {"Истина": None}
        for name in MODELS:
            predictions_csv = OUT / name / "predictions.csv"
            if predictions_csv.is_file():
                pred_by_model[name] = read_csv(predictions_csv)
        base = next(v for v in pred_by_model.values() if v is not None)
        timeline_places = sorted(set(r["true_place"] for r in base))
        palette = {p: idx for idx, p in enumerate(timeline_places)}
        labels = ["Истина"] + [n for n in MODELS if n in pred_by_model]
        curves = [[palette[r["true_place"]] for r in base]]
        for name in labels[1:]:
            current = pred_by_model[name]
            if [r["query"] for r in current] != [r["query"] for r in base]:
                raise ValueError("Нельзя построить timeline: разные последовательности Query")
            curves.append([palette[r["predicted"]] for r in current])
        fig, ax = plt.subplots(figsize=(13, 3.6))
        matrix = np.asarray(curves)
        im = ax.imshow(matrix, aspect="auto", interpolation="nearest",
                       cmap="tab10", vmin=-0.5, vmax=9.5)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Индекс кадра в полной Sunny-последовательности")
        ax.set_title("Topological localization: true vs per-frame predictions")
        cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01, ticks=list(palette.values()))
        cb.ax.set_yticklabels(list(palette))
        fig.tight_layout()
        fig.savefig(OUT / "timeline.png", dpi=170)
        plt.close(fig)
        print("График:", OUT / "timeline.png")
    except ImportError:
        print("matplotlib не найден: график пропущен, все CSV сохранены")


def main():
    parser = argparse.ArgumentParser(description="EXP-012: full COLD Sunny for three VPR models")
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--force", action="store_true", help="Пересчитать эмбеддинги, не использовать кэш")
    args = parser.parse_args()

    references = read_csv(REF_CSV)[:N_REFS]
    queries = read_csv(QUERY_CSV)
    if len(references) != N_REFS or not queries:
        raise ValueError("Сначала запусти prepare_exp012_cold.py; нужно 140 эталонов и Sunny Query")
    if {r["place"] for r in references} != {q["place"] for q in queries}:
        raise ValueError("Наборы топологических меток Reference и Query не совпадают")
    if len({r["filename"] for r in queries}) != len(queries):
        raise ValueError("Повторяющиеся Query-файлы")
    if any(float(queries[i]["time"]) > float(queries[i + 1]["time"]) for i in range(len(queries) - 1)):
        raise ValueError("Запросы должны быть отсортированы по времени")
    old_names = {r["filename"] for r in read_csv(OLD_QUERY_CSV)} if OLD_QUERY_CSV.is_file() else set()
    if old_names and not old_names.issubset({q["filename"] for q in queries}):
        raise ValueError("В полном наборе отсутствуют кадры из прежних 80 Query")
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "ground_truth_segments.csv", truth_segments(queries))
    print(f"EXP-012: 140 Cloudy Reference → {len(queries)} Sunny Query; ",
          f"из прежних 80: {len(old_names)}")
    print("Метки:", dict(sorted(Counter(q["place"] for q in queries).items())))
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство:", device)

    to_run = MODELS if args.model == "all" else (args.model,)
    for model_name in to_run:
        print("\n" + "=" * 16 + " " + model_name.upper() + " " + "=" * 16)
        refs, qs, rt, qt, source = compute_or_read_embeddings(
            model_name, references, queries, device, force=args.force,
        )
        evaluate(model_name, references, queries, refs, qs, rt, qt, source, old_names)
        del refs, qs
        gc.collect()
    write_overview(to_run)
    print("\nГотово:", OUT)


if __name__ == "__main__":
    main()
