"""EXP-014: облегчённый AnyLoc-style (DINOv2 ViT-S/14 Value + VLAD-8).

Используется официальный модуль AnyLoc/demo/utilities.py, загружаемый отдельно.
Кластерные центры VLAD обучаются ТОЛЬКО по Reference-1 (29 кадров).
Для Reference-1 и Reference-2 используется одинаковый словарь и Query.

Запуск из корня проекта:
    python scripts/exp014_anyloc_openloris.py --inspect
    python scripts/exp014_anyloc_openloris.py
"""

import argparse
import csv
import gc
import hashlib
import io
import json
import sys
import time
import zipfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/openloris_location_exp013"
OUT = ROOT / "results/exp014_anyloc_openloris"
OFFICIAL_UTILS = ROOT / "third_party/anyloc"
MODEL_ID = "anyloc_style_dinov2_vits14_l11_value_vlad8"
CONFIG = {
    "model": MODEL_ID,
    "backbone": "dinov2_vits14",
    "descriptor_layer": 11,
    "facet": "value",
    "num_clusters": 8,
    "input_size": [322, 322],
    "patch_count": 529,
    "patch_dim": 384,
    "descriptor_dim": 3072,
    "vocabulary_fit": "Only Reference-1 (29 photos), shared by ref1/ref2",
    "note": "Adaptation of AnyLoc components, NOT original pretrained ViT-G/14 indoor AnyLoc",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dataset_signature(rows):
    hash_obj = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode())
    module_path = OFFICIAL_UTILS / "utilities.py"
    if module_path.is_file():
        hash_obj.update(hashlib.sha256(module_path.read_bytes()).digest())
    for row in rows:
        archive_path = ROOT / row["archive"]
        stat = archive_path.stat()
        record = (
            row["image_id"], row["crc32"], row["bytes"],
            stat.st_size, stat.st_mtime_ns,
        )
        hash_obj.update(repr(record).encode())
    return hash_obj.hexdigest()


def patch_features(rows, device, force=False):
    """Один раз получаем патчи всех 561 фото. Кэшируем float16 на диске."""
    import torch
    from PIL import Image
    from torchvision import transforms

    cache = OUT / "patch_features.npz"
    ids = [r["image_id"] for r in rows]
    stamp = dataset_signature(rows)
    if cache.is_file() and not force:
        try:
            with np.load(cache, allow_pickle=False) as result:
                if (str(result["stamp"].item()) == stamp
                        and result["patches"].shape == (len(rows), 529, 384)
                        and list(result["image_ids"]) == ids):
                    print("AnyLoc: берём кэш patch-признаков")
                    return result["patches"].astype(np.float32), 0.0, "cache"
        except (OSError, ValueError, KeyError):
            print("AnyLoc: прежний кэш не читается, пересчитываем")

    if not (OFFICIAL_UTILS / "utilities.py").is_file():
        raise SystemExit(
            "Нет официального модуля AnyLoc: third_party/anyloc/utilities.py. "
            "См. README_EXP014.md"
        )
    sys.path.insert(0, str(OFFICIAL_UTILS))
    from utilities import DinoV2ExtractFeatures  # noqa: E402 (официальная реализация)

    extractor = DinoV2ExtractFeatures(
        "dinov2_vits14", 11, facet="value", use_cls=False,
        norm_descs=True, device=device,
    )
    preprocess = transforms.Compose([
        transforms.Resize((322, 322)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    all_patches = []
    archives = sorted({r["archive"] for r in rows})
    start = time.perf_counter()
    with ExitStack() as stack:
        opened = {name: stack.enter_context(zipfile.ZipFile(ROOT / name))
                  for name in archives}
        for i, row in enumerate(rows, 1):
            with opened[row["archive"]].open(row["member"]) as image_stream:
                raw = image_stream.read()
            with Image.open(io.BytesIO(raw)) as im:
                x = preprocess(im.convert("RGB")).unsqueeze(0).to(device)
            with torch.inference_mode():
                patch = extractor(x)[0].cpu().numpy().astype(np.float16)
            if patch.shape != (529, 384):
                raise ValueError(f"Unexpected patch feature shape: {patch.shape}")
            all_patches.append(patch)
            if i % 50 == 0 or i == len(rows):
                print(f"AnyLoc patches: {i}/{len(rows)}")
    if device == "cuda":
        torch.cuda.synchronize()
    array = np.stack(all_patches)
    if not np.isfinite(array).all():
        raise ValueError("Некорректные патч-признаки")
    # Важно: эта запись должна успешно завершиться, прежде чем запускать VLAD.
    np.savez_compressed(cache, patches=array, image_ids=np.asarray(ids),
                        stamp=np.array(stamp))
    elapsed = time.perf_counter() - start
    print(f"Патчи сохранены: {cache}, {elapsed:.1f} с")
    del extractor
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return array.astype(np.float32), elapsed, "new"


def build_vlad(patches, rows, ref1):
    """Кластеры создаются из ПЕРВЫХ 29 эталонов, Query не участвуют."""
    import torch
    sys.path.insert(0, str(OFFICIAL_UTILS))
    from utilities import VLAD  # noqa: E402

    torch.manual_seed(42)
    np.random.seed(42)
    ids = {r["image_id"]: i for i, r in enumerate(rows)}
    ref_indices = [ids[r["image_id"]] for r in ref1]
    reference_patches = torch.from_numpy(patches[ref_indices].reshape(-1, 384))
    vlad = VLAD(num_clusters=8, desc_dim=384, cache_dir=None,
                dist_mode="cosine", vlad_mode="hard")
    print(f"Обучаем VLAD-8 только на {len(ref1)} эталонах "+
          f"({len(reference_patches)} патчей)")
    vlad.fit(reference_patches)
    centers = vlad.c_centers.detach().cpu().numpy().astype(np.float32)
    np.save(OUT / "centers_ref1.npy", centers)
    all_vectors = []
    start = time.perf_counter()
    for i, patch in enumerate(patches, 1):
        vec = vlad.generate(torch.from_numpy(patch)).cpu().numpy().astype(np.float32)
        all_vectors.append(vec)
        if i % 50 == 0 or i == len(patches):
            print(f"AnyLoc VLAD: {i}/{len(patches)}")
    matrix = np.stack(all_vectors)
    if matrix.shape != (len(rows), 3072) or not np.isfinite(matrix).all():
        raise ValueError(f"Неправильные размеры VLAD: {matrix.shape}")
    vlad_seconds = time.perf_counter() - start
    print(f"VLAD готов за {vlad_seconds:.1f} с")
    return matrix, vlad_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--force", action="store_true", help="Пересчитать DINOv2 patch-признаки")
    args = parser.parse_args()
    # Используем проверенный протокол EXP-013, не дублируем метрики вручную.
    import exp013_openloris_vpr as baseline
    r1 = read_csv(DATA / "reference_1.csv")
    r2 = read_csv(DATA / "reference_2.csv")
    qs = read_csv(DATA / "query.csv")
    places = baseline.check_rows(r1, r2, qs)
    row_index = {r["image_id"]: r for r in r2 + qs}
    rows = [row_index[k] for k in sorted(row_index)]
    assert len(r1) == 29 and len(r2) == 58 and len(qs) == 503
    print(f"AnyLoc-style: {len(places)} мест; 29/58 эталонов; {len(qs)} запросов")
    print("ВНИМАНИЕ: это облегчённая адаптация, не официальная ViT-G/14 модель")
    if args.inspect:
        print("Разделение проверено. Эмбеддинги не вычислялись")
        return
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(CONFIG, indent=2, ensure_ascii=False), encoding="utf-8")
    patch_array, feature_seconds, cache_status = patch_features(rows, device, args.force)
    vectors, vlad_seconds = build_vlad(patch_array, rows, r1)
    idx = {r["image_id"]: i for i, r in enumerate(rows)}
    np.savez_compressed(OUT / "embeddings.npz", vectors=vectors,
                        image_ids=np.asarray([r["image_id"] for r in rows]))
    # Для сравнительных метрик используем ТОТ ЖЕ код, что у EXP-013.
    # Временно переключаем только каталог артефактов.
    baseline.OUT = OUT
    results = []
    for budget, reference in ((1, r1), (2, r2)):
        result = baseline.evaluate(MODEL_ID, reference, qs, vectors, idx,
                                   budget, extraction_s=feature_seconds + vlad_seconds,
                                   cache_status=cache_status)
        results.append(result)
    write_csv(OUT / "comparison.csv", results)
    print("Результаты:", OUT / "comparison.csv")


if __name__ == "__main__":
    main()
