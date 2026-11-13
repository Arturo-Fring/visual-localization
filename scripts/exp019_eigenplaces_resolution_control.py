"""EXP-019: отделяем потерю деталей от изменения входного размера EigenPlaces.

Читаем оригинальные данные и эмбеддинги EXP-018; обучать модель не нужно.
Query: downscale до N пикселей по длинной стороне -> upscale до *штатного
clean-размера EigenPlaces* -> обычный ToTensor/Normalize/ResNet18.
Reference и разбиения не меняем. Рассчитываем OpenLORIS ref1/ref2 и COLD.

python scripts/exp019_eigenplaces_resolution_control.py --inspect
python scripts/exp019_eigenplaces_resolution_control.py --dataset all --sizes 160
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

# Используем только уже созданный и проверенный модуль из EXP-018.
import exp018_image_robustness as previous

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'exp019_eigenplaces_resolution_control'
MODEL = 'eigenplaces'
VERSION = 'exp019-v1-down-up-to-effective-clean-input'


def clean_input_size(image):
    """Ровно размеры перед transforms.ToTensor в EXP-018 для EigenPlaces."""
    from PIL import Image
    original = image.copy()
    if max(original.size) > 960:
        original.thumbnail((960, 960), Image.Resampling.BILINEAR)
    return original.size


def down_up(image, target: int):
    """Снижаем детализацию, но возвращаем эффективную геометрию clean входа."""
    from PIL import Image
    image = image.convert('RGB')
    if min(image.size) <= 0:
        raise ValueError('Изображение без пикселей')
    # Для честного сравнения с EXP-018 уменьшаем непосредственно исходный RGB.
    factor = min(1.0, target / max(image.size))
    reduced_size = tuple(max(1, round(axis * factor)) for axis in image.size)
    low = image.resize(reduced_size, Image.Resampling.BICUBIC)
    return low.resize(clean_input_size(image), Image.Resampling.BICUBIC)


def signatures(dataset: str, target: int, queries: list[dict]):
    payload = json.dumps({'version': VERSION, 'dataset': dataset, 'target': target,
                          'data': previous.file_signature(dataset, queries)}, sort_keys=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def load_vectors(path: Path, ids: list[str], signature: str):
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            m = z['vectors']
            if (str(z['signature'].item()) == signature and
                    list(z['image_id']) == ids and m.shape == (len(ids), 512)
                    and np.isfinite(m).all()):
                return m.astype(np.float32)
    except (OSError, KeyError, ValueError):
        pass
    return None


def compute(dataset: str, query: list[dict], target: int, embed):
    vectors = []
    with previous.Reader(dataset, query) as images:
        for i, row in enumerate(query, 1):
            image = images.open(row)
            vectors.append(embed(down_up(image, target)))
            if i % 100 == 0 or i == len(query):
                print(f'  {dataset} / down_up_{target}: {i}/{len(query)}')
    return np.stack(vectors).astype(np.float32)


def baseline_check(dataset, groups, queries, ref_vec, clean_vec):
    last = list(groups.values())[-1]
    labels = [previous.row_id(r, dataset) for r in last]
    index = {name: i for i, name in enumerate(labels)}
    for key, refs in groups.items():
        vec = ref_vec[[index[previous.row_id(r, dataset)] for r in refs]]
        result, *_ = previous.metrics(refs, queries, vec, clean_vec, dataset)
        expected = previous.EXPECTED_CLEAN[(dataset, MODEL, key)]
        if result['correct'] != expected:
            raise RuntimeError(f'{dataset}/{key}: неверный baseline {result["correct"]} != {expected}')
    return index


def evaluate(dataset: str, target: int, groups, queries, refs_all, reference_vec, query_vec, ref_index):
    path = OUT / dataset / f'down_up_{target}'
    results = []
    for key, refs in groups.items():
        rv = reference_vec[[ref_index[previous.row_id(r, dataset)] for r in refs]]
        result, pred, _, _, places, scores = previous.metrics(refs, queries, rv, query_vec, dataset)
        group = path / key
        group.mkdir(parents=True, exist_ok=True)
        previous.save_csv(group / 'predictions.csv', pred)
        np.savez_compressed(group / 'place_scores.npz', scores=scores, places=np.asarray(places),
                            query_ids=np.asarray([previous.row_id(r, dataset) for r in queries]))
        clean_correct = previous.EXPECTED_CLEAN[(dataset, MODEL, key)]
        native_path = previous.OUT / dataset / MODEL / key / f'resolution_{target}' / 'summary.csv'
        native_correct = None
        if native_path.exists():
            native_correct = int(previous.rows_csv(native_path)[0]['correct'])
        row = {'dataset': dataset, 'model': MODEL, 'reference': key,
               'condition': f'down_up_{target}', 'query_count': len(queries),
               'clean_correct': clean_correct, 'native_down_correct': native_correct,
               'down_up_correct': result['correct'],
               'clean_accuracy': round(clean_correct / len(queries), 6),
               'native_down_accuracy': round(native_correct / len(queries), 6) if native_correct is not None else '',
               'down_up_accuracy': round(result['accuracy'], 6),
               'macro_f1': round(result['macro_f1'], 6),
               'delta_vs_clean_pp': round(100*(result['accuracy']-clean_correct/len(queries)), 3)}
        previous.save_csv(group / 'summary.csv', [row])
        results.append(row)
        print(f'  {dataset}/{key}: clean={clean_correct}/{len(queries)} '
              f'native-down={native_correct} upscaled={result["correct"]} '
              f'({100*result["accuracy"]:.2f}%)')
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=('all', 'cold', 'openloris'), default='all')
    ap.add_argument('--sizes', default='160', help='160 или 160,320')
    ap.add_argument('--inspect', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    targets = [int(s.strip()) for s in args.sizes.split(',')]
    if not targets or any(t <= 32 for t in targets):
        ap.error('--sizes: положительные значения >32')
    ds_names = ['cold', 'openloris'] if args.dataset == 'all' else [args.dataset]
    if args.inspect:
        for d in ds_names:
            groups, qs = previous.dataset(d)
            print(f'{d}: {len(qs)} Query, Reference {[len(r) for r in groups.values()]}')
        print('Контрольные исходные эмбеддинги EXP-012/013 читаются при запуске; веса не загружались.')
        return
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net, embed = None, None
    all_rows = []
    for d in ds_names:
        groups, qs = previous.dataset(d)
        refs_all = list(groups.values())[-1]
        old = previous.past_clean_cache(d, MODEL, refs_all, qs)
        if old is None:
            raise FileNotFoundError(f'Нужны исходные эмбеддинги EigenPlaces EXP-012/013 для {d}')
        ref_vec, clean_vec, source = old
        ids = [previous.row_id(q, d) for q in qs]
        idx = baseline_check(d, groups, qs, ref_vec, clean_vec)
        print(f'{d}: подтверждён baseline из {source}')
        for target in targets:
            p = OUT / d / f'query_down_up_{target}.npz'
            sig = signatures(d, target, qs)
            vectors = None if args.force else load_vectors(p, ids, sig)
            if vectors is None:
                if embed is None:
                    print('Загружаем EigenPlaces для контрольного инференса')
                    net, embed = previous.load_model(MODEL, device)
                vectors = compute(d, qs, target, embed)
                previous.save_matrix(p, vectors, ids, sig)
            else:
                print(f'{d} down_up_{target}: эмбеддинги из кэша')
            all_rows.extend(evaluate(d, target, groups, qs, refs_all, ref_vec, vectors, idx))
    OUT.mkdir(parents=True, exist_ok=True)
    previous.save_csv(OUT / 'summary.csv', all_rows)
    print(f'\nГотово: {OUT / "summary.csv"}')


if __name__ == '__main__':
    main()
