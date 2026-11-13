"""EXP-013: OpenLORIS-Location office+corridor, RGB VPR без дообучения.

  python scripts/exp013_openloris_vpr.py --model all
  python scripts/exp013_openloris_vpr.py --model eigenplaces
  python scripts/exp013_openloris_vpr.py --inspect

Дескрипторы извлекаются из PNG прямо внутри ZIP; не распаковывать архивы.
Референсы 1 и 2 на место оцениваются на строго одинаковых запросах.
"""

import argparse
import csv
import gc
import hashlib
import io
import json
import os
import time
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/openloris_location_exp013'
OUT = ROOT / 'results/exp013_openloris_location'
MODELS = ('dinov2', 'eigenplaces', 'salad')
MODEL_DETAILS = {
    'dinov2': {'id': 'DINOv2_ViTS14_CLS_384', 'dim': 384,
               'preprocess': 'Resize(518,518), ToTensor, ImageNetNorm'},
    'eigenplaces': {'id': 'EigenPlaces_ResNet18_512', 'dim': 512,
                    'preprocess': 'RGB cap-long-edge-960 preserving aspect ratio, ToTensor, ImageNetNorm'},
    'salad': {'id': 'SALAD_DINOv2_ViTB14_8448', 'dim': 8448,
              'preprocess': 'Resize(322,322), ToTensor, ImageNetNorm'},
}
VERSION = 'exp013-openloris-zip-v1'


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def check_rows(ref1, ref2, query):
    if not ref1 or not query or not ref2:
        raise ValueError('CSV пустой. Запусти prepare_exp013_openloris.py')
    ids1, ids2, idsq = map(lambda rows: [r['image_id'] for r in rows], (ref1, ref2, query))
    if len(set(ids1)) != len(ids1) or len(set(ids2)) != len(ids2) or len(set(idsq)) != len(idsq):
        raise ValueError('Повторяющиеся image_id')
    if not set(ids1).issubset(ids2) or set(ids2) & set(idsq):
        raise ValueError('Ошибочное пересечение Reference и Query')
    labels = {r['place'] for r in ref1}
    if labels != {r['place'] for r in ref2} or labels != {r['place'] for r in query}:
        raise ValueError('Не совпадают классы Reference/Query')
    counts1 = Counter(r['place'] for r in ref1)
    counts2 = Counter(r['place'] for r in ref2)
    if any(counts1[p] != 1 or counts2[p] != 2 for p in labels):
        raise ValueError('Неправильное число эталонов на место')
    for row in ref1 + ref2 + query:
        if row['member'].split('/')[0] != row['scene'] or row['place'] != '/'.join(row['member'].split('/')[:2]):
            raise ValueError(f'Несовместимые метки: {row}')
    return sorted(labels)


def fingerprint(rows, model):
    digest = hashlib.sha256()
    digest.update((VERSION + '|' + model + '|' + MODEL_DETAILS[model]['preprocess']).encode())
    for row in rows:
        archive = ROOT / row['archive']
        stat = archive.stat()
        digest.update(('|'.join((row['image_id'], row['place'], row['crc32'], row['bytes'],
                                 str(stat.st_size), str(stat.st_mtime_ns))) + '\n').encode())
    return digest.hexdigest()


def load_model(name, device):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    if name == 'dinov2':
        preprocessing = transforms.Compose([transforms.Resize((518, 518)), transforms.ToTensor(), norm])
        network = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', trust_repo=True)

        def forward(tensor):
            return network.forward_features(tensor)['x_norm_clstoken']

    elif name == 'eigenplaces':
        preprocessing = transforms.Compose([transforms.ToTensor(), norm])
        network = torch.hub.load('gmberton/eigenplaces', 'get_trained_model',
                                 backbone='ResNet18', fc_output_dim=512, trust_repo=True)

        def forward(tensor):
            return network(tensor)

    elif name == 'salad':
        preprocessing = transforms.Compose([transforms.Resize((322, 322)), transforms.ToTensor(), norm])
        network = torch.hub.load('serizba/salad', 'dinov2_salad', trust_repo=True)

        def forward(tensor):
            return network(tensor)

    else:
        raise ValueError(name)

    network = network.to(device).eval()

    @torch.inference_mode()
    def encode(photo):
        photo = photo.convert('RGB')
        # В OpenLORIS встречаются фотографии со смартфонов: без ограничения
        # размера EigenPlaces может не поместиться в 8 ГБ VRAM.
        # Для 640x480 из COLD эта ветка ничего не меняет.
        if name == 'eigenplaces' and max(photo.size) > 960:
            photo.thumbnail((960, 960), resample=Image.Resampling.BILINEAR)
        tensor = preprocessing(photo).unsqueeze(0).to(device)
        vector = F.normalize(forward(tensor).float(), dim=1)[0]
        return vector.cpu().numpy()

    return network, encode


def get_embeddings(name, rows, device, force=False):
    import torch
    from PIL import Image

    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    cache_path = folder / 'embeddings.npz'
    expected_id = [r['image_id'] for r in rows]
    signature = fingerprint(rows, name)
    if cache_path.is_file() and not force:
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                if (str(data['fingerprint'].item()) == signature
                        and data['vectors'].shape == (len(rows), MODEL_DETAILS[name]['dim'])
                        and list(data['image_id']) == expected_id):
                    print(f'{name}: используем проверенный кэш эмбеддингов')
                    return data['vectors'].copy(), float(data['seconds']), 'cache'
        except (OSError, KeyError, ValueError):
            pass
        print(f'{name}: кэш не соответствует входным данным, пересчитываем')

    model, embed = load_model(name, device)
    print(f'{name}: модель загружена ({device})')
    archives = sorted(set(r['archive'] for r in rows))
    vectors = []
    if device == 'cuda':
        torch.cuda.synchronize()
    begin = time.perf_counter()
    try:
        with ExitStack() as stack:
            handles = {arc: stack.enter_context(zipfile.ZipFile(ROOT / arc)) for arc in archives}
            for i, row in enumerate(rows, 1):
                # BytesIO полностью читает только один PNG, не извлекая весь ZIP на диск.
                with handles[row['archive']].open(row['member']) as image_stream:
                    raw = image_stream.read()
                with Image.open(io.BytesIO(raw)) as photo:
                    vector = embed(photo)
                vectors.append(vector)
                if i % 50 == 0 or i == len(rows):
                    print(f'{name}: {i}/{len(rows)}')
    finally:
        if device == 'cuda':
            torch.cuda.synchronize()
    seconds = time.perf_counter() - begin
    matrix = np.stack(vectors).astype(np.float32)
    if matrix.shape != (len(rows), MODEL_DETAILS[name]['dim']) or not np.isfinite(matrix).all():
        raise ValueError(f'Размер или содержимое эмбеддингов неверны: {matrix.shape}')
    # ВАЖНО: указываем путь к NPZ, а не уже закрытый поток из ZIP.
    np.savez_compressed(cache_path, vectors=matrix, image_id=np.asarray(expected_id),
                        fingerprint=np.array(signature), seconds=np.array(seconds))
    del model, embed
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    print(f'{name}: эмбеддинги сохранены за {seconds:.2f} с')
    return matrix, seconds, 'new'


def evaluate(name, gallery, queries, vectors, index, budget, extraction_s, cache_status):
    folder = OUT / name / f'ref{budget}'
    folder.mkdir(parents=True, exist_ok=True)
    places = sorted({r['place'] for r in gallery})
    row_ids = [index[r['image_id']] for r in gallery]
    query_ids = [index[r['image_id']] for r in queries]
    refs = vectors[row_ids]
    qs = vectors[query_ids]

    begin = time.perf_counter()
    sim = qs @ refs.T
    search_s = time.perf_counter() - begin
    ref_labels = [r['place'] for r in gallery]
    # Максимум cosine по каждому месту, без softmax: это НЕ вероятности.
    columns = [np.flatnonzero(np.asarray(ref_labels) == place) for place in places]
    place_scores = np.column_stack([sim[:, col].max(axis=1) for col in columns])
    best_ref_ids = np.argmax(sim, axis=1)
    best_place_ids = np.argmax(place_scores, axis=1)
    truth = [q['place'] for q in queries]
    pred = [places[i] for i in best_place_ids]
    correct = sum(t == p for t, p in zip(truth, pred))

    predictions = []
    for i, (q, t, p) in enumerate(zip(queries, truth, pred)):
        ranking = np.argsort(-place_scores[i], kind='stable')
        top5_places = [places[j] for j in ranking[:5]]
        best_ref = gallery[int(best_ref_ids[i])]
        ranked = np.sort(place_scores[i])[::-1]
        predictions.append({
            'image_id': q['image_id'], 'scene': q['scene'],
            'true_place': t, 'predicted_place': p, 'correct': int(t == p),
            'best_reference': best_ref['image_id'],
            'cosine': round(float(sim[i, best_ref_ids[i]]), 6),
            'place_margin': round(float(ranked[0] - ranked[1]), 6),
            'place_recall_at_5': int(t in top5_places),
            'top5_places': '|'.join(top5_places),
        })
    write_csv(folder / 'predictions.csv', predictions, list(predictions[0]))

    confusion = {p: Counter() for p in places}
    for t, p in zip(truth, pred):
        confusion[t][p] += 1
    write_csv(folder / 'confusion.csv',
              [{'true_place': p, **{other: confusion[p][other] for other in places}} for p in places],
              ['true_place', *places])

    by_place = []
    for p in places:
        tp = confusion[p][p]
        fp = sum(confusion[q][p] for q in places if q != p)
        fn = sum(confusion[p][q] for q in places if q != p)
        prec = tp / (tp+fp) if tp+fp else 0.0
        rec = tp / (tp+fn) if tp+fn else 0.0
        f1 = 2*prec*rec / (prec+rec) if prec+rec else 0.0
        by_place.append({'place': p, 'scene': p.split('/')[0], 'support': tp+fn,
                         'precision': round(prec, 6), 'recall': round(rec, 6),
                         'f1': round(f1, 6)})
    write_csv(folder / 'class_metrics.csv', by_place, list(by_place[0]))
    macro_f1 = float(np.mean([r['f1'] for r in by_place]))

    by_scene = []
    for scene in sorted({r['scene'] for r in queries}):
        subset = [r for r in predictions if r['scene'] == scene]
        by_scene.append({'scene': scene, 'query': len(subset),
                         'correct': sum(r['correct'] for r in subset),
                         'accuracy': round(sum(r['correct'] for r in subset)/len(subset), 6),
                         'macro_f1': round(float(np.mean([r['f1'] for r in by_place if r['scene'] == scene])), 6)})
    write_csv(folder / 'scene_metrics.csv', by_scene, list(by_scene[0]))

    np.savez_compressed(folder / 'place_scores.npz', scores=place_scores.astype(np.float32),
                        query_ids=np.asarray([q['image_id'] for q in queries]),
                        places=np.asarray(places))
    summary = {
        'model': name, 'reference_per_place': budget, 'places': len(places),
        'references': len(gallery), 'query': len(queries), 'correct': correct,
        'accuracy': round(correct / len(queries), 6),
        'macro_f1': round(macro_f1, 6),
        'place_recall_at_5': round(float(np.mean([r['place_recall_at_5'] for r in predictions])), 6),
        'feature_seconds_all_unique': round(extraction_s, 4), 'embedding_source': cache_status,
        'search_seconds_all_queries': round(search_s, 6),
    }
    write_csv(folder / 'summary.csv', [summary], list(summary))
    print(f'  {budget} ref/место: Accuracy {summary["accuracy"]*100:.2f}% '
          f'({correct}/{len(queries)}), Macro-F1={macro_f1:.3f}, '
          f'Place Recall@5={summary["place_recall_at_5"]*100:.2f}%')
    print('   ', ' | '.join(f'{r["scene"]}: {r["accuracy"]*100:.1f}%' for r in by_scene))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('all', *MODELS), default='all')
    parser.add_argument('--force', action='store_true', help='Пересчитать признаки заново')
    parser.add_argument('--inspect', action='store_true', help='Проверка CSV, без нейросети')
    args = parser.parse_args()
    for file in ('reference_1.csv', 'reference_2.csv', 'query.csv'):
        if not (DATA / file).is_file():
            raise SystemExit(f'Сначала запусти prepare_exp013_openloris.py: {file} не найден')
    r1 = read_csv(DATA / 'reference_1.csv')
    r2 = read_csv(DATA / 'reference_2.csv')
    qs = read_csv(DATA / 'query.csv')
    places = check_rows(r1, r2, qs)
    # Уникальные изображения, которые понадобятся для обоих размеров базы.
    all_rows = {r['image_id']: r for r in r2 + qs}
    images = [all_rows[key] for key in sorted(all_rows)]
    index = {r['image_id']: i for i, r in enumerate(images)}
    print(f'OpenLORIS office+corridor: {len(places)} мест, {len(qs)} запросов; '
          f'{len(r1)}/{len(r2)} эталонов')
    print(f'Всего уникальных фотографий для расчёта: {len(images)}')
    if args.inspect:
        print('Данные согласованы. Извлечение признаков не запускалось.')
        return
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Устройство:', device)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for model in (MODELS if args.model == 'all' else (args.model,)):
        print(f'\n================ {model.upper()} ================')
        vectors, seconds, status = get_embeddings(model, images, device, args.force)
        for budget, ref in ((1, r1), (2, r2)):
            summary.append(evaluate(model, ref, qs, vectors, index, budget, seconds, status))
        del vectors
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
    # Если запускали модель отдельно, аккуратно объединяем с ранее сохранёнными summary.
    for model in MODELS:
        if model in {row['model'] for row in summary}:
            continue
        for budget in (1, 2):
            file = OUT / model / f'ref{budget}' / 'summary.csv'
            if file.is_file():
                summary.extend(read_csv(file))
    summary.sort(key=lambda row: (row['model'], int(row['reference_per_place'])))
    write_csv(OUT / 'comparison.csv', summary, list(summary[0]))
    print('\nСравнение:', OUT / 'comparison.csv')
    print('Для каждого метода: predictions, confusion, class_metrics, scene_metrics, place_scores')
    print('Готово:', OUT)


if __name__ == '__main__':
    main()
