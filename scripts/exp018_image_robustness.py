"""EXP-018: влияние деградации RGB-кадров на топологическую VPR-локализацию.

Не изменяем Reference; воздействуем только на Query.
Датасеты и split — строго EXP-012/013/017. Не обучаем модели.

python scripts/exp018_image_robustness.py --inspect
python scripts/exp018_image_robustness.py --dataset cold --models eigenplaces --profile quick
python scripts/exp018_image_robustness.py --dataset all --models all --profile quick
python scripts/exp018_image_robustness.py --dataset openloris --models salad,megaloc --profile extended

Повторные запуски переиспользуют проверенные эмбеддинги.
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
OUT = ROOT / 'results/exp018_image_robustness'
COLD_DIR = ROOT / 'data/processed'
LORIS_DIR = COLD_DIR / 'openloris_location_exp013'
# Держим matplotlib-кэш внутри проекта: ~/.config/matplotlib у пользователя недоступен для записи.
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)
VERSION = 'exp018-v1-sensor-query-only-original-model-preproc'
MODEL_DIM = {'eigenplaces': 512, 'salad': 8448, 'megaloc': 8448}
MODEL_IDS = {
    'eigenplaces': 'gmberton/eigenplaces:ResNet18_512',
    'salad': 'serizba/salad:dinov2_salad',
    'megaloc': 'gmberton/MegaLoc:get_trained_model',
}
# Названия ключей постоянные: используются в кэше и сводных таблицах.
CONDITIONS = {
    'clean':          {'type': 'clean'},
    'resolution_320': {'type': 'resolution', 'long_side': 320},
    'resolution_160': {'type': 'resolution', 'long_side': 160},
    'jpeg_q30':       {'type': 'jpeg', 'quality': 30},
    'motion_blur_11': {'type': 'motion_blur', 'kernel_at_640': 11},
    'dark_050':       {'type': 'brightness', 'factor': 0.50},
    'bright_150':     {'type': 'brightness', 'factor': 1.50},
    'resolution_80':  {'type': 'resolution', 'long_side': 80},
    'jpeg_q10':       {'type': 'jpeg', 'quality': 10},
    'motion_blur_21': {'type': 'motion_blur', 'kernel_at_640': 21},
    'dark_025':       {'type': 'brightness', 'factor': 0.25},
}
QUICK = list(CONDITIONS)[:7]
EXTENDED = list(CONDITIONS)
# Контрольные результаты из реальных EXP-012, 013, 017, НЕ ожидаемые результаты деградации.
EXPECTED_CLEAN = {
    ('cold', 'eigenplaces', 'ref140'): 702,
    ('cold', 'salad', 'ref140'): 683,
    ('cold', 'megaloc', 'ref140'): 674,
    ('openloris', 'eigenplaces', 'ref1'): 410,
    ('openloris', 'eigenplaces', 'ref2'): 386,
    ('openloris', 'salad', 'ref1'): 425,
    ('openloris', 'salad', 'ref2'): 471,
    ('openloris', 'megaloc', 'ref1'): 443,
    ('openloris', 'megaloc', 'ref2'): 464,
}


def rows_csv(path: Path) -> list[dict]:
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path: Path, rows: list[dict], names: list[str] | None = None) -> None:
    if not rows and names is None:
        raise ValueError(f'Пустая таблица без заголовков: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = names or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def dataset(name: str):
    if name == 'cold':
        refs = rows_csv(COLD_DIR / 'cold_cloudy_exp009/reference.csv')[:140]
        query = rows_csv(COLD_DIR / 'cold_sunny_full/query.csv')
        if (len(refs), len(query)) != (140, 753):
            raise ValueError('COLD: нужны ровно 140 Cloudy и 753 Sunny')
        if len({r['filename'] for r in refs}) != 140 or len({q['filename'] for q in query}) != 753:
            raise ValueError('COLD: повторные ID')
        if any(float(query[i]['time']) > float(query[i + 1]['time']) for i in range(752)):
            raise ValueError('COLD: нарушен хронологический порядок')
        return {'ref140': refs}, query
    if name == 'openloris':
        ref1 = rows_csv(LORIS_DIR / 'reference_1.csv')
        ref2 = rows_csv(LORIS_DIR / 'reference_2.csv')
        query = rows_csv(LORIS_DIR / 'query.csv')
        if (len(ref1), len(ref2), len(query)) != (29, 58, 503):
            raise ValueError('OpenLORIS: нужны 29/58 Reference и 503 Query')
        if not {r['image_id'] for r in ref1}.issubset({r['image_id'] for r in ref2}):
            raise ValueError('OpenLORIS: эталонные базы должны быть вложенными')
        if {r['image_id'] for r in ref2} & {q['image_id'] for q in query}:
            raise ValueError('OpenLORIS: пересечение Reference и Query')
        if len({r['image_id'] for r in ref2}) != 58 or len({q['image_id'] for q in query}) != 503:
            raise ValueError('OpenLORIS: повторные ID')
        if any(Counter(r['place'] for r in ref2)[p] != 2 for p in {r['place'] for r in ref1}):
            raise ValueError('OpenLORIS: ожидаются 2 эталона для каждого места')
        return {'ref1': ref1, 'ref2': ref2}, query
    raise ValueError(name)


def row_id(row: dict, name: str) -> str:
    return row['filename'] if name == 'cold' else row['image_id']


def unique_rows(name: str, groups: list[list[dict]]) -> list[dict]:
    items = {}
    for group in groups:
        for row in group:
            items.setdefault(row_id(row, name), row)
    return list(items.values())


def file_signature(name: str, rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in rows:
        if name == 'cold':
            p = ROOT / r['path']
            s = p.stat()
            parts = [row_id(r, name), r['path'], r['place'], s.st_size, s.st_mtime_ns]
        else:
            p = ROOT / r['archive']
            s = p.stat()
            parts = [row_id(r, name), r['archive'], r['member'], r['place'], r.get('crc32', ''),
                     r.get('bytes', ''), s.st_size, s.st_mtime_ns]
        h.update(('|'.join(map(str, parts)) + '\n').encode('utf-8'))
    return h.hexdigest()


def cache_signature(name: str, model: str, condition: str, rows: list[dict]) -> str:
    params = json.dumps(CONDITIONS[condition], sort_keys=True)
    return hashlib.sha256(f'{VERSION}|{name}|{MODEL_IDS[model]}|{params}|{file_signature(name, rows)}'.encode()).hexdigest()


def cached_matrix(path: Path, ids: list[str], sig: str, dim: int) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            mat = z['vectors']
            if (str(z['signature'].item()) == sig and list(z['image_id']) == ids and
                    mat.shape == (len(ids), dim) and np.isfinite(mat).all()):
                return mat.astype(np.float32, copy=True)
    except (KeyError, ValueError, OSError, zipfile.BadZipFile):
        pass
    return None


def save_matrix(path: Path, matrix: np.ndarray, ids: list[str], sig: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, vectors=matrix.astype(np.float32),
                            image_id=np.asarray(ids), signature=np.array(sig))
    os.replace(tmp, path)


def past_clean_cache(name: str, model: str, ref_rows: list[dict], qs: list[dict]):
    """Читаем валидные ID/размерности из старых результатов. Если нет — вычислим заново."""
    refs_ids = [row_id(r, name) for r in ref_rows]
    query_ids = [row_id(q, name) for q in qs]
    dim = MODEL_DIM[model]
    try:
        if name == 'cold' and model in ('eigenplaces', 'salad'):
            path = ROOT / f'results/exp012_cold_full/{model}/embeddings.npz'
            with np.load(path, allow_pickle=False) as z:
                if (list(z['reference_filenames']) == refs_ids and
                    list(z['query_filenames']) == query_ids and
                    z['reference'].shape == (len(ref_rows), dim) and
                    z['query'].shape == (len(qs), dim)):
                    return z['reference'].copy(), z['query'].copy(), str(path)
        elif name == 'openloris' and model in ('eigenplaces', 'salad'):
            path = ROOT / f'results/exp013_openloris_location/{model}/embeddings.npz'
            with np.load(path, allow_pickle=False) as z:
                ids = list(z['image_id'])
                if len(ids) == len(set(ids)) and z['vectors'].shape == (len(ids), dim):
                    index = {value: i for i, value in enumerate(ids)}
                    return (z['vectors'][[index[i] for i in refs_ids]].copy(),
                            z['vectors'][[index[i] for i in query_ids]].copy(), str(path))
        elif model == 'megaloc':
            # EXP-017: проверяем контрольную подпись исходных файлов, включая mtime и CRC ZIP.
            import exp017_megaloc as old
            path = ROOT / f'results/exp017_megaloc/{name}/embeddings.npz'
            _, ref2, old_queries = old.get_dataset(name)
            old_rows = old.prepare_unique(name, ref2, old_queries)
            with np.load(path, allow_pickle=False) as z:
                ids = list(z['image_id'])
                if (str(z['signature'].item()) == old.signature(name, old_rows) and
                    len(ids) == len(set(ids)) and z['vectors'].shape == (len(ids), dim)):
                    index = {value: i for i, value in enumerate(ids)}
                    return (z['vectors'][[index[i] for i in refs_ids]].copy(),
                            z['vectors'][[index[i] for i in query_ids]].copy(), str(path))
    except (FileNotFoundError, KeyError, ValueError, OSError, ImportError, zipfile.BadZipFile):
        pass
    return None


def load_model(name: str, device: str):
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    from PIL import Image
    norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    if name == 'eigenplaces':
        prep = transforms.Compose([transforms.ToTensor(), norm])
        net = torch.hub.load('gmberton/eigenplaces', 'get_trained_model',
                             backbone='ResNet18', fc_output_dim=512, trust_repo=True)
    elif name == 'salad':
        prep = transforms.Compose([transforms.Resize((322, 322)), transforms.ToTensor(), norm])
        net = torch.hub.load('serizba/salad', 'dinov2_salad', trust_repo=True)
    elif name == 'megaloc':
        # В EXP-017: ToTensor -> ImageNet Normalize -> Resize(322,322).
        prep = transforms.Compose([transforms.ToTensor(), norm,
                                   transforms.Resize((322, 322), antialias=True)])
        net = torch.hub.load('gmberton/MegaLoc', 'get_trained_model', trust_repo=True)
    else:
        raise ValueError(name)
    net = net.to(device).eval()

    @torch.inference_mode()
    def embed(img):
        img = img.convert('RGB')
        if name == 'eigenplaces' and max(img.size) > 960:
            img.thumbnail((960, 960), Image.Resampling.BILINEAR)
        x = prep(img).unsqueeze(0).to(device)
        vector = F.normalize(net(x).float(), dim=1)[0].cpu().numpy().astype(np.float32)
        if vector.shape != (MODEL_DIM[name],) or not np.isfinite(vector).all():
            raise ValueError(f'{name}: неверный дескриптор {vector.shape}')
        return vector
    return net, embed


def perturb(img, condition: str):
    """Воздействие на сырое RGB перед штатным preprocessing. Возвращает PIL.Image."""
    from PIL import Image, ImageEnhance
    info = CONDITIONS[condition]
    img = img.convert('RGB')
    mode = info['type']
    if mode == 'clean':
        return img
    if mode == 'resolution':
        target = info['long_side']
        if max(img.size) <= target:
            return img
        scale = target / max(img.size)
        size = tuple(max(1, round(v * scale)) for v in img.size)
        return img.resize(size, Image.Resampling.BICUBIC)
    if mode == 'jpeg':
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=info['quality'], subsampling=2)
        buf.seek(0)
        with Image.open(buf) as loaded:
            return loaded.convert('RGB')
    if mode == 'brightness':
        return ImageEnhance.Brightness(img).enhance(info['factor'])
    if mode == 'motion_blur':
        import cv2
        # Угловой размер размытия масштабируется относительно 640 px по длинной стороне.
        scale = max(img.size) / 640
        k = max(3, round(info['kernel_at_640'] * scale))
        k += 1 - k % 2  # нечётное k
        rgb = np.asarray(img)
        # cv2.blur использует прямоугольное усреднение; (k,1) = горизонтальное смазывание.
        blurred = cv2.blur(rgb, (k, 1), borderType=cv2.BORDER_REPLICATE)
        return Image.fromarray(blurred, 'RGB')
    raise ValueError(info)


class Reader:
    def __init__(self, name: str, rows: list[dict]):
        self.name = name
        self.rows = rows
        self.stack = ExitStack()
        self.handles = {}

    def __enter__(self):
        if self.name == 'openloris':
            self.handles = {
                archive: self.stack.enter_context(zipfile.ZipFile(ROOT / archive))
                for archive in {r['archive'] for r in self.rows}
            }
        return self

    def open(self, row):
        from PIL import Image
        if self.name == 'cold':
            with Image.open(ROOT / row['path']) as im:
                return im.convert('RGB')
        with self.handles[row['archive']].open(row['member']) as stream:
            image_bytes = stream.read()
        with Image.open(io.BytesIO(image_bytes)) as im:
            return im.convert('RGB')

    def __exit__(self, exc_type, exc, tb):
        return self.stack.__exit__(exc_type, exc, tb)


def compute_vectors(name: str, rows: list[dict], condition: str, embed, device: str) -> tuple[np.ndarray, float]:
    import torch
    vecs = []
    if device == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    with Reader(name, rows) as reader:
        for i, row in enumerate(rows, 1):
            img = reader.open(row)
            vecs.append(embed(perturb(img, condition)))
            if i % 100 == 0 or i == len(rows):
                print(f'    {condition}: {i}/{len(rows)}')
    if device == 'cuda':
        torch.cuda.synchronize()
    return np.stack(vecs).astype(np.float32), time.perf_counter() - start


def metrics(refs: list[dict], qs: list[dict], ref_vec: np.ndarray, q_vec: np.ndarray, name: str):
    labels = np.asarray([r['place'] for r in refs])
    truth = np.asarray([q['place'] for q in qs])
    places = sorted(set(labels))
    sim = q_vec @ ref_vec.T
    nearest = np.argmax(sim, axis=1)
    pred = labels[nearest]
    cm = {p: Counter() for p in places}
    for a, b in zip(truth, pred):
        cm[str(a)][str(b)] += 1
    class_stats = []
    for p in places:
        tp = cm[p][p]
        fp = sum(cm[other][p] for other in places if other != p)
        fn = sum(cm[p][other] for other in places if other != p)
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        class_stats.append({'place': p, 'support': tp + fn, 'precision': round(prec, 6),
                            'recall': round(rec, 6), 'f1': round(f1, 6)})
    acc = float(np.mean(truth == pred))
    mf1 = float(np.mean([x['f1'] for x in class_stats]))
    place_scores = np.column_stack([sim[:, labels == p].max(axis=1) for p in places]).astype(np.float32)
    ranks = np.argsort(-place_scores, axis=1, kind='stable')
    if name == 'cold':
        top5_refs = np.argsort(-sim, axis=1, kind='stable')[:, :5]
        recall5 = np.mean([truth[i] in labels[top5_refs[i]] for i in range(len(qs))])
    else:
        recall5 = np.mean([truth[i] in [places[j] for j in ranks[i, :5]] for i in range(len(qs))])
    rankings = np.sort(place_scores, axis=1)[:, ::-1]
    predictions = []
    xy_err = []
    for i, q in enumerate(qs):
        r = refs[int(nearest[i])]
        item = {'image_id': row_id(q, name), 'true_place': q['place'],
                'predicted_place': str(pred[i]), 'correct': int(truth[i] == pred[i]),
                'reference_id': row_id(r, name), 'cosine': round(float(sim[i, nearest[i]]), 6),
                'place_margin': round(float(rankings[i, 0] - rankings[i, 1]), 6)}
        if name == 'cold':
            item['time'] = q['time']
            xy = math.hypot(float(q['x']) - float(r['x']), float(q['y']) - float(r['y']))
            xy_err.append(xy)
            item['xy_error_m'] = round(xy, 6)
        else:
            item['scene'] = q['scene']
        predictions.append(item)
    result = {'correct': sum(x['correct'] for x in predictions), 'accuracy': acc,
              'macro_f1': mf1, 'place_recall_at_5': float(recall5)}
    if name == 'cold':
        result['recall_at_1m'] = float(np.mean(np.asarray(xy_err) <= 1))
        result['median_xy_m'] = float(np.median(xy_err))
        times = [float(q['time']) for q in qs]
        result['spurious_switches_inside_place'] = sum(pred[i] != pred[i-1] and truth[i] == truth[i-1]
                    and times[i] - times[i-1] <= 2 for i in range(1, len(qs)))
        episodes = 0
        ongoing = False
        for i in range(len(qs)):
            wrong = pred[i] != truth[i]
            if ongoing and (not wrong or truth[i] != truth[i-1] or times[i] - times[i-1] > 2):
                ongoing = False
            if wrong and not ongoing:
                episodes += 1
                ongoing = True
        result['error_episodes'] = episodes
    return result, predictions, class_stats, cm, places, place_scores


def evaluate(name: str, model: str, condition: str, refs: list[dict], qs: list[dict],
             ref_vec: np.ndarray, q_vec: np.ndarray, query_s: float, reference_source: str):
    label = 'ref140' if name == 'cold' else ('ref1' if len(refs) == 29 else 'ref2')
    result, predictions, classes, cm, places, scores = metrics(refs, qs, ref_vec, q_vec, name)
    output = OUT / name / model / label / condition
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / 'predictions.csv', predictions)
    save_csv(output / 'class_metrics.csv', classes)
    save_csv(output / 'confusion.csv', [{'true_place': p, **{k: cm[p][k] for k in places}} for p in places],
             ['true_place', *places])
    np.savez_compressed(output / 'place_scores.npz', scores=scores, places=np.asarray(places),
                        query_ids=np.asarray([row_id(q, name) for q in qs]), truth=np.asarray([q['place'] for q in qs]))
    summary = {'experiment': 'EXP-018', 'dataset': name, 'model': model, 'config': label,
               'condition': condition, 'references': len(refs), 'queries': len(qs),
               'correct': result['correct'], 'accuracy': round(result['accuracy'], 6),
               'macro_f1': round(result['macro_f1'], 6),
               'place_recall_at_5': round(result['place_recall_at_5'], 6),
               'query_feature_seconds': round(query_s, 3), 'reference_source': reference_source}
    for k in ('recall_at_1m', 'median_xy_m', 'spurious_switches_inside_place', 'error_episodes'):
        if k in result:
            summary[k] = round(result[k], 6) if isinstance(result[k], float) else result[k]
    save_csv(output / 'summary.csv', [summary])
    return summary


def compare_clean(dataset_name: str, model: str, summary: dict) -> None:
    key = (dataset_name, model, summary['config'])
    expected = EXPECTED_CLEAN[key]
    if int(summary['correct']) != expected:
        raise RuntimeError(f'BASELINE НЕ СОВПАЛ: {dataset_name}/{model}/{summary["config"]}: '
                           f'{summary["correct"]} vs {expected}. '
                           'Деградации нельзя сравнивать с предыдущими экспериментами — '
                           'проверь исходные файлы и preprocessing.')
    print(f'  baseline проверен: {summary["correct"]}/{summary["queries"]}')


def refresh_summary():
    all_rows = []
    for p in sorted(OUT.glob('*/*/ref*/**/summary.csv')):
        all_rows.extend(rows_csv(p))
    if not all_rows:
        return
    by_baseline = {(r['dataset'], r['model'], r['config']): r for r in all_rows if r['condition'] == 'clean'}
    for r in all_rows:
        base = by_baseline.get((r['dataset'], r['model'], r['config']))
        if base:
            r['delta_accuracy_pp'] = round(100 * (float(r['accuracy']) - float(base['accuracy'])), 3)
            r['delta_macro_f1'] = round(float(r['macro_f1']) - float(base['macro_f1']), 6)
        else:
            r['delta_accuracy_pp'] = ''
            r['delta_macro_f1'] = ''
    save_csv(OUT / 'summary.csv', all_rows)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for d in ('cold', 'openloris'):
            selected = [r for r in all_rows if r['dataset'] == d]
            if not selected:
                continue
            for config in ('ref140', 'ref1', 'ref2'):
                sub = [r for r in selected if r['config'] == config]
                if not sub:
                    continue
                labels = [c for c in CONDITIONS if any(r['condition'] == c for r in sub)]
                fig, ax = plt.subplots(figsize=(max(9, len(labels)*1.1), 5))
                for model in MODEL_DIM:
                    submodel = {r['condition']: float(r['accuracy']) * 100 for r in sub if r['model'] == model}
                    if submodel:
                        ax.plot(range(len(labels)), [submodel.get(c, float('nan')) for c in labels],
                                marker='o', label=model)
                ax.set_xticks(range(len(labels)), labels, rotation=35, ha='right')
                ax.set_ylabel('Top-1 Accuracy, %')
                ax.set_title(f'EXP-018: {d}, {config} — query-only distortions')
                ax.set_ylim(0, 105)
                ax.grid(axis='y', alpha=0.35)
                ax.legend()
                fig.tight_layout()
                fig.savefig(OUT / f'accuracy_{d}_{config}.png', dpi=160)
                plt.close(fig)
    except ImportError:
        print('matplotlib не установлен: CSV сохранён, графики пропущены')


def inspect():
    for name in ('cold', 'openloris'):
        groups, qs = dataset(name)
        nrefs = '/'.join(str(len(v)) for v in groups.values())
        print(f'{name}: Reference {nrefs}, Query {len(qs)}, places={len({q["place"] for q in qs})}')
        if name == 'openloris':
            with zipfile.ZipFile(ROOT / qs[0]['archive']) as z:
                if qs[0]['member'] not in z.namelist():
                    raise ValueError('ZIP: нет PNG, указанного в Query')
        else:
            if not (ROOT / qs[0]['path']).is_file():
                raise ValueError('Не найдена первая COLD Query')
    print('Проверка пройдена. Нейросети не загружались.')


def run(name: str, model_name: str, conditions: list[str], device: str, force: bool):
    import torch
    groups, qs = dataset(name)
    refs_all = list(groups.values())[-1]
    q_ids = [row_id(q, name) for q in qs]
    ref_ids = [row_id(r, name) for r in refs_all]
    folder = OUT / name / model_name
    ref_path = folder / 'reference_vectors.npz'
    ref_sig = cache_signature(name, model_name, 'clean', refs_all)
    ref_vec = None if force else cached_matrix(ref_path, ref_ids, ref_sig, MODEL_DIM[model_name])
    net, embed = None, None

    def ensure_net():
        nonlocal net, embed
        if embed is None:
            print(f'  загружаем {model_name} ({device})')
            net, embed = load_model(model_name, device)
        return embed

    query_clean = None
    if not force:
        # Предыдущие результаты дают корректный исходный baseline без повторного инференса.
        old = past_clean_cache(name, model_name, refs_all, qs)
        if old is not None:
            old_refs, query_clean, path = old
            print(f'  проверенный по ID старый baseline: {path}')
            if ref_vec is None:
                ref_vec = old_refs

    if ref_vec is None:
        print('  кодируем неизменные Reference')
        ref_vec, _ = compute_vectors(name, refs_all, 'clean', ensure_net(), device)
    if not np.isfinite(ref_vec).all():
        raise ValueError('Reference: NaN/Inf')
    save_matrix(ref_path, ref_vec, ref_ids, ref_sig)
    ref_index = {v: i for i, v in enumerate(ref_ids)}

    # Всегда выполняем clean ДО искажений и проверяем совпадение с исходными EXP.
    if 'clean' not in conditions:
        conditions = ['clean', *conditions]
    for cond in conditions:
        q_path = folder / f'query_{cond}.npz'
        sig = cache_signature(name, model_name, cond, qs)
        q_vec = None if force else cached_matrix(q_path, q_ids, sig, MODEL_DIM[model_name])
        elapsed = 0.0
        if q_vec is None and cond == 'clean' and query_clean is not None:
            q_vec = query_clean
            print('  clean Query: повторно используем старые эмбеддинги')
        if q_vec is None:
            q_vec, elapsed = compute_vectors(name, qs, cond, ensure_net(), device)
            print(f'  {cond}: извлечение {elapsed:.2f} с')
        else:
            print(f'  {cond}: кэш Query')
        if not np.isfinite(q_vec).all():
            raise ValueError(f'{model_name}/{cond}: NaN/Inf')
        # Проверяем, что деградация не поменяла label и id, и оригинальные эталоны неизменны.
        summaries = []
        for label, refs in groups.items():
            rv = ref_vec[[ref_index[row_id(r, name)] for r in refs]]
            summary = evaluate(name, model_name, cond, refs, qs, rv, q_vec, elapsed, 'original clean reference')
            if cond == 'clean':
                compare_clean(name, model_name, summary)
            print(f'  {label} / {cond}: Accuracy={summary["accuracy"]:.2%}, '
                  f'Macro-F1={summary["macro_f1"]:.3f} ({summary["correct"]}/{summary["queries"]})')
            summaries.append(summary)
        save_matrix(q_path, q_vec, q_ids, sig)
    del net, embed
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description='EXP-018: влияние качества RGB-изображений на VPR')
    p.add_argument('--inspect', action='store_true', help='проверить COLD/OpenLORIS, не грузить нейросети')
    p.add_argument('--dataset', choices=('cold', 'openloris', 'all'), default='cold')
    p.add_argument('--models', default='all', help='all | eigenplaces,salad,megaloc')
    p.add_argument('--profile', choices=('quick', 'extended'), default='quick')
    p.add_argument('--conditions', default='', help='вместо profile: clean,resolution_160,jpeg_q30,...')
    p.add_argument('--force', action='store_true', help='пересчитать эмбеддинги без чтения кэша')
    args = p.parse_args()
    if args.inspect:
        inspect()
        return
    models = list(MODEL_DIM) if args.models == 'all' else args.models.split(',')
    if not models or any(x not in MODEL_DIM for x in models):
        p.error(f'--models: допустимы {list(MODEL_DIM)} или all')
    if args.conditions:
        conditions = args.conditions.split(',')
        if any(x not in CONDITIONS for x in conditions):
            p.error(f'Неизвестная деградация, возможны: {list(CONDITIONS)}')
    else:
        conditions = QUICK if args.profile == 'quick' else EXTENDED
    conditions = list(dict.fromkeys(['clean', *conditions]))
    names = ('cold', 'openloris') if args.dataset == 'all' else (args.dataset,)
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'EXP-018: {names}, модели={models}, условия={conditions}, устройство={device}')
    manifest = {'experiment': 'EXP-018', 'version': VERSION,
                'models': models, 'datasets': list(names), 'conditions': {c: CONDITIONS[c] for c in conditions},
                'protocol': 'only Query degraded; Reference is unchanged; no adaptation/training',
                'note': 'Resolution is max original side; real camera effects and geometry/FOV not reproduced.'}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'protocol.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    for name in names:
        for model in models:
            print(f'\n========== {name.upper()} / {model.upper()} ==========')
            run(name, model, conditions, device, args.force)
            refresh_summary()
    print(f'\nГотово: {OUT / "summary.csv"}')
    print('Графики accuracy_<dataset>_<reference>.png')


if __name__ == '__main__':
    main()
