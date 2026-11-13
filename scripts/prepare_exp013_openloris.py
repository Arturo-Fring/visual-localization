"""EXP-013: построить воспроизводимые Reference/Query без распаковки OpenLORIS-Location.

python scripts/prepare_exp013_openloris.py

Протокол: для каждого места, где >=3 фото, 000/первое и последнее — резерв
для эталонов. Остальные фото — неизменная Query; ref1 = первое,
ref2 = первое + последнее. Имена PNG НЕ доказывают разные сеансы съёмки.
"""

import csv
import json
import re
import zipfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / 'data/raw/openloris_location'
OUT = ROOT / 'data/processed/openloris_location_exp013'
SCENES = ('office', 'corridor')
IMAGE_EXT = {'.png', '.jpg', '.jpeg'}
PROTOCOL = 'fixed-query-first-last-v1'


def save_csv(path, rows, names):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def scan():
    grouped = defaultdict(list)
    bad_paths = []
    for scene in SCENES:
        zip_path = SOURCE_DIR / f'{scene}.zip'
        if not zip_path.is_file():
            raise SystemExit(f'Архив не найден: {zip_path}')
        with zipfile.ZipFile(zip_path) as archive:
            if archive.testzip():  # проверяем CRC, прежде чем проводить исследование
                raise SystemExit(f'Повреждённый ZIP: {zip_path}')
            for item in archive.infolist():
                if item.is_dir() or Path(item.filename).suffix.lower() not in IMAGE_EXT:
                    continue
                parts = Path(item.filename).parts
                if (len(parts) != 3 or parts[0] != scene
                        or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', parts[1])):
                    bad_paths.append(item.filename)
                    continue
                # Имена реальных локаций бывают обоих видов:
                # office/001/000.png и office/office-0/000.png.
                # Не приводим 'office-0' к '0': это разные метки!
                label = f'{scene}/{parts[1]}'
                grouped[label].append({
                    'image_id': item.filename,
                    'place': label,
                    'scene': scene,
                    'archive': str(zip_path.relative_to(ROOT)),
                    'member': item.filename,
                    'crc32': f'{item.CRC:08x}',
                    'bytes': item.file_size,
                })
    if bad_paths:
        raise SystemExit(f'Неожиданная структура внутри ZIP, первые примеры: {bad_paths[:6]}')
    return grouped


def main():
    grouped = scan()
    OUT.mkdir(parents=True, exist_ok=True)
    ref1, ref2, query, manifest, stats = [], [], [], [], []
    dropped = []
    for place in sorted(grouped):
        images = sorted(grouped[place], key=lambda row: row['member'])
        if len(images) < 3:
            dropped.append((place, len(images)))
            continue
        # Резервируем 2 фото, чтобы референсы с 1 и 2 фото тестировались
        # на ОДИНАКОВЫХ Query — сравнение не зависит от числа запросов.
        first, last = images[0], images[-1]
        middle = images[1:-1]
        assert {first['image_id'], last['image_id']}.isdisjoint({r['image_id'] for r in middle})
        ref1.append({**first, 'split': 'reference_1'})
        ref2.extend(({**first, 'split': 'reference_2'}, {**last, 'split': 'reference_2'}))
        query.extend({**row, 'split': 'query'} for row in middle)
        manifest.extend([{**first, 'split': 'reference_first'},
                         *({**row, 'split': 'query'} for row in middle),
                         {**last, 'split': 'reference_last'}])
        stats.append({'place': place, 'scene': first['scene'], 'total': len(images),
                      'reference_1': 1, 'reference_2': 2, 'query': len(middle)})
    if not query or not ref1:
        raise SystemExit('После разбивки не осталось эталонов и запросов')
    if dropped:
        print('Места с менее чем 3 изображениями исключены:', dropped)
    fields = ['image_id', 'place', 'scene', 'archive', 'member', 'crc32', 'bytes', 'split']
    save_csv(OUT / 'reference_1.csv', ref1, fields)
    save_csv(OUT / 'reference_2.csv', ref2, fields)
    save_csv(OUT / 'query.csv', query, fields)
    save_csv(OUT / 'manifest.csv', manifest, fields)
    save_csv(OUT / 'split_stats.csv', stats, ['place','scene','total','reference_1','reference_2','query'])
    details = {
        'protocol': PROTOCOL, 'source': 'OpenLORIS-Location release 1.0',
        'source_url': 'https://github.com/lifelong-robotic-vision/OpenLORIS-Location/releases/tag/1.0',
        'scenes': list(SCENES), 'unique_places': len(ref1), 'total_images': len(manifest),
        'reference_1': len(ref1), 'reference_2': len(ref2), 'query': len(query),
        'scene_images': dict(Counter(row['scene'] for row in manifest)),
        'query_images': dict(Counter(row['scene'] for row in query)),
        'excluded_locations': dropped,
        'note': 'Номера PNG не подтверждают отдельные сессии или время съёмки. '
                'Возможны похожие кадры, поэтому результат — внутренний benchmark этого датасета, '
                'а не строгая оценка переноса между независимыми проходами.',
    }
    (OUT / 'protocol.json').write_text(json.dumps(details, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Проверка ZIP: OK (CRC)')
    print(f'Найдено мест: {len(grouped)}, использовано: {len(ref1)}')
    print('Изображений в выбранных местах:', len(manifest), details['scene_images'])
    print(f'Эталоны 1/2: {len(ref1)}/{len(ref2)}; одинаковых запросов: {len(query)}')
    print('Query по сценам:', details['query_images'])
    print('Размеры классов (min/median/max):',
          min(s['total'] for s in stats),
          sorted(s['total'] for s in stats)[len(stats)//2],
          max(s['total'] for s in stats))
    print('CSV и протокол:', OUT)


if __name__ == '__main__':
    main()
