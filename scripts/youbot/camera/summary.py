"""Проверка выгрузки и сводка. Требуется только стандартная библиотека."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def describe(path):
    data = json.loads(path.read_text())
    robot, host = data['robot'], data['host']
    out = dict(mode=path.stem, seconds=robot['seconds'],
               system_pct=robot['cpu_all'], available_MiB=robot['available_min_mib'])
    for process in ('flurry', 'Xorg'):
        out[process + '_pct'] = next((v for k, v in robot['gui_cpu_one'].items()
                                     if k.endswith('(' + process + ')')), '')
    for name, stats in [('robot', robot), ('host', host)]:
        check(stats['seconds'] > 0, 'Пустое окно')
        for side in ('tx', 'rx'):
            out[name + '_' + side + '_kBps'] = stats[side + '_bytes'] / stats['seconds'] / 1000
            for key in ('dropped', 'errors'):
                out[name + '_' + side + '_' + key] = stats[side + '_' + key]
    if path.stem == 'baseline':
        return out
    check(data['subscribers'] == 1, 'Неверное число подписчиков')
    out.update(process_pct=robot['cpu_one'], rss_MiB=robot['rss_peak_mib'])
    for stage in ('capture', 'publish', 'receive'):
        values = data[stage]
        gaps = sorted(values['intervals_ms'])
        check(values['count'] == len(gaps) + 1 and gaps, 'Число интервалов')
        check(math.isclose(len(gaps)*1000/sum(gaps), values['fps'], rel_tol=0.0001), 'Частота')
        out[stage+'_count'] = values['count']
        out[stage+'_fps'] = values['fps']
        out[stage+'_median_ms'] = statistics.median(gaps)
        out[stage+'_p95_ms'] = gaps[math.ceil(0.95 * len(gaps))-1]
        out[stage+'_max_ms'] = gaps[-1]
    seq, sizes = data['seq'], data['message_bytes']
    check(len(seq) == len(sizes) == data['receive']['count'], 'Счётчик приёмника')
    check(len(data['payload_bytes']) == data['publish']['count'], 'Счётчик издателя')
    check(data['capture']['count'] == data['publish']['count'] + data['skipped']
          + data['encode_errors'], 'Счётчик захвата')
    check(all(0 < n <= data['publish']['count'] for n in seq), 'Номер сообщения')
    check(all(a < b for a, b in zip(seq, seq[1:])), 'Повтор или перестановка')
    overhead = 51 if data['config']['mode'] == 'jpeg' else 64
    check(all(data['payload_bytes'][n-1]+overhead == size for n, size in zip(seq, sizes)),
          'Размер сериализованного сообщения')
    check(math.isclose(sum(sizes[1:]) * data['receive']['fps'] / (len(seq)-1),
                       data['topic_Bps']), 'Скорость топика')
    out.update(mean_message_B=statistics.mean(sizes), topic_kBps=data['topic_Bps']/1000,
               intentional_skip=data['skipped'], read_errors=data['failed_read'],
               encode_errors=data['encode_errors'], missing=data['publish']['count']-len(seq))
    return out


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    modes = ['baseline', 'small', 'jpeg5', 'jpeg10', 'max', 'raw5']
    if (folder / 'max_repeat.json').exists():
        modes.append('max_repeat')
    rows = [describe(folder / (mode + '.json')) for mode in modes]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[1]), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
