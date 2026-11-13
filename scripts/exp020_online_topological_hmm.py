"""EXP-020: онлайн-топологическая локализация по уже вычисленным VPR-оценкам.

HMM получает только текущий и предыдущие кадры: p(V_t | I_1..I_t).
Это причинная фильтрация (НЕ Viterbi по всей записи, НЕ offline smoothing).
Оценки косинуса преобразуем в положительные псевдо-likelihood через exp(score/T):
они НЕ являются калиброванными вероятностями присутствия в комнате.

python scripts/exp020_online_topological_hmm.py --inspect
python scripts/exp020_online_topological_hmm.py --models eigenplaces,salad --graph complete
python scripts/exp020_online_topological_hmm.py --models eigenplaces,salad --graph star
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'exp020_online_topological_hmm'
QUERY_CSV = ROOT / 'data/processed/cold_sunny_full/query.csv'
SOURCES = {
    'eigenplaces': ROOT / 'results/exp012_cold_full/eigenplaces/place_scores.npz',
    'salad': ROOT / 'results/exp012_cold_full/salad/place_scores.npz',
    'megaloc': ROOT / 'results/exp017_megaloc/cold/ref140/place_scores.npz',
}
EXPECTED_RAW = {'eigenplaces': 702, 'salad': 683, 'megaloc': 674}


def read_queries():
    with QUERY_CSV.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 753 or any(float(rows[i]['time']) > float(rows[i+1]['time']) for i in range(len(rows)-1)):
        raise ValueError('COLD: ожидаются 753 Sunny Query в хронологическом порядке')
    return rows


def load_scores(model: str, query_rows: list[dict]):
    with np.load(SOURCES[model], allow_pickle=False) as z:
        score = np.asarray(z['scores'], dtype=np.float64)
        places = [str(x) for x in z['places']]
        if 'query_filenames' in z.files:
            ids = [str(x) for x in z['query_filenames']]
        elif 'query_ids' in z.files:
            ids = [str(x) for x in z['query_ids']]
        else:
            raise ValueError(f'{model}: отсутствуют ID Query')
        truth_meta = [str(x) for x in z['true_places']] if 'true_places' in z.files else (
            [str(x) for x in z['truth']] if 'truth' in z.files else None)
    expected_ids = [q['filename'] for q in query_rows]
    if ids != expected_ids:
        raise ValueError(f'{model}: оценки не соответствуют порядку Sunny Query')
    if score.shape != (len(query_rows), len(places)) or not np.isfinite(score).all():
        raise ValueError(f'{model}: неверный размер оценок или NaN/Inf')
    if len(set(places)) != len(places) or set(places) != {q['place'] for q in query_rows}:
        raise ValueError(f'{model}: неожиданные классы')
    if truth_meta is not None and truth_meta != [q['place'] for q in query_rows]:
        raise ValueError(f'{model}: разметка в NPZ не совпадает с Query CSV')
    raw = np.asarray(places)[np.argmax(score, axis=1)]
    count = int(sum(p == q['place'] for p, q in zip(raw, query_rows)))
    if count != EXPECTED_RAW[model]:
        raise RuntimeError(f'{model}: однокадровый baseline {count}, ожидалось {EXPECTED_RAW[model]}')
    return score, places, raw


def transition_matrix(places, graph: str, stay: float):
    """P(next_place | previous_place), строки должны суммироваться в 1."""
    if not 0 < stay < 1:
        raise ValueError('stay должен находиться строго между 0 и 1')
    n = len(places)
    matrix = np.zeros((n, n), dtype=np.float64)
    for i, a in enumerate(places):
        if graph == 'complete':
            adjacent = [j for j in range(n) if i != j]
        elif graph == 'star':
            # ГИПОТЕЗА связности: CR-B связан с остальными, между остальными
            # прямых переходов нет. ЭТО НЕ проверенная карта COLD!
            if 'CR-B' not in places:
                raise ValueError('star требует узел CR-B')
            adjacent = [j for j, b in enumerate(places) if i != j and (a == 'CR-B' or b == 'CR-B')]
        else:
            raise ValueError(graph)
        matrix[i, i] = stay
        for j in adjacent:
            matrix[i, j] = (1.0 - stay) / len(adjacent)
    if not np.allclose(matrix.sum(axis=1), 1.0):
        raise AssertionError('Ненормированная матрица переходов')
    return matrix


def causal_filter(score: np.ndarray, times: np.ndarray, matrix: np.ndarray,
                  temperature: float = 0.04, max_gap_s: float = 2.0):
    """Только forward filter. Никаких будущих наблюдений/истинных классов."""
    if temperature <= 0 or max_gap_s <= 0:
        raise ValueError('temperature и max_gap_s должны быть положительными')
    t, c = score.shape
    if matrix.shape != (c, c) or len(times) != t:
        raise ValueError('Неверная форма массива')
    posterior = np.zeros((t, c), dtype=np.float64)
    uniform = np.full(c, 1.0/c)
    prev = uniform.copy()
    reset = np.zeros(t, dtype=bool)
    for i in range(t):
        if i == 0 or times[i] - times[i-1] > max_gap_s:
            prior = uniform.copy()
            reset[i] = True
        else:
            prior = prev @ matrix
        # Устойчивое экспоненцирование: достаточно относительных оценок.
        likelihood = np.exp((score[i] - score[i].max()) / temperature)
        unnormalized = prior * likelihood
        total = unnormalized.sum()
        if total <= 0 or not np.isfinite(total):
            raise FloatingPointError('Ошибка нормализации HMM')
        prev = unnormalized / total
        posterior[i] = prev
    return posterior, reset


def macro_f1(truth, predictions, places):
    all_f1 = []
    for label in places:
        tp = sum(a == label and b == label for a, b in zip(truth, predictions))
        fp = sum(a != label and b == label for a, b in zip(truth, predictions))
        fn = sum(a == label and b != label for a, b in zip(truth, predictions))
        all_f1.append(2*tp/(2*tp + fp + fn) if 2*tp+fp+fn else 0.0)
    return float(np.mean(all_f1))


def error_episodes(truth, predictions, times, gap_s):
    episodes = []
    start = None
    for i in range(len(truth) + 1):
        if i < len(truth):
            wrong = truth[i] != predictions[i]
        else:
            wrong = False
        if start is not None and (not wrong or i == len(truth) or truth[i] != truth[i-1] or times[i]-times[i-1] > gap_s):
            episodes.append({'from': start, 'to': i-1, 'frames': i-start,
                             'duration_s': float(times[i-1]-times[start])})
            start = None
        if wrong and start is None:
            start = i
    return episodes


def first_stable_delay(truth, pred, times, i, end, consecutive=3):
    """Эталонная задержка обнаружения нового узла; только offline МЕТРИКА."""
    label = truth[i]
    for j in range(i, end-consecutive+1):
        if all(pred[j + k] == label for k in range(consecutive)):
            return round(float(times[j] - times[i]), 6)
    return None


def transition_delays(truth, predictions, times, gap_s):
    segments = []
    start = 0
    for i in range(1, len(truth) + 1):
        if i == len(truth) or truth[i] != truth[start] or times[i]-times[i-1] > gap_s:
            segments.append((start, i))
            start = i
    rows = []
    for start, end in segments[1:]:
        if times[start] - times[start-1] > gap_s:
            continue  # переход за неизвестным интервалом не оцениваем
        if truth[start] == truth[start-1]:
            continue
        first = next((round(float(times[j]-times[start]), 6)
                      for j in range(start, end) if predictions[j] == truth[start]), None)
        stable = first_stable_delay(truth, predictions, times, start, end)
        rows.append({'index': start, 'time': times[start], 'from_place': truth[start-1],
                     'to_place': truth[start], 'first_hit_delay_s': first,
                     'stable_3_delay_s': stable, 'segment_frames': end-start})
    return rows


def metrics(truth, predictions, times, places, gap_s):
    truth = list(truth)
    pred = list(predictions)
    n = len(truth)
    switches = sum(pred[i] != pred[i-1] and truth[i] == truth[i-1]
                   and times[i]-times[i-1] <= gap_s for i in range(1,n))
    episodes = error_episodes(truth, pred, times, gap_s)
    delays = transition_delays(truth, pred, times, gap_s)
    detectable = [d['stable_3_delay_s'] for d in delays if d['stable_3_delay_s'] is not None]
    return {
        'accuracy': round(sum(a == b for a,b in zip(truth,pred)) / n, 6),
        'macro_f1': round(macro_f1(truth,pred,places), 6),
        'correct': sum(a==b for a,b in zip(truth,pred)),
        'spurious_switches_inside_place': switches,
        'error_episodes': len(episodes),
        'longest_error_episode_frames': max((x['frames'] for x in episodes), default=0),
        'actual_transition_count': len(delays),
        'transitions_stably_detected': len(detectable),
        'median_stable_delay_s': round(float(np.median(detectable)), 4) if detectable else '',
        'missed_stable_transitions': len(delays) - len(detectable),
    }, episodes, delays


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fields is None:
        return
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def timeline(path, truth, raw, filtered, places):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib отсутствует: timeline.png пропущен')
        return
    index = {label: i for i, label in enumerate(places)}
    fig, ax = plt.subplots(figsize=(15, 4.5))
    x = np.arange(len(truth))
    for y, values, title in zip([2,1,0], [truth,raw,filtered], ['Ground truth', 'VPR raw', 'Online HMM']):
        for p in places:
            indexes = np.flatnonzero(np.asarray(values) == p)
            ax.scatter(x[indexes], np.full(len(indexes), y), s=3, color=f'C{index[p]}', label=p if y==2 else None)
    ax.set_yticks([0,1,2], ['Online HMM','VPR raw','Ground truth'])
    ax.set_xlabel('Номер кадра (Sunny, хронологический порядок)')
    ax.set_ylim(-0.6,2.6)
    ax.set_title('EXP-020: топологический узел во времени')
    ax.legend(ncol=len(places), loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_model(model: str, graph: str, stay: float, temp: float, gap_s: float, queries):
    score, places, raw = load_scores(model, queries)
    times = np.asarray([float(q['time']) for q in queries], dtype=np.float64)
    truth = np.asarray([q['place'] for q in queries])
    matrix = transition_matrix(places, graph, stay)
    probs, reset = causal_filter(score, times, matrix, temp, gap_s)
    filtered = np.asarray(places)[np.argmax(probs, axis=1)]
    folder = OUT / model / f'{graph}_stay{stay:g}_temp{temp:g}'
    folder.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    for label, pred in [('raw', raw), ('online_hmm', filtered)]:
        summary, episodes, delays = metrics(truth, pred, times, places, gap_s)
        summary.update(model=model, method=label, graph=graph, stay=stay, temperature=temp,
                       max_gap_s=gap_s, n_frames=len(truth), resets=int(reset.sum()))
        all_summaries.append(summary)
        write_csv(folder / f'{label}_error_episodes.csv', episodes,
                  ['from','to','frames','duration_s'])
        write_csv(folder / f'{label}_transition_delays.csv', delays,
                  ['index','time','from_place','to_place','first_hit_delay_s','stable_3_delay_s','segment_frames'])
    rows = []
    for i, q in enumerate(queries):
        row = {'index': i, 'time': q['time'], 'query': q['filename'], 'true_place': q['place'],
               'raw_place': raw[i], 'filtered_place': filtered[i],
               'raw_correct': int(raw[i] == truth[i]),
               'filtered_correct': int(filtered[i] == truth[i]),
               'reset_after_gap': int(reset[i]),
               'pseudo_posterior_max': round(float(probs[i].max()),6)}
        row.update({f'sim_{p}': round(float(score[i,j]), 6) for j,p in enumerate(places)})
        row.update({f'pseudo_p_{p}': round(float(probs[i,j]), 6) for j,p in enumerate(places)})
        rows.append(row)
    write_csv(folder / 'predictions.csv', rows)
    write_csv(folder / 'summary.csv', all_summaries)
    np.savez_compressed(folder / 'posterior.npz', pseudo_posterior=probs.astype(np.float32),
                        places=np.asarray(places), query_ids=np.asarray([q['filename'] for q in queries]),
                        reset=reset)
    (folder / 'config.json').write_text(json.dumps({
        'experiment': 'EXP-020', 'graph': graph,
        'graph_is_physically_validated': False if graph == 'star' else None,
        'stay_per_observed_frame': stay, 'pseudo_likelihood_temperature': temp,
        'max_gap_s': gap_s, 'model': model, 'prior': 'uniform on start and after gaps',
        'no_future_frames_used': True, 'ground_truth_used_only_for_metrics': True,
        'warning': 'Raw cosine scores are not calibrated emission probabilities. '
                   'These are exploratory online Bayesian filter results; no parameter tuning on Sunny.'
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    timeline(folder / 'timeline.png', truth, raw, filtered, places)
    raw_count = all_summaries[0]['correct']
    hmm_count = all_summaries[1]['correct']
    print(f'{model}, {graph}: raw={raw_count}/753 ({all_summaries[0]["accuracy"]:.2%}) '
          f'→ HMM={hmm_count}/753 ({all_summaries[1]["accuracy"]:.2%}); '
          f'ложных переключений {all_summaries[0]["spurious_switches_inside_place"]}'
          f'→{all_summaries[1]["spurious_switches_inside_place"]}; '
          f'пропущенных переходов {all_summaries[1]["missed_stable_transitions"]}')
    return all_summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', default='eigenplaces,salad', help='eigenplaces,salad[,megaloc]')
    p.add_argument('--graph', choices=('complete','star'), default='complete')
    p.add_argument('--stay', type=float, default=0.90)
    p.add_argument('--temperature', type=float, default=0.04)
    p.add_argument('--max-gap-s', type=float, default=2.0)
    p.add_argument('--inspect', action='store_true')
    a = p.parse_args()
    models = [s.strip() for s in a.models.split(',')]
    if any(m not in SOURCES for m in models):
        p.error(f'--models: возможные {list(SOURCES)}')
    queries = read_queries()
    for name in models:
        scores, places, _ = load_scores(name, queries)
        print(f'{name}: {scores.shape[0]} кадров, места: {places}; baseline OK')
    if a.inspect:
        print('Проверка пройдена. Никаких нейросетей не загружали.')
        return
    if a.graph == 'star':
        print('ВНИМАНИЕ: граф star — предположение (CR-B центральный), не подтверждённая карта здания!')
    rows = []
    for model in models:
        rows.extend(run_model(model, a.graph, a.stay, a.temperature, a.max_gap_s, queries))
    # Чтобы повторные запуски с другими настройками не стирали старые результаты,
    # собираем сводку из каждой подпапки.
    summary = []
    for file in sorted(OUT.glob('*/*/summary.csv')):
        with file.open(encoding='utf-8', newline='') as f:
            summary.extend(csv.DictReader(f))
    write_csv(OUT / 'comparison.csv', summary)
    print(f'\nСводная таблица: {OUT / "comparison.csv"}')


if __name__ == '__main__':
    main()
