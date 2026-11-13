"""Быстрые автономные проверки: без моделей, сети и пользовательских датасетов.
python test_exp019_exp020.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import exp019_eigenplaces_resolution_control as control
import exp020_online_topological_hmm as hmm

img = Image.new('RGB', (1200, 600), (125, 70, 210))
assert control.clean_input_size(img) == (960, 480)
assert control.down_up(img, 160).size == (960, 480)
assert control.down_up(Image.new('RGB', (640, 480)), 160).size == (640, 480)
assert control.down_up(Image.new('RGB', (640, 480)), 320).size == (640, 480)

places = ['1PO-B', 'CR-B', 'PA-B', 'TL-B']
for graph in ['complete', 'star']:
    a = hmm.transition_matrix(places, graph, stay=.9)
    assert np.allclose(a.sum(axis=1), 1)
    assert np.allclose(np.diag(a), .9)
    if graph == 'star':
        assert a[0, 2] == 0 and a[2, 3] == 0

times = np.arange(12, dtype=float) * .5
scores = np.array([
    [.95, .05], [.95, .05], [.95, .05],
    [.05, .95],  # одиночный ложный кадр
    [.95, .05], [.95, .05], [.95, .05],
    [.05, .95], [.05, .95], [.05, .95], [.05, .95], [.05, .95],
], dtype=float)
mat = hmm.transition_matrix(['A','B'], 'complete', stay=.9)
post, reset = hmm.causal_filter(scores, times, mat, temperature=.04)
assert np.allclose(post.sum(axis=1), 1)
assert reset[0] and not reset[1:].any()
# Главное свойство онлайн-фильтра: будущее не влияет на прошлый выход.
for n in range(1, len(scores)+1):
    prefix, _ = hmm.causal_filter(scores[:n], times[:n], mat, temperature=.04)
    assert np.allclose(prefix, post[:n])

other_times = times.copy()
other_times[7:] += 5
post2, resets2 = hmm.causal_filter(scores, other_times, mat, temperature=.04)
assert resets2[7]
assert np.isfinite(post2).all()
truth = ['A']*7 + ['B']*5
raw = np.asarray(['A' if x[0] > x[1] else 'B' for x in scores])
pred = np.asarray(['A','A','A','A','A','A','A','B','B','B','B','B'])
m, episodes, delays = hmm.metrics(truth, pred, times, ['A','B'], gap_s=2)
assert m['accuracy'] == 1.0
assert m['actual_transition_count'] == 1
assert m['transitions_stably_detected'] == 1
assert delays[0]['stable_3_delay_s'] == 0.0
print('OK: EXP-019 масштабирование, EXP-020 HMM, сохранение причинности, метрики переходов')
