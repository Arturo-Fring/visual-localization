# Dominating Set по RGB-D перекрытию в AWS Bookstore

Эксперимент 2026-12-10. Это первый шаг от каталога готовых миров к
формированию карты по научной постановке. Закрытый test Loop House и
независимые query новых сцен не использовались.

## Первоисточник и граница воспроизведения

[Kornilova et al., *Dominating Set Database Selection for Visual Place
Recognition*](https://arxiv.org/abs/2303.05123) предлагают построить
вокселизированные RGB-D облака в общей метрической системе, связать кадры,
если пересечение относительно объединения (IoU) превышает порог, затем
выбрать доминирующее множество графа. [Авторский Apache-2.0
код](https://github.com/prime-slam/place-recognition-db) скачан в
`.lab/sources/methods/place-recognition-db`, SHA
`9f19b00669db273e2c1dba3d2cf5fefa2574ee51`. В нём используется
`networkx.dominating_set`, а граф строится по IoU вокселей после
трансформации облаков позами. Мы используем тот же тип графа и тот же
алгоритм NetworkX, но собственный небольшой импортируемый компонент
[`dominating_views.py`](../uirs/research/dominating_views.py). Полный
авторский pipeline не запускался: его зависимости включают старые
torch/Open3D/NumPy, а входной формат отличается от нашего.

## Постановка

Для каждого RGB-D кадра `i` Z-глубина переводится в оптические 3D-точки
по матрице `K`, затем в метры мира через `T_world_optical`. Для размера
вокселя `h=0,3 м` множество `V_i={floor(p_world/h)}` содержит наблюдаемые
ячейки поверхности. По каждому четвёртому пикселю формируется облако для
ограничения RAM. Сходство `s_ij=|V_i∩V_j|/|V_i∪V_j|` симметрично. Ребро
появляется при `s_ij>τ`. Задача: найти `S⊆V`, чтобы каждая вершина входила
в `S` или имела соседа в `S`; минимизация `|S|` решается эвристикой NetworkX,
а не точным целочисленным программированием. Для повторяемости строковые ID
передаются NetworkX в устойчивом целочисленном порядке.

GT-позы используются **явно только при создании карты**. Это привилегированный
RGB-D+pose baseline, не RGB-only отбор. Ребро перекрытия не является
физической проходимостью, визуальным сходством или гарантией локализации.

## Данные и результаты

Новая пилотная reference-сессия содержит 16 кадров: четыре положения ×
четыре направления, 320×240, сенсорная глубина и отдельные истинные позы.
[Контактный лист](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/rgb-contact.png)
показывает реальные стеллажи, кассу, окна и товары. Некоторые камеры близки
к стеллажам: медианная глубина отдельных видов меньше 0,2 м. Это ограничивает
их полезность, хотя формальный RGB-D кадр валиден.

| IoU-порог | Рёбер из 120 возможных | Выбрано из 16 | Доля доминированных reference-вершин |
|---:|---:|---:|---:|
| 0,03 | 23 | 6 | 1,00 |
| 0,10 | 12 | 7 | 1,00 |
| 0,20 | 5 | 12 | 1,00 |
| 0,30 | 2 | 14 | 1,00 |

Единица в последнем столбце следует из определения доминирующего множества
и потому не является независимой метрикой качества. При большом пороге
граф распадается и почти все кадры необходимо сохранить. При малом пороге
база меньше, но покрытие более слабое. Выбор порога должен опираться на
development-локализацию и геометрические критерии, не на test.

![Матрица IoU reference-кадров](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/dominating-views/voxel-iou.png)

![Выбранные зелёным и исключённые красным при пороге 0,03](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/dominating-views/selected-vs-excluded.png)

Массив точных значений и порядок кадров —
[`voxel_iou.npz`](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/dominating-views/voxel_iou.npz),
графы с весами, ID выбранных кадров и количество вокселей —
[`results.json`](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/dominating-views/results.json).
Отбор не сравнивался пока с Maximum Coverage, Facility Location или
локализацией по независимым запросам. Разрежение пикселей меняет численный
IoU относительно полной авторской обработки. Сеточные ячейки поверхности
не описывают непросмотренное свободное пространство.

## Воспроизведение и самостоятельное использование

```bash
cd /home/arthur-u/uirs/research-lab
python3 scripts/lab_queue.py configs/lab/aws-bookstore-reference-pilot.json --execute
PYTHONPATH=. MPLCONFIGDIR=.lab/cache/matplotlib \
  .lab/envs/cpu-geometry/bin/python scripts/lab_compare_dominating_views.py \
  .lab/queue/aws-bookstore-reference-pilot/attempt-*/capture \
  docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/dominating-views
```

Самостоятельный вызов после загрузки собственного списка `RgbdView`:

```python
from uirs.research.dominating_views import (
    visible_voxels, voxel_overlap_graph, dominating_views,
)

voxels = {view.name: visible_voxels(view, voxel_m=0.3, pixel_stride=4)
          for view in reference_views}
graph = voxel_overlap_graph(voxels, threshold=0.03)
selected_ids = dominating_views(graph)
```

`reference_views` должен содержать RGB, метрическую глубину, `K` и
метрическую `T_world_optical`; при другом источнике поз и масштаба это
следует декларировать отдельно. Загрузка сохранённого формата реализована в
`scripts/lab_compare_dominating_views.py:load_views`.
