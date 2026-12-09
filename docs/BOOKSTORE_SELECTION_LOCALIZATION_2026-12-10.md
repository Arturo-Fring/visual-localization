# Независимая локализация после сокращения Bookstore reference-карты

Пилот 2026-12-10 продолжает [отбор Dominating Set](DOMINATING_SET_BOOKSTORE_2026-12-10.md).
Все наборы и пороги сохранены в коммите `956bf82` **до** съёмки query.
Ни выбор кадров, ни пороги не изменялись по результатам query.

## Разделение данных и вычисления

- `reference`: 16 RGB-D кадров, четыре заранее названные области и четыре
  направления с каждой точки. Сенсорная глубина и истинные позы доступны
  только геометрическим способам построения карты.
- `query`: отдельный запуск Gazebo с 16 кадрами; точки смещены на
  `(0,22, -0,18) м`, направление на `+0,11 рад`. Побайтовых совпадений RGB
  между сессиями нет. Это независимая запись, но **не независимый маршрут**:
  геометрические изменения малы, освещение не менялось.
- RGB-кодировщики CosPlace и EigenPlaces получают только изображения и
  непрозрачные ID. Метки мест находятся отдельно в `evaluation/labels.json`.
  Истинные позы/depth не передаются VPR. Оба CPU-кодировщика используют
  ранее установленные веса, новых моделей не скачивали.
- Для каждой карты место оценивается максимальным cosine по выбранным
  эталонам этого места. Если все его кадры удалены, все query этого места
  учитываются как ошибки. Top-K делится на полные 16 query, а не только на
  оставшиеся классы. Четыре места имеют по четыре query.

Сравниваются Dominating Set, Maximum Coverage наблюдаемых поверхностных
вокселей, равномерный отбор по порядку reference и пять случайных seed.
Для каждого порога графа применяется **одинаковый бюджет кадров**.
Сравнение с полным набором из 16 — отдельная верхняя контрольная строка.
Никакая модель не использует GT query для ранжирования.

| Бюджет | Метод | CosPlace Top-1 | EigenPlaces Top-1 | Места без эталона |
|---:|---|---:|---:|---|
| 16 | все reference | 14/16 | 14/16 | нет |
| 6 | Dominating Set, IoU 0,03 | 8/16 | 8/16 | `west` |
| 6 | Maximum Coverage | 6/16 | 7/16 | `east`, `west` |
| 6 | равномерный | 8/16 | 9/16 | нет |
| 6 | случайный, 5 seed (диапазон) | 7–9/16 | 6–10/16 | зависит от seed |
| 12 | Dominating Set, IoU 0,20 | 12/16 | 11/16 | нет |
| 12 | Maximum Coverage | 12/16 | 12/16 | нет |
| 12 | равномерный | 12/16 | 11/16 | нет |

При шести кадрах геометрический Dominating Set выбрал четыре ракурса
`desk`, один `east`, один `south` и ни одного `west`. Он формально
доминирует весь reference-граф при низком IoU-пороге, но не сохраняет
представительство всех мест. Maximum Coverage ещё сильнее концентрирует
кадры на покрытии поверхности и пропускает два места. Это отрицательный
результат для прямого использования обоих критериев как единственного
правила сокращения визуальной карты. Не следует подбирать порог IoU на
этих 16 query или объявлять победителя по одной сцене.

![Top-1 при равных бюджетах](lab_evidence/2026-12-10/scenes/aws-bookstore-selection-query/top1-vs-budget.png)

[Полные численные результаты](lab_evidence/2026-12-10/scenes/aws-bookstore-selection-query/results.json)
содержат Top-1/3/5, распределение эталонов, матрицы ошибок и отдельные
сохранённые наборы для всех порогов и seed. Рядом сохранены компактные
матрицы дескрипторов `.npy`, метаданные весов, RGB-индексы и отдельные
оценочные метки. Контактный лист новых кадров:
[query](lab_evidence/2026-12-10/scenes/aws-bookstore-query/rgb-contact.png).

Ограничения: четыре семантические области назначены пилотным положениям
камер вручную; это не автоматическое формирование узлов. Некоторые
reference-камеры расположены близко к предметам. Для исследования
достаточности карты нужны дополнительные физически допустимые позиции,
разные проходы, освещение и сцены; calibration/test здесь не создавались.

## Воспроизведение

```bash
cd /home/arthur-u/uirs/research-lab
python3 scripts/lab_queue.py configs/lab/aws-bookstore-query-pilot.json --execute
python3 scripts/lab_index_bookstore_splits.py \
  .lab/queue/aws-bookstore-reference-pilot/attempt-*/capture \
  .lab/queue/aws-bookstore-query-pilot/attempt-*/capture \
  .lab/datasets/aws-bookstore-v1 .lab/evaluation/aws-bookstore-v1
.lab/envs/local-matching/bin/python scripts/lab_vpr_descriptors.py \
  --dataset .lab/datasets/aws-bookstore-v1 --model cosplace \
  --output .lab/features/aws-bookstore-v1/cosplace --splits reference query
.lab/envs/local-matching/bin/python scripts/lab_vpr_descriptors.py \
  --dataset .lab/datasets/aws-bookstore-v1 --model eigenplaces \
  --output .lab/features/aws-bookstore-v1/eigenplaces --splits reference query
PYTHONPATH=. MPLCONFIGDIR=.lab/cache/matplotlib \
  .lab/envs/cpu-geometry/bin/python scripts/lab_evaluate_bookstore_selection.py
```
