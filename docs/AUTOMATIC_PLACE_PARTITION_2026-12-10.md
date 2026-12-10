# Автоматические гипотезы областей на пяти готовых мирах

## Научная постановка и границы воспроизведения

[Blanco и соавторы, *Subjective Local Maps for Hybrid Metric-Topological
SLAM*](https://ingmec.ual.es/~jlblanco/papers/blanco2008slm_draft.pdf)
разбивают взвешенный граф **последовательных наблюдений** рекурсивным
Normalized Cut; группы становятся локальными метрическими картами.
Их Sensed Space Overlap учитывает неопределённость поз и наблюдений.
Здесь воспроизведён **только принцип spectral bisection**: весом служит
IoU наблюдённых RGB-D вокселей без вероятностной модели. Авторская
реализация выбирает порог собственной моды по среднему значению; наш
малый эксперимент перебирает возможные пороги и вычисляет точный Ncut.
Это вариант метода, а не паритет с авторским кодом.

[Thrun, *Learning Metric-Topological Maps*](https://www.cs.cmu.edu/~thrun/papers/thrun.map_learning.html)
формирует топологические области поверх метрической grid-карты.
Наш геометрический контроль использует тот же тип входа, но иное простое
правило: ядра с достаточным просветом и многоточечный обход свободной
сетки. Это не воспроизведение алгоритма Thrun. [LiteVLoc](https://github.com/RPL-CS-UCL/litevloc_code)
разделяет граф для планирования и граф для визуальной локализации;
имеет самостоятельную авторскую реализацию. [OpenNavMap](https://rpl-cs-ucl.github.io/OpenNavMap_page/)
строит многосессионную топометрическую карту из фотографий и связей.
Их процедуры слияния сессий, локальной метрической оценки и обучения
здесь ещё не запускались.

## Реализованные варианты

[`uirs/maps/place_partition.py`](../uirs/maps/place_partition.py) содержит
две независимые операции.

1. **Геометрия:** для допустимого центра базы считаем евклидов просвет
   `d(x)` до unknown или препятствия. Компоненты множества
   `{x: d(x)≥0,75 м}` размером от десяти клеток — ядра. Многоточечный BFS
   назначает остальные допустимые клетки ближайшему ядру по 4-связному
   пути. Компоненты без ядра сохраняются как отдельные фрагменты, а не
   объявляются обследованным помещением. Общая граница областей даёт
   **кандидатный**, не физически подтверждённый контакт.
2. **Наблюдения:** для матрицы `W∈R^(N×N)` используем
   `Ncut(A,B)=cut(A,B)/assoc(A,V)+cut(A,B)/assoc(B,V)` и вторую собственную
   моду нормированного лапласиана. Рекурсия принимает разрез при
   `Ncut<τ` и не менее двух кадров в группе. Три заранее показанных
   порога `τ=0,2/0,35/0,5` — исследование чувствительности, не настройка
   на query.

В обоих вариантах истинные позы использовались **только при прежнем
построении RGB-D occupancy/IoU**, а не в RGB-only локализаторе. Необследованные
клетки имеют метку ноль. Геометрическая область не обязана совпадать с
визуально различимым местом. Контакт двух областей нельзя использовать
как подтверждённый маршрут youBot.

## Результаты

| Мир | Геометрические области | Из них без ядра | Кандидатные контакты |
|---|---:|---:|---:|
| Bookstore | 17 | 14 | 2 |
| Hospital | 12 | 8 | 0 |
| Clearpath Office | 5 | 1 | 5 |
| 3DGEMS Office Small | 13 | 10 | 1 |
| Small Warehouse | 16 | 12 | 4 |

На четырёхкадровых картах много мелких фрагментов: это прежде всего
недостаточная съёмка и unknown, а не доказательство существования стольких
реальных мест. Hospital не имеет ни одного контакта между выделенными
областями, поэтому этот пилот не даёт навигационного графа. На Bookstore
часть крупных регионов геометрически осмысленна, но 14 фрагментов без ядра
показывают, что карта пока слишком разрежена для устойчивой сегментации.

![Bookstore: области и контакты](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/place-partition/regions.png)

На 16 reference-наблюдениях Bookstore рекурсивный Ncut по RGB-D IoU дал
2, 3 и 5 групп при `τ=0,2/0,35/0,5`. Диагностическое сравнение с четырьмя
заранее именованными точками съёмки (Adjusted Rand Index) дало
`−0,042/−0,091/−0,111`. Это **отрицательный результат** для отождествления
групп перекрытия с физическими местами: разные направления с одной позиции
нередко расходятся по разным группам. ARI приведён только после построения
групп и не использовался при выборе порогов.

![Bookstore: IoU и группы Ncut](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/place-partition/observation-partitions.png)

Машиночитаемые `regions.npz`, `regions.json`,
`observation-partitions.json` и изображения находятся в
`docs/lab_evidence/2026-12-10/scenes/<сцена>/place-partition/`.
`regions.npz` содержит 2D-метки, ядра, просвет, исходное состояние сетки,
разрешение и начало координат; JSON хранит центры, границы, площади и
контакты с `verification=candidate_shared_grid_boundary`. Это заготовка
локальных подмоделей, не завершённая топометрическая карта.

## Воспроизведение

```bash
cd /home/arthur-u/uirs/research-lab
PYTHONPATH=. MPLCONFIGDIR=.lab/cache/matplotlib \
  .lab/envs/cpu-geometry/bin/python scripts/lab_partition_places.py \
  docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/free-space/free_space2d.npz \
  docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/place-partition \
  --overlap docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/dominating-views/voxel_iou.npz
PYTHONPATH=. .lab/envs/cpu-geometry/bin/python \
  examples/library/partition_observed_space.py \
  docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/free-space/free_space2d.npz
```

Следующий проверяемый шаг: увеличить плотность допустимых камерных поз,
сравнить сегментацию с collision-контролем и оценить локализацию на
новых независимых проходах. Open3D не читает DAE напрямую; отдельный
экспорт оригинальных collision-мешей через Assimp описан ниже.

## Проверка привязки reference-наблюдений к найденным областям

После отдельного [collision-контроля](COLLISION_FREE_SPACE_CONTROL_2026-12-10.md)
проверена возможность автоматически связать 16 исходных камер Bookstore с
ближайшей допустимой областью. Привязка разрешается только на расстоянии
≤0,5 м от клетки области; это диагностический предел, а не оптимизированный
порог локализации. Все четыре направления одной точки имеют одинаковую XY.

| Исходная точка | Расстояние до ближайшей области | Привязка | Пересечение расширенной collision-маски |
|---|---:|---|---|
| `desk` | 0,177 м | область 1 | да |
| `south` | 0,177 м | область 1 | нет |
| `east` | 0,637 м | отказ | да |
| `west` | 0,884 м | отказ | да |

Назначены только 8/16 кадров, причём все одной области. Следовательно,
текущая автоматическая карта **не может** служить честной основой для
совместного отбора ракурсов по пространственному представительству:
принудительное назначение `east`/`west` создало бы фиктивные места.
Collision-конфликт — статический скрининг, а не доказанное столкновение
youBot. При отборе новых позиций нужны дополнительные наблюдения и
физическая проверка, прежде чем сравнивать качество локализации.

![Bookstore: назначенные и неизвестные reference-позиции](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/observation-region-assignment/observation-assignment.png)

[`observation-assignment.json`](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/observation-region-assignment/observation-assignment.json)
хранит отдельные расстояния и статусы всех камер. Импортируемая операция
`assign_positions_to_regions()` возвращает нулевой ID при отказе.

```bash
PYTHONPATH=. MPLCONFIGDIR=.lab/cache/matplotlib \
  .lab/envs/cpu-geometry/bin/python scripts/lab_assign_observations_to_regions.py \
  .lab/queue/aws-bookstore-reference-pilot/attempt-1796837299753735673/capture \
  docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/free-space/free_space2d.npz \
  docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/place-partition/regions.npz \
  docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/observation-region-assignment \
  --collision docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/collision-control/collision-comparison.npz
```
