# Плотная съёмка и геометрические графы Small House

Продолжение с `24a7b28`. Это отдельный геометрический опыт в западной части
дома, а не новый независимый тест топологической локализации по всему дому.
Сохранены исходные capture и результаты в `.lab`; исторические опыты не
перезапускались. Системный раздел перед загрузками имел ≈792 ГБ свободно;
лабораторная очередь учитывала лимит 400 ГБ и резерв 30 ГБ.

## Входы и постановка

Управляемая `FreeCamera` собрала 4×4 позиции с шагом 0,20 м, двумя высотами
0,85/1,35 м и чередующимся yaw ±0,07 рад: всего **32 RGB-D вида** 400×300.
Все виды имеют `rgb_std` 36,68–59,39 и долю корректной глубины 0,526–0,800.
Глубина и `T_world_optical` лежат только в capture/evaluation; файлы
[RGB-манифеста](../configs/scenarios/house-camera-dense-geometry-rgb.json)
передают методам лишь изображения и SHA256. Позиции FreeCamera не доказывают
проходимость для youBot. Сетка намеренно содержит короткие базисы и
значительное перекрытие; она не отражает типичный маршрут робота.

Команды воспроизведения новых данных и RGB-only SfM:

```bash
python3 scripts/lab_queue.py configs/lab/house-camera-dense-check.json --execute
python3 scripts/lab_queue.py configs/lab/house-dense-sfm-check.json --execute
```

PyCOLMAP с фиксированной `K`, 4096 SIFT признаками и Bundle Adjustment
зарегистрировал **32/32** вида в одной компоненте, сохранил **686** 3D-точек;
средняя ошибка репроекции модели — **1,119 px**. Это прогресс относительно
шестикадрового пилота (0/6), но не доказательство точных поз. При проверке
относительно GT с фиксированным корневым направлением оптимальный
положительный масштаб обнулился; медианная ошибка ориентации 16,95°.
Отдельное свободное Sim(3)-выравнивание *только центров* даёт медиану
≈0,074 м, но после него ориентации отличаются ≈174°: центры и направления
несогласованны. Требуется отдельная диагностика pose convention, структуры
сцены и SfM; до неё нельзя приводить красивую ошибку центров как качество
восстановления полных поз. [Полная оценка](lab_evidence/2026-12-01/dense-geometry/pycolmap-evaluation.json).

## Два разных геометрических графа

`uirs.research.geometric_graph.covisibility_edges` строит ребро `(i,j)` с
весом `|P_i ∩ P_j|`, где `P_i` — множество ID 3D-точек, наблюдаемых на кадре
`i`. Из реальной PyCOLMAP-модели получено 496/496 рёбер при пороге 3 общие
точки, медианный вес 26 (диапазон 3–102). Полная связность отражает сильное
перекрытие этой локальной сетки и не переносится на карту всего дома.

Второй граф построен из заранее заданных 64 горизонтальных, вертикальных и
межвысотных пар. SIFT + взаимная ratio-проверка даёт соответствия; PoseLib
оценивает `R,t` из `x₂ᵀ[t]×Rx₁=0` и RANSAC. У RGB-only переноса неизвестен
масштаб, поэтому проверяется направление. **64/64** пары оценены;
медианы: 53 исходных соответствия, 42 инлайера, 0,338° ошибки вращения и
2,008° ошибки направления переноса. GT открывается только после записи
RGB-only графа. Соседние ракурсы с высокой текстурой делают этот результат
локальным, а не оценкой робота во всём доме.

```bash
.lab/envs/cpu-geometry/bin/python scripts/lab_colmap_covisibility.py \
  --reconstruction .lab/queue/house-dense-pycolmap/attempt-1796067611487531036/artifacts \
  --rgb configs/scenarios/house-camera-dense-geometry-rgb.json \
  --output .lab/results/house-dense-covisibility --min-shared 3
.lab/envs/pose-solvers/bin/python scripts/lab_pose_pair_graph.py \
  --rgb configs/scenarios/house-camera-dense-geometry-rgb.json \
  --camera .lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture/camera.json \
  --pairs configs/scenarios/house-camera-dense-pairs.json \
  --output .lab/results/house-dense-poselib-graph
.lab/envs/cpu-geometry/bin/python scripts/lab_visualize_geometric_graph.py \
  --graph .lab/results/house-dense-poselib-graph/pose-edge-graph.json \
  --capture .lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture \
  --output .lab/results/house-dense-poselib-evaluation
```

[Граф общих 3D-точек](lab_evidence/2026-12-01/dense-geometry/covisibility.json),
[граф оценённых поз](lab_evidence/2026-12-01/dense-geometry/pose-edge-graph.json),
[оценка рёбер](lab_evidence/2026-12-01/dense-geometry/pose-edge-evaluation.json).
В `LayeredMap` v2 теперь допустимы именованные `geometric_graphs`: узлы
проверяются по ID наблюдений, а не мест; эти рёбра не попадают в физический
маршрут. Связь между сеткой камер и физическим местом «west» требует
отдельного authoring-шага и не подменяется сходством кадров.

![Позиции камер и оценённые рёбра](lab_evidence/2026-12-01/dense-geometry/geometric-graph.png)

## Новые методы и самостоятельный запуск

`uirs.methods.neural_multiview` выделяет `reconstruct_mapanything` и
`reconstruct_mast3r` с явными RGB-путями, ID, output, source, weights и
настройками. MapAnything — feed-forward multiview без поданных K/depth/GT;
MASt3R — попарные pointmaps и DUSt3R global point-cloud alignment, **не**
полный MASt3R-SfM. Пример MapAnything через безопасную очередь:

```bash
python3 scripts/lab_queue.py configs/lab/house-mapanything-adapter-check.json --execute
```

После переноса запуска в существующий GPU-контейнер MapAnything успешно
обработал прежние 6 RGB-кадров за 29,6 с, сохранил 6 поз и point/depth
предсказания; пик выделенной CUDA-памяти PyTorch ≈2,49 ГБ. Веса не
дублировались. MASt3R адаптер имеет тот же явный API и проверку входов, но
полный повторный запуск после сбоя компьютера **не подтверждён**.

Пример самостоятельного вызова адаптера (исполнять только после диагностики
GPU; `output` должен быть новым каталогом, пути к весам указывают на
существующее хранилище):

```python
from pathlib import Path
from uirs.methods.neural_multiview import NeuralOptions, reconstruct_mast3r

images = ["/absolute/first.png", "/absolute/second.png"]
ids = ["first", "second"]
output = Path("/absolute/new-mast3r-result")
output.mkdir()
result = reconstruct_mast3r(
    images, ids, output,
    source=Path("/home/arthur-u/workbench/model-lab/mast3r"),
    weights=Path("/home/arthur-u/workbench/model-lab/weights/mast3r"),
    options=NeuralOptions(image_size=512, max_views=8),
)
print(result["poses"])
```

Для MapAnything достаточно заменить функцию на `reconstruct_mapanything`,
source на `.../map-anything`, weights на `.../mapanything-v1`, а image_size
на 280. Оба вызова пишут геометрию по ID и возвращают provenance; их нельзя
запускать одновременно на этой 8-ГБ видеокарте.

Также практическая проверка на реальных кадрах: PoseLib 2.0.5 (64 пары),
Kornia LoFTR Indoor (534 соответствия на одной паре), DISK Depth (348
конечных 128-мерных признаков на одном кадре). Последние два результата —
функциональные проверки, не рейтинг моделей. Изолированное окружение PoseLib
`.lab/envs/pose-solvers`; Kornia использует существующее CPU-окружение
`.lab/envs/local-matching`. [SHA256 и лицензии checkpoint](lab_evidence/2026-12-01/dense-geometry/new-model-assets.json),
[результат Kornia](lab_evidence/2026-12-01/dense-geometry/kornia-result.json),
[реестр инструментов](../configs/lab/tools-manifest.json). Официальные
описания: [PoseLib](https://github.com/PoseLib/PoseLib),
[LoFTR](https://kornia.readthedocs.io/en/latest/models/loftr.html),
[DISK](https://kornia.readthedocs.io/en/stable/feature.local_features.html).

```bash
.lab/envs/local-matching/bin/python scripts/lab_kornia_candidates.py \
  --rgb configs/scenarios/house-camera-dense-geometry-rgb.json \
  --first grid_h0_r0_c0 --second grid_h0_r0_c1 \
  --output .lab/results/my-kornia-check
```

## Прерванный MASt3R и безопасное продолжение

Во время MASt3R запуска (старт 02:47:56 +07) компьютер завис и был
перезагружен. Последняя запись ядра перед обрывом предыдущего журнала:
`2026-12-01 02:50:54 NVRM: nvAssertFailedNoLog` драйвера NVIDIA. OOM-записей
в доступном журнале нет. Лабораторный profiler видел до 3,67 ГБ занятой
VRAM, но его RSS относится к клиенту Podman и **не измеряет RAM Python внутри
контейнера**. Причинность между MASt3R, драйвером и зависанием не доказана.
Checkpoint отмечен `interrupted_after_host_reboot`; GPU-контейнер остановлен,
MASt3R повторно не запускается. Прежде чем возобновлять его, нужны точный
container RSS/cgroup мониторинг и отдельная диагностика драйвера. Новый
набор данных и CPU-графы сохранены без повреждения.

## Завершение CPU-этапа: согласование вращений и отрицательный SfM-результат

`uirs.methods.rotation_graph.average_rotations` принимает только относительные
вращения рёбер RGB-графа. Для ребра `i→j` матрица `R_ji` переводит координаты
камеры `i` в `j`. Оцениваются `R_i` (камера→общая система) из
`min Σ_{e,k} ρ(Log(R_jiᵀ R_jᵀ R_i)_k²)` с закреплённым `R_0=I`;
покомпонентная функция потерь Huber ослабляет влияние несогласованных
циклов. Граф должен быть связным.
Алгоритм не знает масштаба, координат камер, глубины и GT, поэтому не
восстанавливает положения. Список пар заранее задаёт экспериментальную
выборку, не физическую карту проходимости.

На 64 PoseLib-рёбрах получены 32 ориентации; медианный остаток ребра 0,411°,
максимальный 6,517°. После фиксации глобального поворота **только при
оценке** по первой GT-камере медианная ошибка ориентации равна **0,603°**,
максимальная 2,597°. Это локальная сетка с короткими базисами. Результат не
доказывает качество трансляций, большого маршрута или робота. Пробная
оценка положений из одних направлений переноса оказалась плохо обусловленной:
для каждого ребра неизвестен отдельный масштаб. Она не оформлена как метод
и не включена в граф ориентаций.

```bash
.lab/envs/cpu-geometry/bin/python scripts/lab_average_rotation_graph.py \
  --graph docs/lab_evidence/2026-12-01/dense-geometry/pose-edge-graph.json \
  --output .lab/results/my-rotation-graph
.lab/envs/cpu-geometry/bin/python scripts/lab_evaluate_rotation_graph.py \
  --rotations .lab/results/my-rotation-graph/rotation-graph.json \
  --capture .lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture \
  --output .lab/results/my-rotation-evaluation
```

[RGB-оценки вращений](lab_evidence/2026-12-01/dense-geometry/rotation-graph.json),
[отдельная GT-оценка](lab_evidence/2026-12-01/dense-geometry/rotation-evaluation.json).

![Ошибки ориентаций](lab_evidence/2026-12-01/dense-geometry/rotation-errors.png)

Для PyCOLMAP дополнительный тест выравнивает все 32 центра одной собственной
Sim(3): масштаб 0,09993, медиана ошибки центров 0,07375 м. Однако та же
матрица поворота оставляет медианную ошибку ориентации **174,53°**. Проверка
отдельных соседних пар также выявила расхождение направлений переноса с
PoseLib и GT. Значит, малая ошибка центров после свободного выравнивания и
1,119 px внутренней репроекции здесь не подтверждают правильную метрическую
реконструкцию. Причину (геометрическая неоднозначность, конфигурация SfM,
условные системы координат) этот опыт не устанавливает; исправлять COLMAP
ценой подгонки к GT на данном этапе не требуется.

```bash
.lab/envs/cpu-geometry/bin/python scripts/lab_evaluate_sim3_poses.py \
  --estimates .lab/queue/house-dense-pycolmap/attempt-1796067611487531036/artifacts/estimates-no-GT.json \
  --capture .lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture \
  --rgb configs/scenarios/house-camera-dense-geometry-rgb.json \
  --output .lab/results/my-pycolmap-sim3
```

[Числа по всем кадрам](lab_evidence/2026-12-01/dense-geometry/pycolmap-sim3-evaluation.json).

![Центры и ошибки полных поз PyCOLMAP](lab_evidence/2026-12-01/dense-geometry/pycolmap-aligned-poses.png)

Форматы остаются раздельными: `pose-edge-graph.json` содержит RGB-измерения
пар; `rotation-graph.json` содержит оценки ориентаций узлов и ссылается на
исходный граф; `evaluation.json` хранит GT-метрики после оценки. Узлы этих
файлов — ID **наблюдений**, а не топологических мест. Только первый граф
содержит рёбра, пригодные для слоя `geometric_graphs` LayeredMap v2.

Проверка кода без GPU выполняется в двух окружениях, так как PoseLib не
установлен в `cpu-geometry`, а SciPy отсутствует в `pose-solvers`:

```bash
PYTHONPATH=.lab/envs/test-tools/lib/python3.12/site-packages \
  .lab/envs/cpu-geometry/bin/python -m pytest -q \
  tests/test_rotation_graph.py tests/test_sim3_alignment.py \
  tests/test_geometric_graph.py tests/test_layered_map.py \
  tests/test_layered_replay.py tests/test_neural_multiview.py \
  tests/test_reconstruction_names.py tests/test_house_camera.py
.lab/envs/pose-solvers/bin/python -m pytest -q tests/test_poselib_pose.py
```
