# Карта исследовательских исходников

Актуально для ветки `codex/research-lab-2026-11-29`. Каталоги отражают уже
используемые границы, а не окончательную архитектуру локализатора. Старые
импорты из `uirs.research` и `uirs.methods` сохранены для воспроизведения
экспериментов; новые компоненты добавляются по мере реального использования.

| Назначение | Основные файлы | С чего начать |
|---|---|---|
| Модели и признаки | `uirs/models/kornia_features.py`, `uirs/models/moge2_onnx.py`, `uirs/models/maniqa_local.py`, `uirs/methods/local_features.py`, `uirs/methods/vpr.py`, `uirs/methods/neural_multiview.py` | Пример LoFTR/DISK ниже; `examples/library/moge2_onnx_cpu.py` для pointmap и нормалей; `examples/library/maniqa_cpu.py` для качества и ViT-токенов |
| Математические методы локализации | `uirs/methods/sequence_inference.py`, `uirs/methods/topological_fusion.py`, `uirs/methods/subsequence_dtw.py`, `uirs/methods/open_set.py` | `uirs/workflows/sequence_localization.py`; `examples/library/compare_loop_house_route_sequence.py` для роботных RGB; `examples/library/compare_open_set_c1.py` для правил отказа |
| Геометрия и позы | `uirs/geometry/triangulation.py`, `uirs/geometry/tracks.py`, `uirs/geometry/pose_edges.py`, `uirs/geometry/camera_frames.py`, `uirs/research/rgbd.py`, `uirs/methods/camera_pose.py`, `uirs/methods/poselib_pose.py`, `uirs/methods/multiview.py` | `examples/library/evaluate_saved_triangulation.py`, `examples/library/match_pose.py` |
| Оптимизация | `uirs/geometry/bundle_adjustment.py`, `uirs/methods/rotation_graph.py`, `uirs/research/pose_map.py`, `uirs/research/pose_optimization.py` | `tests/test_triangulation_bundle.py`, `scripts/lab_optimize_poses.py` |
| Карты и маршруты | `uirs/topology.py`, `uirs/research/layered_map.py`, `uirs/maps/rgbd_surfaces.py`, `uirs/maps/occupancy.py`, `uirs/maps/free_space.py`, `uirs/maps/local_submaps.py`, `uirs/maps/directed_places.py`, `uirs/place_materials.py` | [RGB-D карта свободного пространства](FREE_SPACE_PILOT_2026-12-10.md), `scripts/lab_build_free_space.py`, `examples/library/build_rgbd_maps.py`, `examples/library/inspect_map.py` |
| Графы наблюдений и Keyviews | `uirs/research/geometric_graph.py`, `uirs/research/keyviews.py`, `uirs/research/view_selection.py`, `uirs/research/dominating_views.py`, `uirs/research/place_discovery.py` | `examples/library/select_dominating_views.py` для RGB-D вокселей; `examples/library/select_keyviews.py`, `examples/library/discover_places.py` |
| Датасеты и наблюдения | `uirs/datasets/rgb_images.py`, `uirs/datasets/loop_house_capture.py`, `uirs/research/sequences.py`, `uirs/recordings.py` | `examples/library/audit_loop_house_captures.py` для нового RGB-D набора; `examples/library/match_pose.py` для пары RGB |
| Симуляция и планирование съёмки | `uirs/research/free_camera.py`, `uirs/research/route_control.py`, `uirs/research/view_planning.py`, `uirs/research/scene_catalog.py`, `uirs/research/loop_house_world.py`, `uirs/research/loop_house_dataset.py`, `scripts/lab_house_camera.py`, `scripts/lab_house_route.py` | [Каталог готовых сцен](SCENE_CATALOG.md), `scripts/lab_catalog_worlds.py`, `scripts/lab_prepare_legacy_world.py`, `scripts/lab_prepare_clearpath_office.py`, `scripts/lab_scene_preview.py`; `examples/library/replay_limited_survey.py` |
| Оценка | `uirs/evaluation/place_retrieval.py`, `uirs/research/evaluation.py`, `uirs/research/sim3_alignment.py`, `scripts/lab_evaluate_rotation_graph.py` | [Независимая оценка сокращения Bookstore-карты](BOOKSTORE_SELECTION_LOCALIZATION_2026-12-10.md), `scripts/lab_evaluate_bookstore_selection.py`; `examples/library/diagnose_loop_house_vpr.py` |
| Визуализация | `uirs/visualization/place_graphs.py`, `scripts/lab_visualize_geometric_graph.py`, `scripts/lab_sequence_figures.py` | Сохранённые рисунки в `docs/lab_evidence/` |
| Workflow и CLI | `uirs/workflows/map_selection_study.py`, `uirs/workflows/pose_pair_graph.py`, `uirs/workflows/reconstruction.py`, `uirs/workflows/camera_capture.py`, `uirs/workflows/image_descriptors.py`, `uirs/workflows/sequence_localization.py`; `scripts/lab_*.py` | `examples/library/compare_reference_maps.py` либо импортировать функцию Workflow |

`RgbObservation` хранит только ID, путь и SHA256 RGB. Глубина и GT остаются
отдельно. `RelativePoseEdge.T_second_first` переводит координаты первой
камеры во вторую. `translation_scale="unknown"` означает условную длину
переноса из RGB; такой граф допустим для согласования **вращений**, но
метрические `pose_map` и PGO его отвергают. Метрический `T_world_camera`
или `T_component_camera` переводит координаты камеры в указанную систему;
метры возможны лишь при метрических входах. Узлы графов совместной видимости
и поз — ID наблюдений, узлы физической карты — ID мест.

## Короткие запускаемые примеры

Из корня репозитория:

```bash
python3 examples/library/inspect_map.py
python3 examples/library/select_keyviews.py --budget 4
.lab/envs/pose-solvers/bin/python examples/library/match_pose.py \
  --camera .lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture/camera.json
```

Первый пример читает существующий LayeredMap и показывает места, физические
переходы и наблюдения. Второй строит соседства из сохранённого SfM-графа и
выбирает Keyviews: плотный пилотный граф полностью покрывается одним видом,
что не означает достаточности одного вида для локализации. Третий загружает
два RGB-файла с проверкой SHA256, извлекает SIFT, выполняет matching и
оценивает относительную позу PoseLib без GT. Файлы `.lab` локальны и не входят
в Git; при переносе проекта задайте свои пути.

Новый граф общих 3D-точек можно создать без запуска SfM, если уже есть
треки ориентиров по кадрам:

```python
from uirs.research.geometric_graph import covisibility_edges

tracks = {"view_a": [1, 2, 3], "view_b": [2, 3, 4], "view_c": [9]}
edges = covisibility_edges(tracks, min_shared=2)
# Результат: [{'source': 'view_a', 'target': 'view_b', 'shared_points': 2}]
```

Тот же `RgbObservation` принимает поле `rgb_sha256` слоя карты или `sha256`
сценария съёмки. Для LoFTR и DISK в отдельном CPU-окружении:

```python
from uirs.datasets.rgb_images import RgbObservation
from uirs.models.kornia_features import match_loftr, extract_disk

first = RgbObservation.from_mapping(first_row).load(resize=(320, 240))
second = RgbObservation.from_mapping(second_row).load(resize=(320, 240))
matches = match_loftr(first, second)          # точки N×2 в пикселях
features = extract_disk(first, max_features=512)  # точки N×2, дескрипторы N×128
```

`first_row` и `second_row` берутся из
`configs/scenarios/house-camera-dense-geometry-rgb.json`. Вызов без модели
использует сохранённые официальные веса Kornia; модели можно передать явно,
например для контроля версии или теста. Проверочный CLI остаётся в
`scripts/lab_kornia_candidates.py`.

Для собственного RGB-графа пар импортируйте
`uirs.workflows.pose_pair_graph.build_pose_pair_graph(rows, camera, pairs)`;
`rows` — список RGB-записей, `camera` — словарь с K/width/height, `pairs` —
список пар ID. `uirs.workflows.reconstruction.reconstruct_rgb` проверяет
SHA256 и выбирает конкретный адаптер без чтения GT/depth. Для PyCOLMAP
самостоятельная точка входа —
`uirs.methods.multiview.reconstruct_pycolmap(images, ids, output, camera,
ColmapOptions(...))`. Для MASt3R и MapAnything — отдельные функции
`uirs.methods.neural_multiview.reconstruct_mast3r` и
`reconstruct_mapanything`, пример и ограничения в
`docs/DENSE_GEOMETRY_2026-12-01.md`. Тяжёлые GPU-вызовы пока не повторять.

Пример самостоятельного CPU-вызова PyCOLMAP (создаёт **новую** реконструкцию;
для просмотра уже сохранённого результата используйте документы этапа):

```python
import json
from pathlib import Path
from uirs.methods.multiview import ColmapOptions
from uirs.workflows.reconstruction import reconstruct_rgb

rows = json.loads(Path("configs/scenarios/house-camera-dense-geometry-rgb.json").read_text())
camera = json.loads(Path(".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture/camera.json").read_text())
output = Path(".lab/results/my-new-pycolmap")
output.mkdir(parents=True, exist_ok=False)
result = reconstruct_rgb("pycolmap", rows, output, camera=camera,
                         colmap_options=ColmapOptions(max_num_features=4096))
```

Для оптимизации RGB-графа без масштаба сначала преобразуйте его рёбра в
SO(3)-измерения через `rotation_edges_from_graph`, затем вызовите
`average_rotations`; готовый CLI и оценка по GT приведены в
`docs/DENSE_GEOMETRY_2026-12-01.md`. Метрический PGO принимает только рёбра
с `translation_scale="metric"`.

`FreeCamera.spawn(settings)` работает только внутри уже запущенного Gazebo и
инициализированного ROS. Камера создаёт собственную виртуальную модель;
`close()` освобождает подписки и удаляет именно её. `capture` возвращает
RGB/depth-сообщения и отдельно фактическую позу для оценки. Сценарий
`scripts/lab_house_camera.py` сохраняет сенсорные файлы в `views/`, а истинные
позы в `evaluation/` через импортируемый `camera_capture.save_view`; входы
RGB-методов не содержат GT. Перенос между link и optical системами вынесен
в `geometry.camera_frames.world_from_optical`. Новая логика проверена на
фальшивых ROS-сообщениях; Gazebo после зависания компьютера не перезапускался.

Новые рёбра обязаны явно содержать `translation_scale`. Исторические
метрические файлы без поля можно прочитать через
`RelativePoseEdge.from_mapping(row, legacy_metric=True)` только после
проверки происхождения файла. `build_pose_pair_graph` принимает либо
`feature_extractor` + `matcher` для SIFT/DISK/XFeat, либо `pair_matcher`
для прямого LoFTR; при изменении размера кадра масштабирует строки K и
передаёт оценщику согласованные пиксельные координаты. Имя нестандартного
matcher задаётся через `matcher_name` и сохраняется в метаданных.

Отбор по реальным SfM-точкам: `examples/library/select_landmark_keyviews.py`.
`greedy_landmark_cover(tracks, budget, saturation=1)` максимизирует число
уникальных наблюдаемых ориентиров; `saturation=2` поощряет два разных
ракурса каждого ориентира. ID точек действуют только внутри одной
реконструкции. Измерения и ограничения: `docs/LANDMARK_MATCHING_2026-12-02.md`.
CPU-пример графа LoFTR/OpenCV:
`examples/library/build_loftr_pose_graph.py`. Относительная глубина
Depth Anything V2 Small: `uirs/models/depth_anything.py` и
`scripts/lab_depth_anything_cpu.py`; она не имеет метрического масштаба.

Новые самостоятельные математические операции: `View(K, T_camera_world)`,
`project`, `triangulate_two`, `triangulate`, `ray_angle_degrees` и
`reprojection_errors` из `uirs.geometry.triangulation`; построение треков
по геометрически проверенным парам — `build_tracks`; малая BA —
`optimize_bundle`. В `View` хранится переход **из мировой системы в камеру**;
единица переноса совпадает с единицей исходных поз. Для BA фиксируются две
камеры, иначе свободный масштаб остаётся даже при метрическом исходнике.
Пример на сохранённых SfM-треках и ограничения —
`examples/library/evaluate_saved_triangulation.py` и
`docs/MULTIVIEW_MAP_SELECTION_2026-12-03.md`.

`select_reference_views` независимо реализует равномерный, случайный,
farthest-first, facility-location и пространственный/смешанный отбор.
`freeze_maps` использует только reference/validation, а
`evaluate_frozen_maps` — заранее зафиксированный выбор на query. Запуск
`examples/library/compare_reference_maps.py` сохраняет конфигурации до
чтения query, результаты и рисунки. Пространственные способы при создании
карты используют GT-позиции **только reference** и помечены отдельно.

## Пространственная карта, планирование и CPU-модель

`uirs.maps.rgbd_surfaces` создаёт облако RGB-D, интегрирует TSDF через
Open3D, извлекает mesh и вычисляет виртуальную глубину; `uirs.maps.occupancy`
хранит отдельно свободные и занятые воксели. Входные позы в пилоте
`examples/library/build_rgbd_maps.py` — GT симулятора, то есть это проверка
представления, а не реконструкция из RGB. Числа и ограничения:
`docs/SPATIAL_REPRESENTATIONS_2026-12-04.md`.

`uirs/maps/render_evaluation.py` и
`examples/library/evaluate_virtual_views.py` сравнивают проекцию
сохранённых облака и mesh на 24 отложенных видах; см.
`docs/VIRTUAL_VIEW_EVALUATION_2026-12-06.md`.
`uirs/maps/surfels.py` хранит ориентированные поверхностные диски;
`examples/library/build_surfel_map.py` строит карту и сравнивает радиусы
по 24 отложенным видам. Числа: `docs/SURFEL_MAP_2026-12-06.md`.
`uirs/maps/local_submaps.py` сохраняет и загружает группы RGB-D без
дублирования общих видов; `examples/library/persist_local_submaps.py`
показывает слияние и перекрытие. Числа:
`docs/LOCAL_SUBMAP_STORAGE_2026-12-06.md`.

`uirs/research/occupancy_information.py` оценивает первый неизвестный
воксель на луче. `examples/library/evaluate_next_view_proxies.py`
сопоставляет NBV, Fisher и occupancy-фронтир с фактическим приростом;
см. `docs/NEXT_VIEW_PROXY_GAIN_2026-12-06.md`.

`uirs.research.view_planning` выбирает следующую позу из конечного набора
методами uniform, Poisson, геометрического NBV и Fisher proxy. В
`examples/library/replay_camera_planning.py` будущая глубина открывается
только после выбора кадра; позиции кандидатов известны заранее и отмечены
как oracle. Сравнение при бюджете восемь кадров:
`docs/VIEW_PLANNING_REPLAY_2026-12-04.md`.

`uirs.models.moge2_onnx` принимает нормированный RGB 1×3×H×W и возвращает
четыре **сырых** выхода официального ONNX MoGe-2. Скрипт
`examples/library/moge2_onnx_cpu.py` ограничивает память, переиспользует
одну CPU-сессию и сохраняет pointmap и нормали. Pointmap нельзя считать
метрическим без авторского postprocessing. Команды, SHA и результаты:
`docs/MOGE2_ONNX_CPU_2026-12-04.md`.

`uirs.geometry.moge_postprocess` восстанавливает фокус, сдвиг Z,
метрическую глубину и точки из сохранённого raw pointmap; пример
`examples/library/evaluate_moge_geometry.py` оценивает восемь кадров без
повторного inference. Ошибка и ограничения: `docs/MOGE2_POSTPROCESS_2026-12-04.md`.
`uirs.maps.local_submaps.group_by_distance` разбивает метрические RGB-D
виды по радиусу и бюджету числа кадров; для каждой группы можно отдельно
вызывать `integrate_persistent_tsdf`. Проверка GPU на хосте описана в
`docs/GPU_MINIMAL_HOST_CHECK.md`.

Проверка постобработки MoGe против официальных функций:
`examples/library/check_moge_author_projection.py`. Новые веса и
первый CPU-forward Metric3D V2 ONNX: `docs/NEW_MODEL_ACQUISITION_2026-12-04.md`;
`examples/library/metric3d_onnx_cpu_probe.py`.
`examples/library/metric3d_onnx.py` использует импортируемый CPU-адаптер
`uirs/models/metric3d_onnx.py`; сохраняет depth, normals и confidence в NPZ.
Предобработка и метрический масштаб этой ONNX-конверсии ещё не валидированы.
`scripts/lab_register_download.py` создаёт центральную жёсткую ссылку
по SHA256, не копируя вес второй раз.
`examples/library/boq_cpu_descriptors.py` загружает авторский BoQ ResNet50
из локального файла, сохраняет восемь дескрипторов и матрицу сходства.
`uirs/models/boq_resnet50.py` и `examples/library/boq_resnet50.py`
позволяют независимо получать дескриптор своего RGB-файла.
`uirs/models/mixvpr_local.py` и `examples/library/mixvpr_cpu.py`
дают 512D-дескриптор и карту признаков ResNet50 для собственных RGB;
восьмикадровый CPU-опыт описан в `docs/MIXVPR_CPU_2026-12-06.md`.
`uirs/models/r2d2_local.py` и `examples/library/r2d2_pair_cpu.py`
извлекают локальные признаки R2D2 и плотные confidence, проверяют
соответствия и сохраняют пары; результаты — в `docs/R2D2_CPU_2026-12-07.md`.
`uirs/geometry/rgbd_lines.py` и `examples/library/limap_rgbd_lines.py`
поднимают LSD-сегменты по RGB-D глубине, создают LIMAP Line2d/Line3d и
сохраняют численные 2D/3D отрезки; см. `docs/LIMAP_RGBD_LINES_2026-12-07.md`.
`uirs/maps/overlap.py` и `examples/library/evaluate_bidirectional_overlap.py`
сравнивают направленное покрытие пар RGB-D видов по измеренной глубине;
результат — `docs/BIDIRECTIONAL_OVERLAP_2026-12-07.md`.
`uirs/methods/subsequence_dtw.py` и `examples/library/compare_causal_dtw.py`
сравнивают прошлое окно маршрута с reference без будущих кадров;
результат C2 — `docs/CAUSAL_DTW_C2_2026-12-07.md`.
`configs/scenarios/loop-house-dataset-v1.json`,
`uirs/research/dataset_design.py` и
`examples/library/check_loop_house_dataset.py` задают и проверяют
следующий четырёхсессионный набор для Gazebo; ограничения —
`docs/LOOP_HOUSE_DATASET_DESIGN_2026-12-07.md`.
`examples/library/compare_saved_geometry_graphs.py` и
`compare_saved_depth_sources.py` сопоставляют сенсорную Z с сохранёнными
MoGe-2, DA3 и UniDepth без нового инференса; отрицательный результат
графа и ограничения шкалы — `docs/GEOMETRY_SOURCE_GRAPHS_2026-12-07.md`.
`uirs/models/depth_anything_3.py` и
`examples/library/depth_anything_3_cpu.py` запускают DA3 Small на одном
или двух RGB и сохраняют глубину, уверенность и оценки камер; см.
`docs/DA3_SMALL_CPU_2026-12-06.md`.
`uirs/models/musiq_spaq.py` и `examples/library/musiq_spaq_cpu.py`
оценивают качество PNG/JPEG через официальный CPU SavedModel;
см. `docs/MUSIQ_SPAQ_CPU_2026-12-06.md`.
`uirs/models/pi3_local.py`, `vggt_local.py`, `selavpr_local.py` и
одноимённые CUDA-примеры в `examples/library/` подготовлены для
одиночных хостовых запусков после предварительной проверки памяти.
`uirs.models.unidepth_v2` и `examples/library/unidepth_v2_cpu.py` дают
самостоятельный CPU-вызов UniDepth V2 Small с глубиной, pointmap, лучами,
confidence, K и depth features; результат в
`docs/UNIDEPTH_V2_CPU_2026-12-04.md`.

`uirs/research/descriptor_codecs.py` содержит независимые кодеки
FP32/FP16/INT8/PCA для глобальных дескрипторов.
`examples/library/compare_descriptor_codecs.py` показывает reference-only
обучение, сериализацию карты и проверку на независимом query;
см. `docs/DESCRIPTOR_CODECS_C3_2026-12-06.md`.

`uirs/research/view_selection.py:select_pair_distinguishable` отбирает
эталоны по размеченному development-проходу; автономный сценарий
`examples/library/compare_place_distinguishability.py` сравнивает его
с uniform, facility и random на независимом query. Результат C7 —
`docs/PLACE_DISTINGUISHABILITY_C7_2026-12-06.md`.
`examples/library/quality_vs_retrieval_utility.py` измеряет связь
простых признаков качества reference-кадров с правильными top-1
попаданиями независимых query; ограничения в
`docs/QUALITY_VS_RETRIEVAL_2026-12-06.md`.

`uirs/maps/place_partition.py` содержит два независимых способа получить
гипотезы областей: ядра свободного пространства по просвету и recursive
Normalized Cut графа наблюдений. `scripts/lab_partition_places.py`
сохраняет планы, метки, контакты и группы; самостоятельное начало —
`examples/library/partition_observed_space.py`. Проверка пяти сцен и
ограничения: `docs/AUTOMATIC_PLACE_PARTITION_2026-12-10.md`.

`uirs/maps/collision_control.py` читает развёрнутый SDF и сравнивает
поверхности исходных Gazebo collision-мешей с RGB-D кандидатами.
`scripts/assimp_collision_to_ply.cpp` экспортирует COLLADA через штатный
Assimp из ROS-контейнера, `scripts/lab_prepare_bookstore_collision.sh`
готовит игнорируемый кэш, `scripts/lab_compare_collision_bookstore.py`
сохраняет маски и план. Самостоятельный пример —
`examples/library/check_collision_geometry.py`. Чувствительность к
высоте/числу свободных уровней — `scripts/lab_free_space_sensitivity.py`.
Проверка и ограничения: `docs/COLLISION_FREE_SPACE_CONTROL_2026-12-10.md`.

`uirs/maps/topometric_route.py` хранит направленные участки маршрута,
промежуточные RGB-дескрипторы и метрическую координату вдоль ребра.
Самостоятельный пример — `examples/library/localize_on_transition.py`;
`scripts/lab_topometric_route_pilot.py` сравнивает обратный development-
проход с дискретной квантизацией того же совпадения. Отрицательный
результат и источники GT: `docs/TOPOMETRIC_TRANSITION_PILOT_2026-12-10.md`.

`uirs/maps/place_partition.py:assign_positions_to_regions` отказывается
присваивать наблюдению далёкую геометрическую область; сценарий
`scripts/lab_assign_observations_to_regions.py` показывает расстояния,
неизвестные позиции и отдельный collision-скрининг исходных камер.

`scripts/lab_select_bookstore_coverage_views.py` выбирает новые XY из
RGB-D/collision-пересечения, сохраняет конфигурацию четырёх направлений
и диагностический план. `configs/lab/aws-bookstore-coverage-dev.json`
запускает ограниченную сессию; опциональный gate `require_nonblank_rgbd`
находится в `scripts/lab_house_camera.py`. Пустые пилотные кадры и
условия проверки: `docs/BOOKSTORE_COVERAGE_CAPTURE_2026-12-10.md`.
