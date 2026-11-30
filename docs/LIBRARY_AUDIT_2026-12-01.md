# Аудит библиотеки УИРС и первый этап выделения компонентов

Дата: 2026-12-01. Исходная точка: `665f46a`. Это аудит **кода, зафиксированных
результатов, манифеста инструментов и доступных локальных данных**. Исторические
эксперименты EXP001–022 и журнал не выполнялись повторно. Состояния ниже не
означают выбора окончательного исследовательского стека.

## Что уже можно переиспользовать

| Направление | Реализация | Состояние и граница |
|---|---|---|
| Места и маршруты | `uirs/topology.py`, `place_materials.py`, `recordings.py` | Проверенные ID, физические направленные рёбра, Дейкстра, источники материалов/записей. Старый формат `map.json` остаётся действующим. |
| Визуальная локализация | `uirs/methods/vpr.py`, `sequence_inference.py`, `workflows/sequence_localization.py` | EigenPlaces/CosPlace дают N×512 дескрипторы; max-cosine по месту, марковский фильтр, Viterbi и контролируемое сравнение графов. Модельный интерфейс здесь относится только к глобальным дескрипторам. |
| Карта/съёмка/метрики | `uirs/research/sequences.py`, `localization.py`, `keyviews.py`, `rgbd.py`, `pose_optimization.py`, `pose_map.py`, `scene_geometry.py` | Разделение сенсоров и GT, подготовка последовательности, покрытие, геометрия, PGO, проверка проходимости. Прямоугольные области — текущая экспериментальная разметка, не окончательная онтология мест. |
| Лаборатория | `uirs/research/lab.py`, `scripts/lab_install.py`, `lab_queue.py`, `lab_weights.py` | Изолированные среды, SHA256, бюджет диска, очередь/resume и профили ресурсов. Тяжёлые модели запускаются по одной. |
| Виртуальная камера | `scripts/lab_house_camera.py` и новый `uirs/research/free_camera.py` | Реальная съёмка 40 RGB-D видов, K/depth/GT. `FreeCamera.capture(xyz_rpy, check)` теперь отдельно управляет уже запущенной виртуальной камерой; запуск мира, сохранение и ROS-подписки пока остаются в сценарии. |

## Где реализации пока привязаны к экспериментальным сценариям

- `scripts/lab_match_views.py`: первоначально SIFT и SuperPoint+LightGlue extraction/matching были внутри одного сравнения. Теперь CLI вызывает `uirs/methods/local_features.py` и `feature_matching.py`. XFeat также вынесен в самостоятельный CPU-адаптер; общий контролируемый benchmark трёх методов ещё не выполнен.
- `scripts/lab_geometry_models.py`: PyCOLMAP, MASt3R+DUSt3R global aligner, MapAnything уже запускались на одних RGB. Их разные выходы не следует прятать за один «универсальный реконструктор». Параметры и профили локальны для шестикадрового пилота.
- `scripts/lab_evaluate_pairs.py`: RGB essential-pose и RGB-D PnP ранее были внутри CLI. Метод выделен в `uirs/methods/camera_pose.py`; CLI вызывает его без изменения формата результата.
- `scripts/lab_select_keyviews.py`, `lab_localization_sweep.py`, `lab_sequence_compare.py` содержат конкретные сравнения, пороги и вывод артефактов. Базовые математические функции уже находятся в `uirs/research`/`uirs/methods`, но сценарии ещё не образуют единый читаемый end-to-end workflow.
- Многие `scripts/exp*.py` — исторические контрольные реализации на COLD/OpenLORIS, ORB, DINO, SALAD и MegaLoc. Они сохраняются как независимые результаты; переносить их целиком в библиотеку без повторного сценария применения нет смысла.

## Установленные инструменты и открытые кандидаты

Фактические версии, лицензии, веса и степени проверки перечислены в
`configs/lab/tools-manifest.json`. PyCOLMAP/Open3D/evo/NetworkX/FAISS и XFeat имеют
отдельные проверенные окружения/запуски. EigenPlaces/CosPlace проверены на
независимых последовательностях. LightGlue/SuperPoint, MASt3R и MapAnything
проверены в ограниченных пилотах. DINOv2-small прошёл offline forward; SALAD,
MegaLoc и Depth Anything V2 имеют существующие веса, но в текущем Small House
workflow не интегрированы. ALIKED, SuperGlue, Depth Anything 3, MUSIQ, JEPA,
GNN и остальные позиции A–P в `TECHNOLOGY_CANDIDATES.md` остаются кандидатами;
само упоминание в реестре не означает установку или измеренное качество.

Совпадение архитектуры ResNet18/GeM у EigenPlaces/CosPlace позволяет разделить
конструктор, но веса и происхождение результатов сохраняются раздельно.
Повторяется обвязка чтения изображений/метаданных в нескольких `lab_*` CLI;
стабилизировать следует контракт данных конкретного нового сценария, а не
вводить универсальный загрузчик для всех исторических форматов. Есть также
два источника графовых представлений: `uirs/topology.py` для маршрутов и
матрицы из `workflows/sequence_localization.py` для вероятностного вывода.
Они имеют разные назначения и не являются дублирующими реализациями Дейкстры.

## Изменение архитектуры в этом этапе

`uirs/research/layered_map.py` читает manifest v1 с независимыми слоями
`places`, `physical`, `visual`, `observations`. Все ссылки на JSON относительны
к каталогу манифеста; ID и размеры/семантика связей проверяются при загрузке.
Физический маршрут строится **только** из рёбер со статусом
`observed_both_directions`; визуальная матрица никогда не становится рёбрами
маршрутизации. Вариант карты не копирует RGB и не открывает query/GT-метки.
`scripts/lab_build_layered_map.py` связывает существующие reference-кадры с
метками **только reference-сессии** и создаёт манифест. Ground truth pose/depth
в локализационную карту не попадает. Это authoring, а не сам локализатор.

Проверка на Small House: 4 места, 3 подтверждённых физических ребра, 143
reference-наблюдения, 3 визуальных ребра при пороге 0.90 для EigenPlaces.
Команда:

```bash
cd ~/uirs/research-lab
.lab/envs/cpu-geometry/bin/python scripts/lab_build_layered_map.py
.lab/envs/cpu-geometry/bin/python -m unittest discover -s tests -p 'test_layered_map.py' -v
```

Получившийся `layered-map.json` находится рядом с исходным
`.lab/datasets/house-sequences-v1/map.json`. Исходные файлы, изображения и
результаты предыдущих опытов не меняются. Для другого визуального графа можно
передать `--visual`; для физического — другой `--map`, сохраняя те же
reference-наблюдения. Манифест описывает только уже существующие слои; он не
навязывает способ образования мест, covisibility или pose graph.

Пример программного использования:

```python
from pathlib import Path
from uirs.research.layered_map import LayeredMap

place_map = LayeredMap.load(Path('.lab/datasets/house-sequences-v1/layered-map.json'))
route = place_map.physical_graph.shortest_path('west', 'kitchen')
print(route.node_ids, route.total_cost)
print(len(place_map.observations), place_map.visual_adjacency)
```

## Второй срез: локальные признаки и соответствия

`uirs/methods/local_features.py` содержит три предметных адаптера:
`extract_sift(gray)` принимает `uint8 H×W` и возвращает OpenCV keypoints и
`N×128` дескрипторы; `SuperPointExtractor.extract(path)` возвращает штатный
словарь LightGlue с пиксельными координатами после явно заданного resize;
`XFeatExtractor.extract(rgb)` возвращает штатные `N×2` keypoints и `N×64`
дескрипторы. Они не принудительно приведены к одному базовому классу.

`uirs/methods/feature_matching.py` содержит отдельные `sift_ratio_mutual`
(Lowe ratio 0.8 и двусторонняя ближайшая пара) и
`SuperPointLightGlueMatcher.match`. Выход каждого — соответствующие массивы
`N×2` координат; геометрическая проверка выполняется позднее в
`camera_pose.py`. Исторический `lab_match_views.py` теперь использует эти
компоненты, сохраняя формат результатов. `lab_xfeat_check.py` использует
XFeat-адаптер; модель намеренно допускается только в CPU-only процессе.

Проверка на одном сохранённом reference-кадре дала XFeat 512 признаков
размерности 64. На соседней паре reference-кадров SuperPoint+LightGlue дал
206 соответствий размерности `206×2`. Это проверка API, **не** новая оценка
точности или превосходства метода. Два unit-теста SIFT подтвердили extraction,
matching и проверку входа.

## Следующие узкие шаги

1. Адаптеры SIFT/SuperPoint+LightGlue/XFeat уже выделены; следующий шаг —
   сравнить их на одних парах с фиксированными данными и бюджетом признаков.
2. Replay-workflow над уже вычисленными дескрипторами реализован ниже.
   Следующий шаг — явный workflow, который также запускает заменяемый encoder
   на новых RGB-наблюдениях без переписывания сохранённого replay-сценария.
3. Расширить FreeCamera параметрами сенсора/запуском отдельного мира через
   простой объект сеанса; короткий симуляционный сбор через новый объект уже
   проверен, до более широкой съёмки нужны независимые новые конфигурации.
4. Уточнить схему слоёв для pose/covisibility/observation/ambiguity graph по
   мере появления реальных артефактов, не объявляя все эти типы готовыми.
5. Расширить физическую карту развилками/циклами и визуально похожими местами,
   предварительно проверив новую геометрию и независимо записав проходы.

## Однокадровая проверка виртуальной камеры в Gazebo

После выделения `FreeCamera` выполнен **один** новый регрессионный запуск через
существующую очередь `lab_queue.py`, с отдельным конфигом из первого ракурса
`house-camera.json`. Это проверка изменённого пути управления, а не повторный
40-кадровый опыт. Записаны RGB 320×240, `depth_m.npy`, K и отдельный файл
`evaluation/anchor01_yaw000.json` с истинной позой. Доля валидной глубины
0,8611848958; пиковая измеренная сумма RSS процессов контейнера 975294464 байта.
Очередь завершилась `passed`, код возврата 0. Точные пути, SHA256 и параметры
ресурсов — в `lab_evidence/2026-12-01/library/free-camera-regression.json`.
Сырой запуск остаётся в `.lab/queue/free-camera-regression`, не добавлен в Git.

## Replay-workflow над сохранённой картой

`scripts/lab_replay_layered_map.py` — самостоятельный читаемый сценарий:
загрузка manifest слоёв → проверка ID/хешей кэшированных дескрипторов →
reference label join → выбор порога отказа на известных validation-кадрах →
одинаковые query RGB cosine scores → image/temporal/physical/visual/odometry
варианты → **запись предсказаний** → открытие query GT → метрики. Оценка
вынесена в `uirs/research/evaluation.py` и переиспользуется старым
`lab_sequence_compare.py`. Новый сценарий не запускает модель и не подаёт
истинную глубину/позу на вход локализатору.

```bash
cd ~/uirs/research-lab
.lab/envs/cpu-geometry/bin/python scripts/lab_replay_layered_map.py \
  --map .lab/datasets/house-sequences-v1/layered-map.json \
  --dataset .lab/datasets/house-sequences-v1 \
  --features .lab/features/house-sequences-v1/eigenplaces \
  --query-limit 12 --output .lab/results/layered-map-replay-12-v1
```

Ограниченный прогон по первым 12 query-кадрам прошёл. Для шести **причинных**
вариантов предсказания и posterior совпали с первыми 12 результатами ранее
сохранённого полного опыта. Офлайн-Viterbi для префикса не должен совпадать
с полным опытом, поскольку использует будущие кадры. Точность 12/12 для
image-only на этом префиксе — **только регрессионная проверка**, не независимая
новая оценка качества. Хеши и проверка эквивалентности приведены в
`lab_evidence/2026-12-01/library/replay-verification.json`.
