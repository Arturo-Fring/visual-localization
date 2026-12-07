# Loop House: подготовка нового экспериментального стенда

## Что создано и проверено

`scripts/lab_build_loop_house.py` строит из
`configs/scenarios/loop-house-dataset-v1.json` четыре Gazebo Classic
SDF-варианта в `robot/ros1/uirs_youbot_sim/worlds/loop_house/`.
Геометрия — объединение коридоров шириной 1,8 м вокруг 15 осевых
переходов. Четыре внутренние стены создают физические циклы и развилки;
три ветви заканчиваются тупиками. План:

![План Loop House](lab_evidence/2026-12-07/loop-house-build/plan.png)

Каждый переход проверен как swept disk: радиус footprint 0,6 м +
поперечный запас 0,1 м + половина толщины стены 0,075 м = **0,775 м**.
Свободный полукоридор 0,9 м, поэтому в идеальной статической геометрии
остаётся не менее 0,125 м до границы стеновой collision-box. Проверка
использует Shapely; она не удостоверяет динамику mecanum, точную форму
манипулятора, контактную физику или следование маршруту в Gazebo.
Сертификат и SHA мира записаны в `route-certificate.json` и
`build-report.json`. Повторяющиеся пары W1/E1, W2/E2 имеют одинаковые
цветовые узоры, остальные известные места — разные; Ucal и Utest имеют
отдельные маркеры. Панели visual-only и не меняют физический сертификат.
Четыре варианта освещения являются отдельными мирами одной геометрии.

Сформированы независимые конфиги FreeCamera в
`configs/scenarios/loop-house-camera-{reference,development,calibration,test}.json`:
**42, 30, 45, 45 RGB-D видов** соответственно. На каждом ребре три
позиции (15%, 50%, 85% длины), поворот относительно направления движения
берётся из расписания сессии, боковое смещение ограничено ±8 см.
Краевые кадры получают метку ближайшего узла, середина — `transition`.
Разные seed, высоты, направления, маршруты и освещение фиксируются до
сбора. FreeCamera сохраняет RGB и optical-Z depth в `views/`, фактические
позы в `evaluation/`; вход локализатора не содержит GT.

Отдельные `loop-house-route-*.json` запускают существующий безопасный
сценарий движения **виртуального** youBot по тем же центрам. Этот режим
записывает RGB и колёсную одометрию, без бортовой глубины; FreeCamera
предоставляет RGB-D в отдельном map-authoring опыте. Не смешивать эти
режимы как одинаковый сенсорный вход. Маршрутный сценарий проверяет
сертификат, SHA мира, отклонение от оси, падение робота и границу диска;
фактическая динамическая проходимость пока не проверена.

## Воспроизведение и текущий блокер

```bash
PYTHONPATH=. .lab/envs/scene-geometry/bin/python scripts/lab_build_loop_house.py
MPLCONFIGDIR=/tmp/mpl-uirs .lab/envs/scene-geometry/bin/python \
  examples/library/plot_loop_house_world.py
PYTHONPATH=.lab/envs/test-tools/lib/python3.12/site-packages:. \
  .lab/envs/scene-geometry/bin/python -m pytest -q \
  tests/test_loop_house_world.py tests/test_loop_house_dataset.py \
  tests/test_dataset_design.py tests/test_house_camera.py tests/test_route_control.py
```

Результат: **13 тестов прошли**. XML всех четырёх SDF разбирается,
но `gz sdf -k` в ROS-контейнере не удалось выполнить: `podman exec`
завершился ошибкой `newuidmap: write to uid_map failed: Operation not
permitted` даже при разрешённом запуске вне sandbox. Gazebo не запускался;
на момент проверки доступно около 5,3 ГиБ RAM. На хосте, где контейнер
доступен, сначала проверить SDF без запуска мира:

```bash
podman exec --user arthur-u ros1-nvidia bash -lc \
  'source /opt/ros/noetic/setup.bash && gz sdf -k /home/arthur-u/uirs/research-lab/robot/ros1/uirs_youbot_sim/worlds/loop_house/loop_house_reference.world'
```

После проверки синтаксиса провести **короткий пилот на 2–3 вида**
reference в новом уникальном `.lab`-каталоге, проверить RGB/depth/GT,
снимок Gazebo и мониторинг RAM. Затем пройти reference и development;
calibration и test не использовать при настройке карты или методов.
Существующий `scripts/lab_simulation_host.sh --house-camera --execute`
принимает соответствующий `--config` и уникальный абсолютный `--output`.
Для маршрута используйте `--house-route` с route-конфигом; запускать
только виртуальный youBot в изолированном ROS-контейнере.

## Протокол исследований после сбора

1. Reference строит банк кадров, графы и геометрию; development выбирает
   бюджет и гиперпараметры Pair Margin, DTW, HMM, overlap и съёмки.
2. Calibration отдельно задаёт правила отказа, множества кандидатов и
   восстановление после потери положения; Ucal не включается в карту.
3. Test с Utest применяется один раз к замороженным конфигурациям.
   Для HMM и DTW фиксировать одинаковые входные descriptors и причинные
   окна; сравнивать с покадровым VPR и фильтром без физического графа.
4. Геометрическое перекрытие считать отдельно по сенсорной RGB-D и
   оценённой геометрии, явно различая GT и оценённые позы. Физические
   переходы подтверждать динамическим проходом, а не visual similarity.
5. Для автоматических мест оценивать границы и несвязные слияния на
   development, затем переносить зафиксированный метод на test.
   Не объявлять test-ошибки основанием для подбора порогов.

Этот документ фиксирует готовность **статического стенда и конфигураций**,
а не новый набор наблюдений и не экспериментальную победу какого-либо метода.
