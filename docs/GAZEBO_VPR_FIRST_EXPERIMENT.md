# EXP-021 · Первый сквозной эксперимент: камера → ROS bags → VPR → граф+одометрия

**Статус (17.11.2026):** код для четырёх этапов добавлен в ветку `feat/gazebo-youbot-camera-mvp`. Подтверждены ранее работающий youBot в Gazebo 11 (`friction_mode:=rollers`), камера на топике 10 Гц и тест движения/энкодерной одометрии. **Новый сбор данных и EXP-021 ещё нужно выполнить на ноутбуке:** готовых измерений Accuracy не существует.

Цель: воспроизводимый **топологический** эксперимент с неизвестным начальным узлом, где в алгоритм попадают **только кадры и колёсная одометрия**. `/gazebo/get_model_state` используется отдельным узлом исключительно для контрольной оценки после инференса, а при подготовке reference — для разметки известной карты. Реальная система с камерой сможет впоследствии использовать ту же библиотеку локализации, когда будет подготовлена reference-база.

## 0. Среда и запуск

В основной Ubuntu (не внутри Distrobox) обновить feature-ветку:

```bash
cd ~/workbench/visual-localization
git status --short
git pull --ff-only
```

Запустить `distrobox enter ros1-nvidia`. В каждом терминале внутри контейнера:

```bash
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/noetic/setup.bash
source ~/youbot_sim_ws/devel/setup.bash
```

После `git pull` один раз пересобрать `~/youbot_sim_ws`:

```bash
cd ~/youbot_sim_ws
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3 -DCATKIN_ENABLE_TESTING=OFF
source devel/setup.bash
```

Терминал 1:

```bash
roslaunch uirs_youbot_sim first_room_mecanum.launch friction_mode:=rollers
```

Опционально во втором терминале открыть GUI:

```bash
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia gzclient
```

**Не запускать реальный EtherCAT-драйвер.** Убедиться, что Gazebo работает, и `mecanum_base` запущен. Старый `first_room.launch` с SteeredWheel не используется.

## 1. Проверка камеры именно при движении

В другом терминале ROS:

```bash
rosrun uirs_youbot_sim check_camera_motion.py --seconds 2 --speed 0.1
```

Этот скрипт *только в Gazebo* коротко едет по X, публикует stop, проверяет `camera_info` (разрешение и `fx/fy`), различие содержимого кадров и увеличение времени кадров, а также ненулевое смещение по `/odom`. Требует минимум три различных CRC изображений, три метки времени и `>3` см движения. Выводит JSON `passed`. Кадры с тем же CRC ещё не означают, что VPR распознает место; это проверка работоспособности изображения.

**После теста выключить предыдущий Gazebo через Ctrl+C и запустить снова**, чтобы reference-сеанс начался со стандартной позиции. Не управлять роботом параллельно с этим тестом.

## 2–3. Два отдельных ROS bag: наблюдения и Ground Truth

Данные сохраняются в `~/workbench/visual-localization/data/recordings/<run-id>/` (путь разделяется хостом и Distrobox). Для каждого запуска появятся:

```text
ref_001/
  sensors.bag               # ВХОДЫ: RGB, CameraInfo, cmd_vel, odom, joint_states, tf, clock
  ground_truth.bag          # ТОЛЬКО для офлайн-оценки, другой bag
  recording.json            # существующий RecordingManifest v1
  *.log                     # логи независимых recorder-процессов
```

GT-публикатор `publish_ground_truth.py` опрашивает сервис `/gazebo/get_model_state` и публикует `PoseStamped` на **`/uirs/evaluation/ground_truth`** в `world` с частотой 10 Гц. Только второй `rosbag record` записывает эту тему; `sensors.bag` её **не содержит**. Воспроизведение/обработка GT происходит отдельно от локализации.

В терминале 2 ROS:

```bash
rosrun uirs_youbot_sim record_session.py --run-id ref_001 --seconds 60
```

Дождаться вывода `RECORDING ...`, затем в терминале 3 ROS выполнить небольшую ручную траекторию. Например (каждая команда сама посылает stop, не требуются другие узлы):

```bash
rosrun uirs_youbot_sim probe_mecanum.py --axis x --speed 0.2 --seconds 3
rosrun uirs_youbot_sim probe_mecanum.py --axis x --speed 0.2 --seconds 3
rosrun uirs_youbot_sim probe_mecanum.py --axis y --speed -0.15 --seconds 3
rosrun uirs_youbot_sim probe_mecanum.py --axis y --speed -0.15 --seconds 3
```

Примерный маршрут проходит начальную область, участок перед шкафом и область у стола. Это **только план**, не гарантированная безопасная траектория; перед экспериментом проверить в GUI отсутствие контакта с объектами и попадание в области контрольной карты. На каждой интересующей площадке постоять 1–2 с и при необходимости дать короткий yaw, чтобы набрать разные ракурсы. Для точных reference-кадров допустима ручная расстановка робота и использование GT на этапе создания карты, но **не** на этапе query-инференса.

После завершения (≈60 секунд симуляционного времени) должен появиться `recording.json`, оба bag и размер файлов >0.

Повторно перезапустить Gazebo для **независимой тестовой сессии**. Изменить скорости, небольшие направления или выдержки между переходами. Затем аналогично:

```bash
rosrun uirs_youbot_sim record_session.py --run-id test_001 --seconds 60
```

Двигаться через те же известные области, но по **неидентичному проходу**. Нельзя выбирать кадры из `test_001` в reference. При длительных паузах важно, чтобы запись всё равно содержала кадры из трёх контрольных мест.

Размер несжатого RGB-потока 640×480×3×10 ≈ **9.2 МБ/с** без накладных расходов; 60 с симуляции — порядка 550 МБ RGB до упаковки ROS bag. Убедиться, что свободно достаточно места на Ubuntu. Не коммитить bag и изображения в Git.

## 3. Экспорт кадров и независимых временных потоков

По завершении **в ROS-контейнере**:

```bash
rosrun uirs_youbot_sim export_session.py \
  --session ~/workbench/visual-localization/data/recordings/ref_001 --image-hz 2

rosrun uirs_youbot_sim export_session.py \
  --session ~/workbench/visual-localization/data/recordings/test_001 --image-hz 2
```

Экспорт работает без OpenCV, PyTorch и `cv_bridge`: понимает `rgb8/bgr8/rgba8/bgra8/mono8`, сохраняет PNG без потерь и timestamp из `Image.header.stamp`. Сохранены:

```text
<run-id>/
  derived/
    images/frame_000000.png ...
    frames.csv              # изображение + симуляционное время
    odom.csv                # отдельный поток энкодерной одометрии
    commands.csv            # записанный cmd_vel
    camera_info.json
  evaluation/
    ground_truth.csv        # ТОЛЬКО оценка / построение reference-разметки
```

Если несколько сообщений Image пришли с несовпадающей частотой, ограничение `--image-hz 2` выбирает ближайшие по времени кадры, не делает искусственную интерполяцию изображения. Одометрия сохраняется в исходной частоте.

## 4. Первый VPR + топологический граф + одометрия (EXP-021)

**Запускать офлайн в основной Ubuntu**, используя текущую Python 3.12 `.venv`. ROS не нужен.

В репозитории создана **предварительная контрольная карта** `examples/gazebo_room_v1/map.json` с тремя зонами: `start_area`, `cabinet_approach`, `table_approach`. Это не уже подтверждённая топологическая карта; размеры зон/рёбра **нужно проверить до количественной научной оценки**. Имена областей — предварительные метки, не доказанное визуальное различие.

Сначала сформировать reference из **отдельного** `ref_001`. Только **на этом этапе** разрешён GT для определения, к какой области относился снятый опорный кадр:

```bash
cd ~/workbench/visual-localization
.venv/bin/python scripts/exp021_prepare_references.py \
  --reference-session data/recordings/ref_001 \
  --map examples/gazebo_room_v1/map.json \
  --max-per-node 4
```

Создаётся `data/recordings/ref_001/references.csv` в формате `uirs.topology.load_references`. Скрипт **откажется** от запуска, если не было кадров хотя бы одного из трёх мест. Если карта не соответствует реальному проходу, сначала изменить её **до просмотра результатов теста**, либо записать недостающий участок reference-сессии. Манифест не перезаписывается автоматически.

Затем эксп. 021 с лёгким ORB (без скачивания весов):

```bash
.venv/bin/python scripts/exp021_gazebo_vpr_odometry.py \
  --reference-session data/recordings/ref_001 \
  --query-session data/recordings/test_001 \
  --map examples/gazebo_room_v1/map.json \
  --model orb \
  --output results/exp021_gazebo/orb_run_001 \
  --evaluate
```

Основной исследовательский вариант можно прогнать со знакомым из EXP-004 DINOv2 CLS (нужны веса в кэше `torch.hub`, Torch/TorchVision/Pillow и желательно CUDA):

```bash
.venv/bin/python scripts/exp021_gazebo_vpr_odometry.py \
  --reference-session data/recordings/ref_001 \
  --query-session data/recordings/test_001 \
  --map examples/gazebo_room_v1/map.json \
  --model dinov2 \
  --output results/exp021_gazebo/dinov2_run_001 \
  --evaluate
```

**Три сравниваемых оценки для одного и того же VPR:** `image_only` (покадровое место), `graph_only` (стационарная модель переходов), `odometry_fused` (одометрическое расстояние между кадрами изменяет вероятности перехода по графу). Начальный prior равномерный по всем узлам — **начальная позиция неизвестна**. Используется **только прошлое и текущий кадр**, без сглаживания по будущим наблюдениям.

Результаты:
- `predictions.csv`: только наблюдения и оценки VPR/HMM (без GT);
- `place_scores.csv`: покадровые сходства с эталонами;
- `config.json`: параметры и происхождение данных;
- `evaluation/labeled_predictions.csv`: метки из **отдельного** GT;
- `evaluation/metrics.json`: Top-1 accuracy трёх методов на заранее размеченных зонах; кадры между зонами исключены из этого показателя.

Это **коррекция распределения вероятностей по известным узлам**, а не метрическая поправка `map → odom`, не PnP и не полноценный SLAM. Температуры VPR-подобия и веса графа пока **демонстрационные**, их нельзя настраивать по `test_001` ради максимизации метрик: для этого потребуется отдельная сессия `val_001`.

## 5. Минимальные приёмочные проверки

1. `check_camera_motion.py` → `passed=true`, камера показывает разные кадры во время движения и /odom меняется.
2. У ref/test есть **два отдельных bag**; во входном bag нет `/uirs/evaluation/ground_truth`. Это можно проверить через `rosbag info <path>`.
3. `export_session.py` создаёт читаемые PNG, `frames.csv`, `odom.csv` и **отдельно** GT.
4. Сформированы reference по трём различным местам **из ref_001**.
5. EXP-021 формирует все три предсказания и, при `--evaluate`, метрики на независимом `test_001`. Никакой гарантии улучшения фильтра относительно покадрового VPR нет — это эксперимент.

Для расширения после MVP: более текстурированная сцена, разные ракурсы/reference-budget, COLD/OpenLORIS, фильтр со связью направления перемещения и ориентации, метрическая коррекция через VPR+геометрию.

См. также [MECANUM_SIM2REAL.md](MECANUM_SIM2REAL.md), [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) и [ARCHITECTURE_VISION.md](ARCHITECTURE_VISION.md).


## Диагностика пилотного сеанса ref_001 (17.11.2026)

**Реальные результаты с ноутбука:** `check_camera_motion.py` → `passed: true`; 30 разных кадров 640×480 RGB, 0.1701 м перемещения по /odom. `ref_001` записан за 60 сим. секунд: `sensors.bag` 631933217 байт, `ground_truth.bag` 90801 байт. Экспорт: 120 PNG, 48972 сообщений /odom, 616 GT-позиций, 124 команды.

**Пока неизвестно**, до каких координат робот успел доехать во время `ref_001`. При попытке сформировать эталоны программа честно отказала: `No reference images for node cabinet_approach`. Включение `.venv` не влияет на проблему, так как файлы прочитаны успешно. `test_001` ещё не существует; ошибка экспорта `test_001/recording.json` ожидаема.

В **основной Ubuntu** (без ROS), после обновления текущей ветки:

```bash
cd ~/workbench/visual-localization
.venv/bin/python scripts/exp021_prepare_references.py \
  --reference-session data/recordings/ref_001 \
  --map examples/gazebo_room_v1/map.json \
  --inspect
```

Команда только читает CSV, ничего не меняет и выводит для каждого узла: число размеченных кадров, ближайший кадр/координаты/время, минимальное расстояние до центра и попадал ли вообще робот в область по полному GT. Также показывает фактические диапазоны X/Y. В этом тесте камера находится на роботе, но узел размечается по **позе робота**, а не по геометрии видимого на картинке шкафа.

Центры контрольной карты (`anchor_xy_m`), радиус каждой области 0.6 м:
- `start_area` → (0.0, 0.0);
- `cabinet_approach` → (1.4, 0.0);
- `table_approach` → (1.3, −1.1).

Нельзя искусственно переместить центр зоны к траектории лишь ради создания успешной метрики. Карта предварительная, её можно **обоснованно** изменить под физически верифицированные зоны до оценки на test, но новая версия карты/разметки должна быть зафиксирована.

Если `ref_001` действительно не охватил один или несколько узлов, **не удалять пилотный сеанс**. Для следующей попытки перезапустить Gazebo, проверить свободное место, записать `--run-id ref_002 --seconds 60`. Во время **именно этой записи** сделать две последовательные команды `probe_mecanum.py --axis x --speed 0.2 --seconds 3` (из исходной позы это примерно X≈1.2 м) и две `--axis y --speed -0.15 --seconds 3` (примерно Y≈−0.9 м). Это **приблизительные ожидаемые перемещения**, они зависят от реального sim-time, трения и текущей позы. Между командами и в каждом узле оставить несколько секунд на обзорные кадры; не считать маршрут безопасным без проверки в окне Gazebo. Важно не давать эти команды вне интервала `RECORDING`.

Экспортировать `ref_002`, снова запустить `--inspect`; формировать `ref_002/references.csv` **только после подтверждения покрытия всех трёх зон**. Затем отдельно перезапустить Gazebo и записать `test_001` — независимый проход через те же зоны, но с другими скоростями/ракурсами. В EXP-021 использовать `ref_002` в качестве reference и `test_001` в качестве query. Не записывать тестовые кадры в эталонный каталог.

Логи `No p gain specified ... /gazebo_ros_control/pid_gains/wheel_joint_*` сами по себе не объясняют пропущенный узел; фактический `mecanum_base` запустился, камера и одометрия движущегося робота работают. `steered_wheel_base_controller` может компилироваться как пакет зависимости, даже если запущен только `mecanum_base`.



## 6. Проверка карты и графическое отображение EXP-021

Сцена в `first_room.world` содержит статические прямоугольные объекты: шкаф с центром (2.6, 0.0) м, стол (2.2, −1.7) м и дальнюю стену (4.1, 0.0) м. Три центра областей `examples/gazebo_room_v1/map.json` расположены **перед** мебелью, но геометрическая возможность прямого перехода не гарантирует проезжаемость: для физических рёбер нужны отдельные подтверждённые движения.

Перед записью `ref_002` просмотреть начальную карту. **Основная Ubuntu, не ROS-контейнер:**

```bash
cd ~/workbench/visual-localization
.venv/bin/python scripts/exp021_review_map.py
```

Будут сохранены `results/exp021_gazebo/map_review/world_map.png` (контуры шкафа/стола/стены, зоны, предварительные рёбра) и `map_review.json` (проверка пересечения прямолинейных рёбер с препятствиями с предварительным запасом 0.32 м). Это **проверка геометрии SDF**, а не доказательство, что робот физически проедет по ребру.

После записи и экспорта `ref_002` повторить с эталонной траекторией, используя GT **исключительно для построения карты и разметки reference**:

```bash
.venv/bin/python scripts/exp021_review_map.py \
  --reference-session data/recordings/ref_002
```

В JSON появится статистика покрытия областей, а в PNG — реальный записанный маршрут reference. Если область не посещена, сначала завершить сбор `reference`, а не подбирать границы под будущие метрики теста.

**После записи независимого `test_001`, экспорта двух сессий и формирования `ref_002/references.csv`** эксперимент с отчётом теперь запускается одной командой:

```bash
.venv/bin/python scripts/exp021_run_report.py \
  --reference-session data/recordings/ref_002 \
  --query-session data/recordings/test_001 \
  --map examples/gazebo_room_v1/map.json \
  --model orb \
  --output results/exp021_gazebo/orb_001
```

Для DINOv2 аналогично заменить `--model orb` на `--model dinov2` и задать **новую** выходную папку `dinov2_001`. Для защиты происхождения данных скрипт не перезаписывает непустую директорию результата.

На выходе, кроме `predictions.csv`, `place_scores.csv`, `config.json` и `evaluation/metrics.json`, будут:

```text
results/exp021_gazebo/orb_001/
├── posteriors.csv                  # покадровые распределения по всем узлам: image/graph/odom
├── REPORT.md                       # таблица accuracy и вычисленная статистика одометрии
└── figures/
    ├── trajectory.png              # GT vs одометрия, выровненная ОДИН раз по начальной позе
    ├── probabilities_image_only.png
    ├── probabilities_graph_only.png
    ├── probabilities_odometry_fused.png
    ├── node_timeline.png           # истинная метка vs предсказанные узлы
    └── visualization_summary.json
```

**Важно про методику:** `posteriors.csv` записывается только из VPR+графа+одометрии; оценочный `ground_truth.csv` загружается **после** получения предсказаний и не участвует в выборе узла. Графики вероятностей показывают *относительные некалиброванные оценки*, не истинные вероятности местоположения. GT используется для подписи истинных узлов и, только в оценочном отчёте, однократного совмещения начал координат одометрии с картой.

Режим 3 узлов — пилот. Подбор температуры VPR и вероятностей перехода по тесту запрещён; понадобится отдельная `val_001`. Сначала проверяем измеренное покрытие `ref_002` и структуру карты, потом записываем независимый тест.

**Зависимость для построения PNG:** `matplotlib` в основной `.venv`. Если `import matplotlib` не работает, можно установить в текущий проект через `uv pip install --python .venv/bin/python matplotlib`. PyTorch нужен только для `--model dinov2`, а не для построения графиков.
