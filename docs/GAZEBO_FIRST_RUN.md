# KUKA youBot в Gazebo — установка, запуск и текущее состояние

**Обновлено:** 17 ноября 2026 года.  
**Статус:** модель youBot **реально создана в Gazebo** на ноутбуке; плагин камеры загружен; все четыре контроллера работают. GUI Gazebo с роботом и объектами **подтверждён скриншотом**, `/uirs/front_camera/image_raw` публикуется со средней частотой около **10,2 Гц**. Правильность перемещения, одометрия и запись bag ещё **не проверены**.  
**Код:** `robot/ros1/uirs_youbot_sim/` в ветке `feat/gazebo-youbot-camera-mvp`, [PR #2](https://github.com/Arturo-Fring/visual-localization/pull/2).

Документ описывает *именно выполненные шаги* и короткий порядок следующих проверок. Не путать запуск базового Gazebo в CI с локальным запуском робота: **локальный запуск модели и контроллеров уже подтверждён отдельно**.

## 1. Что мы подготовили

| Где | Что находится |
|---|---|
| Основная Ubuntu 26.04 | Рабочий репозиторий `~/workbench/visual-localization` и Python 3.12 для исследования нейросетей |
| Distrobox `ros1-nvidia` | Ubuntu 20.04, Python 3.8.10, ROS Noetic, Gazebo Classic 11.15.1 |
| `~/youbot_sim_ws/src/youbot_description` | Оригинальное описание робота, [a2s-institute/youbot_description](https://github.com/a2s-institute/youbot_description), ветка `kinetic-devel` |
| `~/youbot_sim_ws/src/youbot_simulation` | Контроллеры, запуск Gazebo, [a2s-institute/youbot_simulation](https://github.com/a2s-institute/youbot_simulation), ветка `noetic-devel` |
| `~/youbot_sim_ws/src/uirs_youbot_sim` | **Символическая ссылка** на наш пакет `visual-localization/robot/ros1/uirs_youbot_sim` |

Символьная ссылка нужна, чтобы `catkin_make` собирал наш пакет, а исходники находились в основном Git-репозитории. `build/` и `devel/` остаются в отдельном Catkin workspace.

Наш пакет содержит:
- `launch/first_room.launch` — старт Gazebo, youBot, камеры и контроллеров.
- `worlds/first_room.world` — **тестовая** сцена: пол, задняя стена, шкаф и синий стол. Это ещё не исследовательская многокомнатная карта.
- `urdf/youbot_with_camera.urdf.xacro` — upstream youBot + наша RGB-камера на `base_link`.
- `scripts/move_forward.py` — короткая команда движения, только для симуляции, со стопом.
- `tests/test_gazebo_description.py` — статические проверки XML/конфигурации без реального Gazebo.

## 2. Важное: где мы сейчас — хост или контейнер?

Команда `distrobox enter ros1-nvidia` доступна **на основной Ubuntu**, а не внутри контейнера. Сообщение:

```text
bash: distrobox: command not found
```

при попытке выполнить её внутри `ros1-nvidia` — **не поломка контейнера**. Ты уже внутри. Не запускай `distrobox enter` повторно.

В новом терминале **хоста**:

```bash
distrobox enter ros1-nvidia
```

Если терминал уже открывает shell внутри контейнера, этот шаг **пропускаем**. Можно проверить окружение:

```bash
cat /etc/os-release | grep PRETTY_NAME   # Ubuntu 20.04 внутри ROS-контейнера
/usr/bin/python3 --version               # Python 3.8.10 внутри контейнера
```

### Исправление конфликта Python 3.12 и 3.8

При первом `catkin_make` CMake выбрал `~/workbench/visual-localization/.venv/bin/python3` (Python 3.12). Из-за этого не нашёл `em`. После явного выбора системного Python сборка завершилась успешно.

При первом `roslaunch` дочерние ROS-скрипты также унаследовали Python 3.12 из `PATH` и завершились с `ModuleNotFoundError: No module named 'rospkg'`. Мы исправили это **внутри контейнера**, не устанавливая `rospkg` в исследовательскую `.venv`:

```bash
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/noetic/setup.bash
source ~/youbot_sim_ws/devel/setup.bash

which python3
python3 --version
python3 -c "import rospkg; import rospy; print('ROS Python OK')"
```

Подтверждённые результаты: `/usr/bin/python3`, `Python 3.8.10`, `ROS Python OK`.

**Важно:** применять очистку `PATH` только в shell ROS-контейнера, не в активном терминале Python-проекта. После `source` появляются ROS-команды. В каждом новом ROS-терминале повторять эти четыре строки (от `unset` до `source devel`), если среда вновь наследует `.venv`.

## 3. Однократная установка (уже выполнена)

В `ros1-nvidia`:

```bash
sudo apt update
sudo apt install -y git python3-catkin-tools \
  ros-noetic-gazebo-ros-pkgs ros-noetic-gazebo-ros-control \
  ros-noetic-ros-control ros-noetic-ros-controllers \
  ros-noetic-robot-state-publisher ros-noetic-xacro \
  ros-noetic-angles ros-noetic-control-toolbox \
  ros-noetic-kdl-parser ros-noetic-realtime-tools \
  ros-noetic-roslint ros-noetic-controller-interface
```

Источники были клонированы так (**не повторять, если директории уже есть**):

```bash
mkdir -p ~/youbot_sim_ws/src
cd ~/youbot_sim_ws/src
git clone -b kinetic-devel https://github.com/a2s-institute/youbot_description.git
git clone -b noetic-devel https://github.com/a2s-institute/youbot_simulation.git
ln -s ~/workbench/visual-localization/robot/ros1/uirs_youbot_sim uirs_youbot_sim
```

Успешная сборка:

```bash
cd ~/youbot_sim_ws
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3 -DCATKIN_ENABLE_TESTING=OFF
source devel/setup.bash
rospack find youbot_description
rospack find youbot_gazebo_control
rospack find uirs_youbot_sim
```

**Фактически подтверждено:** CMake обработал 6 пакетов, собрал `libsteered_wheel_base_controller.so`, все три `rospack find` вернули корректные пути. Команду `catkin_make` не требуется выполнять при каждом запуске, только после изменений в сборке/исходниках соответствующих ROS-пакетов.

## 4. Повторный запуск — три терминала

Перед стартом закрой предыдущий `roslaunch` через Ctrl+C и отдельные экземпляры Gazebo, если они работают. Не запускай второй `gazebo` рядом с сервером от ROS.

### Терминал 1: сервер Gazebo и робот

Внутри `ros1-nvidia`:

```bash
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/noetic/setup.bash
source ~/youbot_sim_ws/devel/setup.bash

roslaunch uirs_youbot_sim first_room.launch
```

**Успешно наблюдалось в логе владельца:**
- `SpawnModel: Successfully spawned entity` — робот создан.
- `Camera Plugin: ... (ns = /uirs)` — плагин камеры загружен.
- `Started controllers: joint_state_controller`, `arm_1/arm_controller`, `base_controller`, `arm_1/gripper_controller`.

`spawn_uirs_youbot` завершается с сообщением `process has finished cleanly` — это нормально: задача создания модели выполнена. `roslaunch` продолжает работать.

### Терминал 2: графическое окно Gazebo

В **другом shell внутри контейнера** (если ты уже в контейнере, не вызывай `distrobox enter`):

```bash
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia gzclient
```

Именно `gzclient`, не `gazebo-nvidia`: сервер уже запущен в терминале 1.

Предупреждение вида `atk-bridge: get_device_events_reply: unknown signature` обычно относится к доступности GUI и не является доказательством аварии. **Открытие окна подтверждено скриншотом владельца**: видны модель youBot, задняя стена, коричневый шкаф и синий стол. Запуск второго клиента не нужен. Если `gzclient` остаётся без нового приглашения shell, это обычно значит, что процесс всё ещё запущен — посмотри на экран/панель задач. Если ничего не видно, проверяй `pgrep -af gzclient`, логи и ошибки графики; не запускай много клиентов подряд.

В первом логе сервера были также `amdgpu`/`libGL` ошибки; они не воспрепятствовали созданию модели и запуску контроллеров, но при проблемах с изображением нужно отдельно проверять графический стек.

### Терминал 3: ROS-диагностика

Внутри `ros1-nvidia` снова подготовь Python 3.8 и ROS:

```bash
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/noetic/setup.bash
source ~/youbot_sim_ws/devel/setup.bash

rosservice call /controller_manager/list_controllers "{}"
rostopic list | grep -E 'cmd_vel|odom|uirs/front_camera'
```

**Подтверждённо работали все четыре контроллера:** `joint_state_controller`, `arm_1/arm_controller`, `base_controller` и `arm_1/gripper_controller`. Для `base_controller` тип: `steered_wheel_base_controller/SteeredWheelBaseController`.

## 5. Дальнейшие проверки: камера, движение, запись

**GUI и частота RGB-потока подтверждены.** Просмотр изображения с самой камеры, `camera_info`, одометрия и движение пока требуют отдельной проверки.

### Камера

```bash
rostopic list | grep uirs/front_camera
rostopic hz /uirs/front_camera/image_raw
rostopic echo -n 1 /uirs/front_camera/camera_info
```

Оба ожидаемых топика **появились в `rostopic list`**. Результаты `rostopic hz /uirs/front_camera/image_raw`: 11,200 → 10,500 → 10,317 → 10,201 → **10,192 Гц** по мере увеличения окна до 45 сообщений. Это подтверждает публикацию с заданной средней частотой около 10 Гц; параметр `camera_info` пока не был просмотрен, содержимое кадра — тоже. `WARNING: may be using simulated time` в таком тесте ожидаем из-за `/use_sim_time=true`. Остановить `rostopic hz` через Ctrl+C.

При необходимости:

```bash
sudo apt install -y ros-noetic-image-view
rosrun image_view image_view image:=/uirs/front_camera/image_raw
```

### Одометрия и движение

```bash
rostopic info /cmd_vel
rostopic echo -n 1 /odom
rosservice call /gazebo/get_model_state "{model_name: youbot, relative_entity_name: world}"
```

Когда `/cmd_vel` имеет подписчика, `/odom` публикуется, и ты уверен, что подключён именно к Gazebo:

```bash
rosrun uirs_youbot_sim move_forward.py --seconds 2 --speed 0.2
```

Скрипт требует сервис Gazebo, посылает команду скорости 20 Гц, затем многократно посылает нулевую скорость; в контроллере установлен `cmd_vel_timeout=0.5`. **Это только симуляционный тест, не команда физическому youBot.** Сравнить `/odom` и `/gazebo/get_model_state` до/после; не утверждать перемещение `0.4 м` без измерений.

### Запись двух независимых потоков

После подтверждения камеры:

```bash
mkdir -p ~/workbench/uirs-recordings/first_room_001
cd ~/workbench/uirs-recordings/first_room_001

# Терминал записи входов алгоритма:
rosbag record -O observations.bag \
  /uirs/front_camera/image_raw /uirs/front_camera/camera_info /odom /tf /tf_static

# ДРУГОЙ терминал, только контрольная истина:
rosbag record -O ground_truth.bag /gazebo/model_states
```

Используй `Ctrl+C` для закрытия обеих записей. Исходные `.bag` — потенциально большие файлы, не добавлять их в Git. `/gazebo/model_states` используется для оценки **и не передаётся** алгоритму локализации.

## 6. Настройка камеры

В нашем xacro задана стационарная RGB-камера: относительно `base_link` смещение `(0.24, 0.0, 0.30)` м, наклон `pitch=-0.10` рад. Отдельно присутствует `uirs_camera_optical_frame`. Эти параметры **не являются калибровкой реального робота**.

Пример другого положения камеры — после остановки предыдущей симуляции:

```bash
roslaunch uirs_youbot_sim first_room.launch \
  camera_x:=0.20 camera_z:=0.42 camera_pitch:=-0.25
```

Для движущейся камеры понадобится реальный шарнир/привод и динамический TF, а не просто изменение параметра между запусками. Сохраняй конфигурацию камеры вместе с каждой записью.

## 7. Известные сообщения, требующие внимания

| Сообщение | Статус |
|---|---|
| `ModuleNotFoundError: rospkg` | **Исправлено:** ROS-узлы запускать из Python 3.8, очистить унаследованную `.venv` из `PATH` |
| `Unable to find either 'empy' or module 'em'` | **Исправлено:** `catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3`; системный `python3-empy` уже был установлен |
| `distrobox: command not found` | Уже внутри контейнера; повторный вход не требуется |
| `atk-bridge ... unknown signature` | Предупреждение GUI, не подтверждает сбой `gzclient` |
| `material 'DarkGrey'/'Black' undefined` | Предупреждение исходного URDF, не помешало spawn |
| `No p gain specified ... /gazebo_ros_control/pid_gains/*` | **Пока не исправлено**. Плагин продолжил работу, контроллеры `running`; если движение нестабильно/неправильно, изучить параметры PID и контроллер до экспериментов |
| `amdgpu ... / libGL error` | Было в логе `gzserver`, но плагин Gazebo и контроллеры продолжили работу; проверять при проблемах с рендерингом |

## 8. Что считать готовым

- [x] ROS Noetic / Gazebo запускаются в `ros1-nvidia`.
- [x] Catkin workspace собирается с Python 3.8.
- [x] Появляется модель `youbot` (подтверждено сообщением `Successfully spawned entity`).
- [x] Плагин RGB-камеры загружен (но поток ещё не проверен).
- [x] Все четыре контроллера `running`.
- [x] В Gazebo GUI виден робот и элементы сцены (скриншот, 17.11.2026).
- [x] `/uirs/front_camera/image_raw` публикуется со средней частотой **10,192 Гц** (45 сообщений); `camera_info` есть в списке топиков.
- [ ] Проверен реальный кадр через `image_view`, прочитано содержимое `camera_info`.
- [ ] Есть `/odom`; движение и остановка реально проверены.
- [ ] Записаны отдельные `observations.bag` и `ground_truth.bag`.
- [ ] Подготовлен полноценный многокомнатный мир и размечена карта мест.

После проверки одометрии и движения можно обновить этот чек-лист, разобрать оставшиеся предупреждения физической модели и слить PR #2 в `main`.

Дальнейшая архитектура: [ARCHITECTURE_VISION.md](ARCHITECTURE_VISION.md), [PLACE_REPRESENTATIONS.md](PLACE_REPRESENTATIONS.md). Исследовательские методы остаются отдельно от ROS-пакета.

## 9. Подтверждённый дефект: самопроизвольное движение назад (17.11.2026)

**НЕ считать физическую модель готовой для эталонных поездок.** При работающем `base_controller` робот продолжает самопроизвольно перемещаться по отрицательному X даже после завершения команды `move_forward.py`.

Наблюдения (время `/gazebo/get_model_state`, координата в системе `world`):

| Время Gazebo, с | X, м | Ситуация |
|---:|---:|---|
| 757.907 | -6.528845 | До команды |
| 777.591 | -6.356570 | После краткой команды вперёд; между замерами прошло ~20 с |
| 821.443 | -6.725160 | Без новых команд, через 43.852 с |

После окончания команды X уменьшилась на **0.368590 м за 43.852 с** (около **-0.008405 м/с**). В последнем `twist.linear.x` также указано **-0.010517 м/с**. Изначально робот был создан рядом с X=0 и раньше уже откатился примерно до -6 м. Признаки — устойчивое непредусмотренное движение, а не просто ошибка системы координат. Команда вперёд отработала, но разница координат между измерениями **не равна** пройденному расстоянию за ровно 2 с, поскольку измерения разнесены по времени.

В логах загрузки `gazebo_ros_control` ранее были ошибки `No p gain specified for pid` по `wheel_joint_*` и `caster_joint_*`. **Причина смещения ещё не установлена.** Эти ошибки могли влиять на поведение, но нужно отделить воздействие работающего контроллера от особенностей контактов/трения/геометрии в Gazebo.

### Диагностический A/B тест (провести, не меняя модель)

1. В уже работающем симуляторе снять X через `/gazebo/get_model_state`.
2. Остановить **только** контроллер базы:

```bash
rosservice call /controller_manager/switch_controller \\
  "{start_controllers: [], stop_controllers: ['base_controller'], strictness: 2}"
rosservice call /controller_manager/list_controllers "{}"
```

3. Дважды запросить `/gazebo/get_model_state` с интервалом примерно 15–20 с. **После остановки base_controller топик /odom может прекратить обновляться**, поэтому сравнивать именно истинное состояние модели Gazebo.
4. При необходимости включить контроллер обратно:

```bash
rosservice call /controller_manager/switch_controller \\
  "{start_controllers: ['base_controller'], stop_controllers: [], strictness: 2}"
```

Если откат исчезнет — изучать контроллер/PID и управляющие величины. Если останется — изучать физику модели, коллизии, контакты, трение, гравитацию и начальное состояние. Не угадывать настройки, пока A/B тест не выполнен. По текущим данным нельзя делать вывод, что одометрия точна или робот физически стабилен. Не собирать экспериментальные reference/test проходы до устранения дефекта.


### A/B тест выполнен: без базового контроллера почти неподвижен

**Подтверждено пользователем:** `switch_controller` с `stop_controllers: ['base_controller']` вернул `ok: True`, `list_controllers` показал `base_controller: stopped`. Измерения положения из Gazebo:

| Время Gazebo, с | X, м |
|---:|---:|
| 973.251 | -7.535075968 |
| 986.801 | -7.534761028 |

За **13.550 с** разница `+0.00031494 м` (**0.315 мм**) по сравнению с непроизвольным движением около **-0.369 м за 43.852 с** при активном контроллере. Вывод: влияние **активного контроллера базы / его взаимодействия с Gazebo** подтверждено. Это **ещё не доказывает**, что ошибочна сама логика `steered_wheel_base_controller`: виноваты могут быть взаимодействие velocity-интерфейса `gazebo_ros_control` с физикой, PID и конфигурация сочленений.

В исходнике upstream `youbot_gazebo_control/src/steered_wheel_base_controller.cpp` при отсутствии команд свыше `cmd_vel_timeout` желаемая линейная/угловая скорость обнуляется; `ctrlWheels` продолжает удерживать углы поворотных сочленений и задаёт нулевую скорость колёс. Поэтому при наблюдаемом дрейфе следует **сначала сравнить состояние при включении и выключении контроллера без дополнительных команд**, затем записать `/joint_states` и подтвердить отсутствие посторонних издателей `/cmd_vel`, прежде чем менять PID.

**Следующий безопасный тест:**

```bash
rostopic info /cmd_vel
rosservice call /gazebo/get_model_state "{model_name: youbot, relative_entity_name: world}"
rosservice call /controller_manager/switch_controller \
  "{start_controllers: ['base_controller'], stop_controllers: [], strictness: 2}"
rosservice call /controller_manager/list_controllers "{}"
# 15–20 секунд ничего не публиковать в /cmd_vel; дважды посмотреть положение
rosservice call /gazebo/get_model_state "{model_name: youbot, relative_entity_name: world}"
rostopic echo -n 1 /joint_states
# Остановить базовый контроллер после теста:
rosservice call /controller_manager/switch_controller \
  "{start_controllers: [], stop_controllers: ['base_controller'], strictness: 2}"
```

Отдельная строка `bash: $'\\r': command not found` означает случайный ввод CR (`Ctrl+M`), не связан с ROS и состоянием приводов.

**Не применять подобные эксперименты с выключением и включением контроллера к реальному роботу без отдельного протокола безопасности.**


## 10. Исправление дрейфа: проверяем влияние steering PD, не меняя upstream

**Диагностическая реализация в этой ветке, состояние: ещё НЕ проверено на локальном Gazebo**.

Изучены источники:
- `a2s-institute/youbot_simulation`: при нулевой скорости `SteeredWheelBaseController::ctrlWheels` поддерживает угол поворотных сочленений (`caster_joint_*`) и задаёт нулевую скорость вращающимся `wheel_joint_*`.
- `/base_controller/pid_gains/caster_joint_*` — внутренний PID исходного контроллера, значения по умолчанию `p=100, i=0, d=1`.
- Сообщения `No p gain specified /gazebo_ros_control/pid_gains/*` относятся к **другому пространству параметров**; пока не вводим значения туда наугад.
- Проверка файла `Askenavn/youbot/youbot_description/urdf/youbot_base/base.urdf.xacro` показала, что он совпадает с `a2s-institute/youbot_description`: подмена пакета описания не исправляет модели сочленений.
- `Askenavn/mecanum_drive_controller` предназначен для четырёх приводов; в физической реализации TPU они именуются `caster_joint_*`, а в текущем Gazebo это поворотные оси колёс. **Нельзя непосредственно заменить контроллер** и ожидать физически правильной модели Mecanum.

### Как выполнить контролируемый тест

1. Получить обновления текущей ветки на хосте `git pull --ff-only` (сначала `git status --short`, не удалять локальные данные). После обновления, внутри контейнера ROS выполнить `cd ~/youbot_sim_ws && catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3 -DCATKIN_ENABLE_TESTING=OFF` — мы добавили новый исполняемый диагностический скрипт.
2. Остановить прежний `roslaunch` (Ctrl+C). **Нельзя изменить коэффициенты для уже запущенного контроллера просто через rosparam:** он инициализирует PD при запуске.
3. В новом терминале ROS-контейнера с чистым Python 3.8 и workspace запустить **диагностический прямолинейный вариант**:

```bash
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/noetic/setup.bash
source ~/youbot_sim_ws/devel/setup.bash

roslaunch uirs_youbot_sim first_room.launch steering_p:=0 steering_d:=0
```

Параметры `steering_p`, `steering_i`, `steering_d` теперь записываются в **четыре** PD-регулятора `caster_joint_*` до запуска контроллера. При нулевых коэффициентах `PIDJoint` выдаёт нулевую скорость их поворота (для исходного `VelocityJointInterface`), что должно исключить *активное* колебание поворотных приводов. Это **проверяемая гипотеза**, а не гарантированное исправление физики.

4. После появления youBot в Gazebo в другом ROS-терминале (с указанным выше clean Python и `source`):

```bash
rosservice call /controller_manager/list_controllers "{}"
rosparam get /base_controller/pid_gains/caster_joint_fl
rostopic info /cmd_vel     # Publishers: None
rosrun uirs_youbot_sim check_stationary.py --duration 15 --max-drift 0.005
```

Скрипт не отправляет команд, дважды запрашивает истинную позу `/gazebo/get_model_state` за **15 секунд симуляционного времени** и выдаёт JSON с дрейфом по XY, поворотом и `passed`. `max-drift` по умолчанию **5 мм**, `max-yaw` **0.02 рад**. Эти пороги — тестовые инженерные критерии, не точность системы локализации.

5. Если при нулевых коэффициентах `passed=true`, только после этого проверить **прямолинейное** движение:

```bash
rosrun uirs_youbot_sim move_forward.py --seconds 2 --speed 0.2
rosrun uirs_youbot_sim check_stationary.py --duration 15 --max-drift 0.005
```

**Ограничение:** при `steering_p=0 steering_d=0` колёса не перенаправляются для бокового движения или разворота. Это **временный forward-only диагностический режим, не полноценная Mecanum-симуляция и не окончательное решение для УИРС**. Если результат неустойчив, вернуться к анализу /joint_states, передачи команд скоростей и Gazebo физики.

Можно повторить тот же тест для оригинальных коэффициентов (**контрольная группа**, на другом запуске Gazebo):

```bash
roslaunch uirs_youbot_sim first_room.launch steering_p:=100 steering_d:=1
```

Сами `--max-drift` и `--duration` можно варьировать, но выбирать пороги необходимо **до** экспериментальных запусков.

### Почему не подменяем сразу на модель Askenavn Mecanum?

Оригинальный мобильный youBot действительно имеет Mecanum-ролики и может перемещаться вбок без вращения поворотных платформ. Наш URDF из a2s содержит четыре `caster_joint_*`, которые физически поворачивают колёсные блоки, и не моделирует ролики Mecanum. При этом `Askenavn` использует их имена как моторные каналы *реального* робота. Имена похожи, но **физические интерфейсы неэквивалентны**. В будущем можно разработать отдельный режим корректной Mecanum-кинематики и одометрии в Gazebo, но это отдельная ветка работ. Одометрия, непосредственно основанная на абсолютной истине симуляции, **не годится как независимый источник одометрии для оценки fusion**.



### Итог первого измерения с `steering_p=0 steering_d=0` (подтверждено 17.11.2026)

Пользователь запустил `roslaunch ... first_room.launch steering_p:=0 steering_d:=0`.
`rosparam get /base_controller/pid_gains/caster_joint_fl` подтвердил фактически загруженные `p: 0.0, i: 0.0, d: 0.0`.

```json
{
  "experiment": "gazebo_stationary_base",
  "model": "youbot",
  "frame": "world",
  "simulated_seconds": 15.054,
  "start_xy_m": [0.00046814145297925224, 1.8365465453847875e-06],
  "end_xy_m": [0.0007129600431154412, 1.6376699871459428e-06],
  "dx_m": 0.000244818590136189,
  "dy_m": -1.9887655823884466e-07,
  "horizontal_drift_m": 0.0002448186709141211,
  "yaw_change_rad": 1.5363698543598174e-07,
  "max_drift_m": 0.005,
  "max_yaw_rad": 0.02,
  "passed": true
}
```

**Интерпретация:** за 15.054 с симуляции горизонтальный дрейф составил **0.245 мм**, против ранее измеренных **368.6 мм за 43.852 с** при включённых оригинальных PD. Измерения не являются идентичными испытаниями, но результат A/B-проверки совместим с гипотезой о дрейфе, вызванном активным управлением `caster_joint_*`. **Нельзя пока утверждать, что система корректно перемещается по команде, что она имеет физически правильную кинематику Mecanum или что после движения также останется стабильной.**

**Следующий тест:** при нулевых steering gains снять начальную позу `/gazebo/get_model_state`, выполнить `move_forward.py --seconds 2 --speed 0.2`, сразу снять конечную позу; затем повторить `check_stationary.py --duration 15 --max-drift 0.005`. Обратить внимание, что `move_forward.py --seconds` использует *время выполнения команды*, а пройденный путь зависит от скорости симуляции, ускорения и проскальзывания — нельзя считать ожидаемое смещение ровно 0.4 м.

## Альтернативный привод Mecanum (Sim-to-Real, экспериментальный)

Добавлен **отдельный** `first_room_mecanum.launch`, использующий тот же кинематический контроллер, что и `Askenavn/mecanum_drive_controller`, но 4 Gazebo-сочленения `wheel_joint_*`. Соответствие аппаратных и симуляционных приводов, инверсия осей, независимая энкодерная одометрия и способы проверки X/Y/yaw подробно описаны в [MECANUM_SIM2REAL.md](MECANUM_SIM2REAL.md). Режим `friction_mode:=rollers` **прошёл первые динамические испытания на ноутбуке 17.11.2026**: подтверждены X/Y/yaw, дрейф в покое 0.797 мм за 10.072 с, совпадение энкодерной одометрии с интеграцией углов и расхождение с GT по Y около 8–9%. См. точные числа в [MECANUM_SIM2REAL.md](MECANUM_SIM2REAL.md). Исходный `first_room.launch` не менялся.
