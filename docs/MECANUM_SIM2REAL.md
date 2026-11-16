# Mecanum youBot: подготовка к Sim-to-Real

**Статус: экспериментальная реализация, внесена в ветку `feat/gazebo-youbot-camera-mvp`. Код статически проверяется CI; динамика Gazebo ещё НЕ подтверждена пользователем.** Не использовать новый вариант для создания научных данных, пока не выполнены проверки ниже.

## Почему появился второй режим

Предыдущий `first_room.launch` использует `a2s-institute/youbot_simulation` и `steered_wheel_base_controller`: он вращает `caster_joint_*` вокруг вертикальной оси, а затем `wheel_joint_*` вокруг осей качения. На настоящей базе KUKA youBot используются Mecanum-колёса с неподвижным относительно шасси ориентационным модулем.

В `Askenavn/youbot` установлен контроллер `mecanum_drive_controller/MecanumDriveController` (внешний репозиторий `Askenavn/mecanum_drive_controller`). Для физического робота он использует имена `caster_joint_fl, caster_joint_fr, caster_joint_bl, caster_joint_br` из `youbot_control/config/control_base.yaml`: это аппаратные названия моторных каналов, **не** вращающиеся стойки в старой симуляции. Простая подмена параметров у исходного steered controller некорректна.

**Наш новый режим** использует тот же класс управляющего алгоритма Askenavn, но подключает четыре реальных сочленения вращения колёс в URDF: `wheel_joint_fl/fr/bl/br`. Контроллер остаётся внешней зависимостью, его код и лицензия не копируются в наш репозиторий.

## Архитектура

```text
Реальный youBot                         Gazebo 11, ROS Noetic
----------------------------------------------------------------------
/cmd_vel                                /cmd_vel
   │                                      │ topic_tools relay
   ▼                                      ▼
Askenavn MecanumDriveController      тот же Askenavn MecanumDriveController
   │ 4 моторных канала                     │ 4 velocity wheel joints
   ▼                                      ▼
EtherCAT: caster_joint_fl/...        Gazebo: wheel_joint_fl/...
   │                                      │
   └── интеграция 4 энкодеров ────────────┘
                ▼
              /odom  (wheel-integrated, NOT Gazebo GT)

Gazebo: /gazebo/model_states, /gazebo/get_model_state — только для оценки.
RGB: /uirs/front_camera/image_raw и camera_info — как в прежнем режиме.
```

В адаптере `build_mecanum_model.py` после стандартного `xacro`:
1. Четыре `caster_joint_*` становятся `fixed`. Удаляются их неактуальные трансмиссии.
2. Четыре `wheel_joint_*` остаются `continuous` с интерфейсом `VelocityJointInterface`.
3. Направления осей **левых колёс инвертируются** относительно правых (`0 -1 0` и `0 1 0`). Это согласуется с реальным Askenavn controller, который инвертирует команды/показания колёс слева.
4. Для контактов колёс устанавливаются сферы радиуса 0.0475 м и ориентированное трение приблизительно под 45°. Это **упрощённое приближение роликов**, не механическая модель настоящих подшипников и отдельных роликов; реальная возможность движения вбок и проскальзывание должны быть проверены.
5. Сохраняются исходные корпус, манипулятор, захват, RGB-камера и их TF.

Реальные размеры в Askenavn `wheel_separation_x=0.30`, `wheel_separation_y=0.47`, `wheel_radius=0.0475`. В текущем симуляционном URDF центры колёс находятся в `x=±0.228`, `y=±0.158`: в конфигурации симулятора `x=0.456`, `y=0.316`. Кинематическая формула Askenavn использует сумму `x+y`, которая у этих конфигураций практически одинакова (0.770 против 0.772 м); эти значения следует измерить на реальном роботе при будущем Sim-to-Real.

## Установка дополнительного контроллера (однократно)

В **хостовой Ubuntu** обновить текущую feature-ветку; существующие локальные файлы не удалять:

```bash
cd ~/workbench/visual-localization
git status --short
git pull --ff-only
```

На хосте работает `gh` для авторизации Git; **не вызывать `git pull` из контейнера**, где `gh` отсутствует. Если уже внутри контейнера, сначала `exit`.

Войти в уже настроенный `ros1-nvidia` с хоста (`distrobox enter ros1-nvidia`). Внутри:

```bash
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/noetic/setup.bash

cd ~/youbot_sim_ws/src
git clone --branch noetic-devel \
  https://github.com/Askenavn/mecanum_drive_controller.git
# Не клонируй Askenavn/youbot целиком: в workspace уже присутствует
# youbot_description от a2s, два одинаковых имени пакета вызовут конфликт.

sudo apt update
sudo apt install -y ros-noetic-topic-tools ros-noetic-tf2-geometry-msgs

cd ~/youbot_sim_ws
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3 -DCATKIN_ENABLE_TESTING=OFF
source devel/setup.bash

rospack find mecanum_drive_controller
rospack find uirs_youbot_sim
```

Если каталог `mecanum_drive_controller` уже существует, **не** клонировать повторно. Если `catkin_make` сообщит о недостающих ROS-компонентах, установить ровно указанные компоненты Noetic в контейнере, а не смешивать их с Python 3.12 из основного проекта.

## Запуск — без изменения прежней симуляции

Закрыть **предыдущий** `roslaunch` через Ctrl+C. Запускать два экземпляра Gazebo одновременно нельзя.

Терминал 1, в `ros1-nvidia`:

```bash
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/noetic/setup.bash
source ~/youbot_sim_ws/devel/setup.bash

roslaunch uirs_youbot_sim first_room_mecanum.launch
```

Терминал 2, тоже внутри контейнера:

```bash
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia gzclient
```

Терминал 3 (с `source` обеих setup.bash):

```bash
rosservice call /controller_manager/list_controllers "{}"
rostopic info /cmd_vel
rostopic hz /uirs/front_camera/image_raw
rostopic echo -n 1 /odom
```

Ожидаем контроллер **`mecanum_base: running`** (не `base_controller`), одометрию с кадров `odom → base_footprint`, а RGB-кадры на прежнем топике. Не запускать реальный `youbot_control`/EtherCAT интерфейс: здесь требуется только Gazebo.

`topic_tools relay` связывает `/cmd_vel` → `/mecanum_base/cmd_vel` и `/mecanum_base/odom` → `/odom`. Эти relay-службы не создают GT и не вычисляют одометрию сами.

### Проверка неподвижности

```bash
rosrun uirs_youbot_sim check_stationary.py --duration 15 --max-drift 0.005
```

Вместе с `passed` контролировать `rostopic echo -n 1 /joint_states`: у остановленного робота скорости вращения колёс должны быть около нуля.

### Проверка всех трёх управляемых степеней свободы

Сначала простое движение вперёд:

```bash
rosrun uirs_youbot_sim move_forward.py --seconds 2 --speed 0.2
```

Затем отдельно, **только в Gazebo**, короткий эксперимент по оси Y и по углу (в разных запусках):

```bash
rosrun uirs_youbot_sim probe_mecanum.py --axis y --speed 0.1 --seconds 2
rosrun uirs_youbot_sim probe_mecanum.py --axis yaw --speed 0.3 --seconds 2
```

Скрипт сохраняет диапазон команд, проверяет наличие сервиса Gazebo, отправляет многократные стоп-команды и выводит JSON с относительным изменением GT. После каждого движения повторить `check_stationary.py`.

**Критерий приёмки:** в покое нет значительного дрейфа; при положительных X/Y/yaw-командах изменения GT имеют правильный знак; все четыре колеса имеют адекватные скорости; одометрия по колёсам меняется согласованно с GT (не обязательно идентично). Выявленные ошибки нельзя «прятать» подменой `/odom` на `/gazebo/model_states`.

## Ограничения и развитие

- **Контактная механика пока не откалибрована**: `fdir1` задаёт лишь приближённую направленную силу трения в Gazebo ODE; ориентация колеса относительно контакта меняется в процессе вращения. Если боковой ход окажется неработоспособным или нестабильным, нужно корректно моделировать ролики/контакты, а не менять кинематические коэффициенты до правдоподобной картинки.
- Одометрия Askenavn интегрирует вращения колёс и не получает GT. Но симуляционные энкодеры пока идеальны; позже добавить шум, задержки, дрейф и реальные измерения youBot.
- В реальной работе использовать `Askenavn/youbot` и проверенные параметры оборудования; в симуляции — только ROS Gazebo и `Askenavn/mecanum_drive_controller`. Переносить EtherCAT-сервисы на Gazebo не нужно.
- Версия визуальной карты, позиция камеры, одометрия, GT должны храниться отдельно; `/gazebo/model_states` никогда не подавать на вход оценщику.
- Старый `first_room.launch` сохранён неизменным как контрольная модель. Новый режим экспериментальный и не должен автоматически заменять старый до проверок.

См. также [GAZEBO_FIRST_RUN.md](GAZEBO_FIRST_RUN.md).
