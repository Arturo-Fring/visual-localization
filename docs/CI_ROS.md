# KUKA-UIRS · GitHub Actions (ROS Noetic / Gazebo 11)

## Что уже реально автоматизировано

Workflow: `.github/workflows/ci.yml`, [Actions → KUKA-UIRS CI](https://github.com/Arturo-Fring/visual-localization/actions).

**На каждый PR в main и каждый push в main**, а также при ручном запуске:

| Job | Проверяет | Что скачать в Artifacts |
|---|---|---|
| `python-syntax` | Компиляцию синтаксиса всех отслеживаемых Python-файлов, без запуска ROS | ошибки видны в логе Actions |
| `python-unit-tests` | `python -m unittest discover -s tests -v`: топологическая карта, эксп. 021, манифесты, математика колёс, PNG-конвертер | `python-tests-<SHA>`: `python-unittest.log` |
| `ros-gazebo` | Запуск пустого headless Gazebo с ROS Noetic, готовность ROS-сервиса | `gazebo-empty-<SHA>`: `gazebo-empty.log` |
| `mecanum-urdf` | Раскрытие xacro нашего youBot из upstream и `check_urdf` для двух вариантов, включая модель с 48 роликами | `youbot-urdf-<SHA>`: оба *.urdf, check-*.txt, SHA256SUMS |
| `mecanum-plugin-build` | Реальную сборку полного catkin workspace: upstream `youbot_description`, `youbot_simulation`, `Askenavn/mecanum_drive_controller` + наш ROS-пакет | `ros-noetic-build-<SHA>`: обе *.so, `catkin-build.log`, upstream revisions, версии ROS/Gazebo, SHA256 |

**Тяжёлый runtime Gazebo** (`mecanum-dynamic-motion`) выполняется **только при ручном запуске** workflow с `run_sim=true`. Не является обязательным gate PR на текущем этапе. В ручном запуске он проверяет получение `/odom`, `/uirs/front_camera/image_raw`, правильный знак смещения по Y и базовое отсутствие сильного дрейфа. При любом исходе архив `gazebo-diagnostics-<SHA>` содержит `gazebo.log`, список ROS-топиков/нод/контроллеров и, если дошло до экспериментов, JSON измерений. **Провал не считается успехом.**

Почему разделено: реальный ноутбук с GPU уже подтвердил, что робот ездит по X/Y/Yaw и камера работает. Но GitHub-hosted Linux runner не имеет доступной NVIDIA и Gazebo Classic 11 с 48 пассивными роликами и 640×480 RGB в программном рендеринге загружается очень медленно. В предыдущем CI сборка и `spawn_model` проходили, но не появлялись вовремя оба потока ROS. Это не доказывает проблему в логике контроллера, однако честно фиксируется как ограничение runtime CI.

## Как запускать

**Обычный сценарий:** вносим изменения, коммитим, открываем или обновляем PR → быстрые + ROS build jobs стартуют автоматически. Перед объединением ветки проверить, что все **обязательные** jobs зелёные, при необходимости скачать диагностические архивы из вкладки **Actions → нужный run → Artifacts**.

**Полный Gazebo:** в Actions выбрать `KUKA-UIRS CI — tests, ROS build, Gazebo diagnostics` → **Run workflow** → выбрать нужную ветку `feat/gazebo-youbot-camera-mvp` → `run_sim=true`. После объединения изменений в main этот workflow будет доступен и для main. GitHub может ограничивать ручной запуск, если workflow ещё не существует в default branch. Полный запуск ресурсоёмкий и может не завершиться на CPU-only runner.

**Локальная проверка**, не требующая GitHub:

```bash
cd ~/workbench/visual-localization
.venv/bin/python -m unittest discover -s tests -v
```

Полный запуск ROS локально: `distrobox enter ros1-nvidia`, `source /opt/ros/noetic/setup.bash`, `source ~/youbot_sim_ws/devel/setup.bash`, `roslaunch uirs_youbot_sim first_room_mecanum.launch friction_mode:=rollers`; отдельные команды проверки — [MECANUM_SIM2REAL.md](MECANUM_SIM2REAL.md).

## Как использовать артефакты

Имена включают SHA коммита, чтобы исключить путаницу между версиями.

- **URDF**: полезно сравнить генерацию модели, число пассивных роликов, трансмиссии, крепление камеры. `check_urdf` проверяет структуру, не физику движения.
- **ROS build**: содержит логи компиляции, хеши конкретных upstream commits и созданные библиотеки. Бинарники **скомпилированы внутри ROS Noetic / Ubuntu 20.04** и не предназначены для непосредственной установки в хостовую Ubuntu 26.04. Это диагностический build artifact, **не релиз инсталлятора**.
- **Gazebo diagnostics**: лог, топики/контроллеры, вывод теста Y и проверка неподвижности при их успешном выполнении.
- **Python unit log**: помогает увидеть конкретные упавшие тесты EXP-021, описания сцен, кинематики, топологических графов.

Срок хранения артефактов: **7 дней**, без публикации больших исходных `rosbag`, пользовательских записей камеры, весов нейросетей и GT. В CI используются только общедоступные исходники и небольшие диагностические данные.

## Что пока не считается CI/CD

- **CD / развёртывание на реальном роботе отсутствует**: GitHub Actions не имеет доступа к аппаратному youBot и не должен выполнять движение.
- Пока не построен постоянно готовый Docker/Podman image с полным ROS runtime и точным lock-файлом зависимостей. Upstream запрашиваются по веткам, а записанные SHA позволяют восстановить фактические версии, но не гарантируют идентичность будущих сборок.
- Не гарантируется работа GUI/GPU, скорость симуляции и точность 3D физики. Эти требования остаются на локальном испытательном стенде.
- Нет нужды собирать DINOv2/MASt3R/CUDA внутри ROS-контейнера: локализация живёт в основном Python окружении, ROS отвечает за сенсоры и привод.
- Готовый production-артефакт для робота возможен позднее, когда появится реальный интерфейс развёртывания и политика безопасности.

## Дальнейшее улучшение

При частых изменениях Gazebo: создать отдельный контейнерный image CI с зафиксированными версиями upstream и предустановленными зависимостями, чтобы повторный запуск не тратил время на apt/git/catkin; при необходимости использовать self-hosted runner с NVIDIA GPU. До этого хранить исходники и артефакты компиляции в Actions, не выгружать весь `data/recordings`.
