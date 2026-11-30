# AWS Small House: управляемая RGB-D лаборатория

2026-11-29. После остановки глубокого исторического аудита реализован новый
сценарий в содержательной AWS-сцене. Исходные experiments и приложение журнала
не перерабатывались. Базовый этап сохранён коммитом `23b061a`.

## Что реально работает

- Независимая виртуальная камера в pinned AWS Small House; youBot и физический
  driver для этого сценария не запускаются. Камера задаётся явными xyz/rpy.
- 20 исходных видов: пять начальных точек × четыре направления, высота1.1м,
  наклон0.1рад, RGB320×240 и depth float32 в метрах.
- Второй отдельный запуск:20 query-видов со смещениями dx=.12м, dy=.08м,
  dyaw=.06рад. Это контролируемые возмущения, не независимый реальный проход робота.
- RGB/depth принимаются только с одинаковым timestamp и после0.4с sim-time
  выдержки в новой позе. Фактическая поза проверяется через Gazebo.
- Сохранены PNG, NPY depth, K/D, observation indices, отдельные evaluation poses,
  исходный SDF, SHA256/версии, промежуточный checkpoint после каждого вида.
- LightGlue/SuperPoint скачаны из официального release и реально запущены в новом
  независимом CPU-окружении. Выполнены сопоставление, оценка относительных поз,
  построение карт поз и сравнение выбора Keyviews.

[RGB/depth контактный лист](lab_evidence/2026-11-29/house-camera/rgb-depth-contact.png):
слева в каждой ячейке RGB, справа depth (фиксированная шкала0..10м; невалидное0).
На изображениях действительно присутствуют мебель, двери, перегородки и текстуры.
Пять исходных точек покрывают часть общей жилой зоны; **покрытие всего дома не доказано**.
Камера телепортируется: такой сбор не проверяет проходимость траектории для youBot.

## Форматы и соглашения

`capture/observations.json` содержит только наблюдения: id, timestamp, RGB/depth
пути, hashes и pixel-quality. `camera.json` содержит K/D/размер кадра.
`capture/evaluation/<id>.json` содержит requested/actual pose и `T_world_optical`.
Нельзя передавать evaluation-файлы локализатору как обычные сенсоры.

Gazebo camera link: +X вперёд,+Y влево,+Z вверх; optical: +Z вперёд,+X вправо,+Y вниз.
`T_world_optical` переводит optical точку в world. Установщик поз использует
`Rz(yaw) Ry(pitch) Rx(roll)`. Глубина Z — координата вдоль optical axis, не длина луча:

```text
X = (u-cx) Z / fx
Y = (v-cy) Z / fy
p_world = T_world_optical @ [X,Y,Z,1]
T_camera1_camera0 = inverse(T_world_camera1) @ T_world_camera0
```

`uirs/research/rgbd.py` реализует обратную проекцию, относительное преобразование
и ошибки. Невалидные/внекадровые/нулевые depth исключаются; глубина берётся в ближайшем
пикселе. На границах поверхностей это может создавать выбросы — последующий RANSAC
необходим. Проверены знаки/масштаб и восстановление известного синтетического переноса.

## Установка и запуск

```bash
cd /home/arthur-u/uirs/research-lab
python3 scripts/lab_fetch_lightglue.py
python3 scripts/lab_install.py --group local-matching --execute
python3 scripts/lab_queue.py configs/lab/house-camera-check.json --execute
python3 scripts/lab_queue.py configs/lab/house-camera-query-check.json --execute
python3 scripts/lab_queue.py configs/lab/house-matching-check.json --execute
python3 scripts/lab_queue.py configs/lab/house-pose-check.json --execute
python3 scripts/lab_queue.py configs/lab/house-keyviews-check.json --execute
python3 scripts/lab_queue.py configs/lab/house-pose-maps-check.json --execute
```

Все запуски последовательны, используют общий lock и резерв диска. Нужны работающий
контейнер `ros1-nvidia` и DISPLAY/XAUTHORITY; порты этой камеры11381/11382.
При старте runner **сначала ждёт `/use_sim_time=true`, затем вызывает init_node**:
иначе rospy мог остаться на wall-time и отвергать все sim-time кадры.

Queue-конфиги нижних этапов закрепляют конкретные capture/matches paths измеренного
пилота. Для нового датасета заменить эти явные входы, а не автоматически подхватывать
«последнюю» запись. Те же CLI доступны независимо (`--help`); пары задаёт
`configs/scenarios/house-pairs.json`, позы — `house-camera*.json`.

Для продолжения прерванной съёмки передать runner `--resume-from /старый/capture`
в новом задании очереди с новым output. Он проверит hashes завершённых RGB/depth и
снимет только оставшиеся виды. Новая config содержит `continuation_of`; старые
результаты не копируются/не стираются. Для resume-job включить старые config,
observations и views в `inputs`. Реконструкция общей последовательности — объединение
старого и нового observation index по уникальным id, а не замена старой папки.

## Новые инструменты и ресурсы

LightGlue source: `5a650c444718caffc2669dc0094cde908f42dd73` официального
[cvg/LightGlue](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73).
Вес matcher47500279байт, SuperPoint5206086байт; всего52706365байт.
Payloads лежат единожды в `.lab/weights/<sha256>.pth`; torch cache содержит symlinks.
[Реестр](lab_evidence/2026-11-29/house-camera/lightglue-assets.json) фиксирует URL,
размер и SHA256. У старого upstream release нет digest; локальный hash проверяет
повторное использование, но не заявляется независимой подписью издателя.

LightGlue code/weights — Apache2.0. SuperPoint имеет отдельную лицензию для внутреннего
некоммерческого исследования: [официальный LICENSE](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE).
Веса и внешние исходники не включены в Git-артефакты проекта.

`.lab/envs/local-matching` содержит самостоятельные torch2.14.1+cpu,
torchvision0.29.1+cpu и Kornia; shared `.pth` не используется. CUDA-окружения
сохранились. [Все версии/лицензии](lab_evidence/2026-11-29/house-camera/local-matching-packages.json),
[wheel hashes](lab_evidence/2026-11-29/house-camera/local-matching-wheels.json),
[lock](../configs/lab/local-matching.lock). Wheels около309MiB, env около1.3GiB.
CPU-вариант выбран для первой проверки малых кадров, не как окончательное решение:
512keypoints и16пар не требуют отдельной большой CUDA-установки.

Сбор20видов занял42.2с; query39.5с. Для query sampled container RSS sum≈950MB,
device-wide VRAM1100MiB. Совместное извлечение/сопоставление заняло13.0с,
sampled RSS≈600MB. У коротких следующих задач RAM-пик не пойман sampling;
нулевое поле в старом checkpoint **не означает нулевое потребление памяти**.
[Журнал запусков](lab_evidence/2026-11-29/house-camera/runs.json).
После установки свободно≈857GB; [снимок бюджета](lab_evidence/2026-11-29/house-camera/capacity.json).

## Первое сравнение поз

Заранее выбраны16пар соседних anchors при одинаковом yaw. Кадры320×240, бюджет
512признаков, seed42; пороги не подбирались по GT. SIFT использует ratio.8+mutual,
LightGlue — собственный matcher. Количество найденных признаков реально различается.

`lab_match_views.py` читает только RGB. `lab_evaluate_pairs.py` сначала сохраняет
`estimates-no-GT.json`, затем отдельно читает истинные позы для ошибок.
RGB: essential matrix/LO-RANSAC, нормализованный порог2/f (приближение2pixels),
масштаб неизвестен. RGB-D: глубина первого кадра→3D, PnP/LO-RANSAC+refinement,
порог2pixels. Это **разные сенсорные режимы**, не равнозначные входы.

| Matcher / вход | Позы /16 | Медиана rotation error | Медиана translation error |
|---|---:|---:|---:|
| SIFT / RGB |15|8.32°|15.81° по направлению, масштаб неизвестен |
| SuperPoint+LightGlue / RGB |16|2.35°|3.67° по направлению, масштаб неизвестен |
| SIFT / RGB-D |16|0.81°|0.105м |
| SuperPoint+LightGlue / RGB-D |16|0.38°|0.048м |

Медианы считаются только по успешным оценкам; failure сохраняется в знаменателе
и полном JSON. Наличие оценки не означает правильность. Это контролируемый
симуляционный пилот, не общий рейтинг методов и не точность топологической локализации.
[Полные результаты](lab_evidence/2026-11-29/house-camera/pair-pose-evaluation.json).

## Карта и Keyviews как отдельные компоненты

`uirs/research/pose_map.py`: metric pose forest по RGB-D относительным оценкам.
Для ребра T_j_i: `T_component_j = T_component_i @ inverse(T_j_i)`.
Каждая связная компонента начинается с identity; loop closure/BA не выполняются.
Получены4компоненты×5поз (набор пар не связывает разные yaw). Это4локальные карты,
не одна глобально согласованная реконструкция дома.

При оценке каждая компонента привязывается к GT **только одной корневой позой**,
корни исключены из метрик. Для16остальных поз медианный position drift:
SIFT1.889м, LightGlue0.155м; rotation drift68.2° и1.01°. Расхождение с хорошей
медианой pairwise ошибок показывает влияние отдельных плохих оценок и накопления
ошибки. [Данные](lab_evidence/2026-11-29/house-camera/pose-map-evaluation.json).
Карты без GT сохранены отдельно в `.lab/queue/house-pose-maps/.../artifacts/`.

`uirs/research/keyviews.py`: greedy maximum coverage при фиксированном бюджете.
Целевая функция — число наблюдений в объединении закрытых соседств выбранных
вершин. Граф строится без GT из RGB-поз с≥12inliers, только для заданных пар.
При бюджете8из20: SIFT greedy17/temporal14, LightGlue greedy19/temporal15.
[Данные и выбранные id](lab_evidence/2026-11-29/house-camera/keyviews.json).
Это оптимизация coverage на том же графе, не независимая оценка localization.
Рёбра означают гипотезу визуальной совместимости, **не физическую проходимость**.

## Границы этапа и следующий опыт

Проверены текущие компоненты камеры, преобразований, PnP, карт, Keyviews и общего
ROS cleanup. Исторические эксперименты и journal повторно не запускались.

Следующий содержательный опыт — использовать уже снятые20query-видов для сравнения
reference selection и графовой локализации, с отдельно заданными областями мест и
явным unknown. Query-позы нельзя использовать для подбора границ/порогов на final test.
До движения youBot через весь дом нужны collision-aware маршруты и проверка footprint;
свободная камера эту задачу не решает. Для расширения обзора доступны другие модели,
представления карты и сбор при других высотах/ракурсах, без смены общего формата файлов.
Окончательный исследовательский стек не выбран, альтернативы A–P не исключены.

## 2026-12-01: настраиваемая FreeCamera

`uirs.research.free_camera.CameraSettings` теперь задаёт имя модели, namespace,
разрешение, горизонтальный FOV, ближнюю/дальнюю границы глубины и частоту кадров.
`camera_sdf(settings)` создаёт SDF с одинаковыми clipping limits в сенсоре и
ROS-плагине. `FreeCamera.spawn(settings)` создаёт виртуальную камеру в уже
запущенном Gazebo, подписывается на RGB/depth и получает `camera_info`;
`capture([x,y,z,roll,pitch,yaw], check)` возвращает синхронные ROS-сообщения
и проверенную фактическую позу. `close()` снимает подписки. Запуск мира и
сохранение файлов остаются обязанностью сценария, а математические методы не
зависят от ROS.

Пример внутри ROS Noetic после `rospy.init_node()` и запуска Gazebo:

```python
from uirs.research.free_camera import CameraSettings, FreeCamera

settings = CameraSettings(width=400, height=300, horizontal_fov=1.0,
                          near_m=0.1, far_m=8.0, update_hz=7.5)
camera = FreeCamera.spawn(settings)
try:
    rgb, depth, actual_xyz_rpy = camera.capture(
        [-3.87, 0.15, 0.85, 0, 0.1, 0], lambda: None
    )
    intrinsics = camera.camera_info.K
finally:
    camera.close()
```

Команда воспроизведения рабочего Small House сценария с двумя высотами:

```bash
python3 scripts/lab_queue.py configs/lab/house-camera-optics-pilot-check.json --execute
```

Окончательный запуск очереди прошёл за18.7с: два кадра400×300, FOV1.0рад,
clipping0.1..8м и7.5Гц; K=(fx=fy≈366.10,cx=200.5,cy=150.5).
Доли валидной глубины0.7037/0.600925, RGB std52.30/52.69. Измеренные
пики: сумма RSS процессов контейнера≈920МБ, device-wide VRAM1104MiB.
[Сводка и пути к полным артефактам](lab_evidence/2026-12-01/free-camera-optics/run-summary.json),
[сравнение высот](lab_evidence/2026-12-01/free-camera-optics/height-comparison.png).
Полный набор RGB, depth, SDF, K, отдельные GT-позы и логи лежат в `.lab/queue/`;
queue checkpoint позволяет не повторять успешный запуск. Этот опыт проверяет
управление параметрами камеры, а не эффективность локализации или проходимость.
