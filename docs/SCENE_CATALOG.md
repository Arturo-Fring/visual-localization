# Каталог готовых помещений Gazebo Classic

Срез 2026-12-10, ветка `codex/research-lab-2026-11-29`. Исходные миры,
текстуры и модели находятся в игнорируемом `.lab/sources/worlds`; Git хранит
только сценарии, проверки, изображения предпросмотра и компактные метаданные.
[Машиночитаемый каталог](lab_evidence/2026-12-10/scenes/catalog.json),
[результаты запуска](lab_evidence/2026-12-10/scenes/validation.json),
[SHA архивов 3DGEMS](lab_evidence/2026-12-10/scenes/3dgems-archives.json),
[лицензии и SHA Fuel-моделей Hospital](lab_evidence/2026-12-10/scenes/hospital-fuel-models.json).

## Что доступно сейчас

| Мир | Исходник и лицензия | Gazebo 11 / ROS1 | RGB-D свободной камеры | Ограничения |
|---|---|---|---|---|
| Clearpath Office | [cpr_gazebo](https://github.com/clearpathrobotics/cpr_gazebo), `noetic-devel`, BSD-3-Clause для пакета | xacro → URDF → SDF и проверка SDF прошли | 4/4 содержательных RGB-D вида из производной SDF-копии | Исходный `.world` пуст: офис добавляется через xacro; youBot ещё не проверен |
| Clearpath Office Construction | тот же источник | xacro → URDF → SDF прошло | Не проверено | Конверсия и рендер полного мира ещё не проверены |
| AWS Hospital | [aws-robomaker-hospital-world](https://github.com/aws-robotics/aws-robomaker-hospital-world), `ros1`, MIT-подобная лицензия пакета; 43 Fuel-модели с отдельными лицензиями | `gz sdf -k` прошёл, без пропущенных `model://` | 4/4 содержательных RGB-D вида | 5 DAE используют неверный относительный путь к оригинальным фотографиям; ссылка на исходный каталог создана вне Git; youBot не проверен |
| AWS Hospital Two Floors | тот же источник | `gz sdf -k` прошёл | Не проверено | Требуется отдельная съёмка этажей и перехода |
| AWS Bookstore | [aws-robomaker-bookstore-world](https://github.com/aws-robotics/aws-robomaker-bookstore-world), `ros1`, MIT-подобная | `gz sdf -k` прошёл | 4/4 содержательных RGB-D вида | Четыре направления из одной точки не дают покрытия магазина |
| AWS Small Warehouse | [aws-robomaker-small-warehouse-world](https://github.com/aws-robotics/aws-robomaker-small-warehouse-world), `ros1`, MIT-подобная | `gz sdf -k` прошёл | 4/4 содержательных RGB-D вида | Collision DAE стола содержит старый абсолютный Windows-путь к текстуре; RGB-рендер работает |
| AWS Small Warehouse No Roof | тот же источник | `gz sdf -k` прошёл | 1/1 содержательный вид сверху, глубина 100% | Крыша отсутствует намеренно, только для обзора |
| 3DGEMS Office Small | [официальный 3DGEMS](https://data.nvision2.eecs.yorku.ca/3DGEMS/) | `gz sdf -k` прошёл; прямых недостающих `model://` нет | 4/4 содержательных RGB-D вида из копии без старого `state` | Исходная коллекция рассчитана на Gazebo 7; единая лицензия датасета не заявлена |
| 3DGEMS Office Large | тот же источник | Парсер завершился `Check complete` | Не проверено | Отсутствует `model://bowl_1`; мир пока неполон |
| 3DGEMS Workshop | тот же источник | Ошибка XML: `Error reading end tag` | Не проверено | Также отсутствуют 7 моделей в исходных архивах |
| robot_worlds Office | [robot_worlds](https://github.com/yojuna/robot_worlds) | Не проверено | Не проверено | Агрегатор ROS2; 5 отсутствующих model URI, смешанные условия исходных ассетов |

Проверка `gz sdf -k` подтверждает только синтаксис и разрешение части URI.
Она не подтверждает корректные текстуры, физическую проходимость или
работоспособность камеры. Даже при коде возврата 0 Gazebo сообщил ошибку XML
для Workshop; в проверке учитывался текст `Check complete`. Для Warehouse
ошибочная ссылка находится в collision DAE, поэтому визуальный пилот не
опровергает её. Лицензии отдельных 3DGEMS-мешей требуют проверки до
перераспространения; исходные ресурсы в Git не добавляются.

Первоначальные таймауты Clearpath Office и 3DGEMS Office Small сохранены
в журнале. Из производной копии 3DGEMS удалён только старый `state` с
часами и состояниями моделей. У Clearpath после удаления `state` камера
заработала, но сначала видела пустой фон: конвертер URDF→SDF переписал
`package://` в неразрешённый `model://`. Производная копия теперь ссылается
на тот же оригинальный DAE через абсолютный `file://`. Mesh, текстуры и
исходные SDF не изменены. SHA подготовленных копий — в
[манифесте](lab_evidence/2026-12-10/scenes/prepared-worlds.json).

### Предпросмотр

![AWS Bookstore: четыре направления](lab_evidence/2026-12-10/scenes/aws-bookstore/rgb-contact.png)

![AWS Hospital: четыре направления](lab_evidence/2026-12-10/scenes/aws-hospital/rgb-contact.png)

![AWS Small Warehouse: четыре направления](lab_evidence/2026-12-10/scenes/aws-small-warehouse/rgb-contact.png)

![AWS Small Warehouse No Roof: камера над помещением](lab_evidence/2026-12-10/scenes/aws-small-warehouse/overhead.png)

![Clearpath Office: четыре направления](lab_evidence/2026-12-10/scenes/clearpath-office/rgb-contact.png)

![3DGEMS Office Small: четыре направления](lab_evidence/2026-12-10/scenes/3dgems-office-small-clean/rgb-contact.png)

Схемы центров объектов и стрелок камеры находятся рядом с каждым контактным
листом в `model-layout.png`/`.json`. Это **не** геометрический план и **не**
карта свободного пространства: центры не учитывают форму и размеры объектов.
Вид сверху с геометрией и проверка проходимости остаются отдельными задачами.

## Ресурсы и проверка кадров

Четыре кадра 320×240 сняты последовательно, одним Gazebo за раз.
Sampled RSS суммирует процессы контейнерной съёмки, VRAM измерена по всему
устройству, включая посторонние процессы; пики между сэмплами не видны.

| Мир | Время, с | sampled RSS, ГиБ | sampled device VRAM, МиБ | Валидная глубина по ракурсам |
|---|---:|---:|---:|---|
| Bookstore | 14.7 | 0.96 | 238 | 0.967 / 0.981 / 0.675 / 0.915 |
| Hospital | 15.5 | 1.14 | 785 | см. `preview.json`, 4/4 содержательные |
| Small Warehouse | 11.3 | 0.66 | 270 | см. `preview.json`, 4/4 содержательные |
| 3DGEMS Office Small, подготовленная копия | 17.2 | см. `validation.json` | см. `validation.json` | 4/4 содержательные |
| Clearpath Office, подготовленная копия | 13.9 | см. `validation.json` | см. `validation.json` | 4/4 содержательные |

Первый запуск Bookstore дал одинаковый серый фон и нулевую глубину при
формально успешной записи. Причина: после разворачивания `model://` Gazebo
использовал `file://models/...` относительно исходного каталога. Добавление
оригинального каталога в `GAZEBO_RESOURCE_PATH` исправило сбор. Скрипт
`lab_scene_preview.py` теперь явно проверяет разброс RGB и долю валидной
глубины, чтобы такой ложноположительный результат был заметен.

## Самостоятельное воспроизведение

```bash
cd /home/arthur-u/uirs/research-lab
python3 scripts/lab_download_3dgems.py
python3 scripts/lab_download_hospital_fuel.py
python3 scripts/lab_catalog_worlds.py
python3 scripts/lab_queue.py configs/lab/aws-bookstore-camera-pilot.json --execute
python3 scripts/lab_queue.py configs/lab/aws-hospital-camera-pilot.json --execute
python3 scripts/lab_queue.py configs/lab/aws-small-warehouse-camera-pilot.json --execute
```

Источники AWS и Clearpath закреплены SHA в `catalog.json`; их первоначально
загружали из перечисленных официальных Git-репозиториев и совместимых веток
`ros1`/`noetic-devel`. Для Clearpath после клонирования:

```bash
podman exec --user arthur-u ros1-nvidia bash -lc \
  'source /opt/ros/noetic/setup.bash && python3 /home/arthur-u/uirs/research-lab/scripts/lab_prepare_clearpath_office.py office'
```

Конфиги пилотов содержат абсолютные пути локальной лаборатории, исходный
SHA мира, явные ракурсы, порог памяти и резерв диска. Данные и GT лежат
раздельно в `.lab/queue/<scene>-camera-pilot/attempt-*/capture`: RGB/depth
в `views/`, истинные позы в `evaluation/`. Перед новым экспериментом нужно
изменить `scene_id`, позиции и конфиг, затем зафиксировать независимые
reference/development/calibration/test сессии. Текущий Loop House test не
открывался.
