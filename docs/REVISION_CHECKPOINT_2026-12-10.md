# Точка продолжения ревизии

Репозиторий `/home/arthur-u/uirs/research-lab`, ветка
`codex/research-lab-2026-11-29`, база `eee6c2a`.
Исправления `b69f1e8` (Bookstore resource_paths) и `73a5f7f` (главный пункт
камеры, DLT, RGB-D/SDF контракты, queue resume) уже отправлены ранее.
Главный пункт исправлен с (W+1)/2 на (W−1)/2; аналитический Gazebo-контроль
дал максимум ошибки глубины 0,073 мм вместо 6,35 см. Старые записи не менялись.

## Воспроизведение

- `scripts/lab_analytic_camera_check.py`: prepare/verify аналитической комнаты.
- `scripts/lab_prepare_revision_survey.py`: генератор Bookstore банка.
  Протокол `.lab/revision/bookstore-bank/protocol.json`, очередь
  `.lab/revision/bookstore-bank/queue.json`.
- `scripts/lab_revision_dataset.py`: assemble/evaluate; RGB-only индексы,
  SHA, проверка дубликатов, отдельные GT-аннотации.
- `scripts/lab_prepare_texture_overlay.py`: source
  `/home/arthur-u/youbot_sim_ws/src/aws-robomaker-small-house-world`, output
  `.lab/prepared/small-house-revision-v2`. Повтор проверяет хеши.
- `configs/lab/revision-scenes.json`: последовательные сценовые проверки.
- `scripts/lab_revision_house_e2e.py`: новая карта, RGB query и физический путь.
- `scripts/lab_revision_report.py`: сбор компактных доказательств.
- `bash scripts/lab_revision_tests.sh`: 300+1 тестов в имеющихся окружениях.

Банки `.lab/revision/bookstore-dataset`, `house-dataset`; признаки
`bookstore-features`, `house-features`; карты `bookstore-map`, `house-map`;
графы `bookstore-graphs`, `house-graphs`; Ncut `bookstore-partitions`.
Слоистая карта `.lab/revision/house-e2e/map.json`.
Робот `.lab/queue/revision-house-route-control/checkpoint.json`:
passed, route_completed=true. Данные и веса не добавлены в Git.

## Что ещё открыто

Критические: ошибочная K и пустые кадры исправлены для новой съёмки;
старые геометрические метрики требуют отдельного версионированного пересчёта.
Существенные: неполное покрытие, предварительная collision-маска Bookstore,
непроверенный физический граф Bookstore, недостаточная независимость query.
Второстепенные: устаревшие статусы документов и разрозненные CLI.

Bayes/Viterbi проверены перебором путей малого примера, Facility Location —
сравнением с глобальным перебором. Формулы IoU, covisibility, Maximum Coverage
и Ncut изучены; это не доказывает полезность для VPR. Pair Margin — supervised
эвристика development; NBV/entropy — прокси. Fisher относится только к переносу
с prior 1 м². BA фиксирует две камеры, что сильнее минимального устранения
gauge; полный анализ вырожденности остаётся открытым.

Full Bookstore 48/48 и Small House 16/16 — малые смещения в статичной сцене,
не доказательство маршрутной устойчивости. RGB-only локализатор не читает
query GT. GT используется при подготовке метрической карты и в отдельном
симуляционном контроллере движения. Бюджет 400 GB, резерв 30 GB;
окружения не менять, закрытые test не читать, Loop House не использовать
для новых исследований. Полная ревизия ещё НЕ завершена.

Источники проверки: ROS REP-103; gazebo_ros_camera_utils.cpp (noetic-devel);
Shi–Malik Normalized Cuts; Nemhauser–Wolsey–Fisher 1978; Rabiner 1989;
Sakoe–Chiba 1978; NetworkX dominating_set; Triggs et al. Bundle Adjustment.
