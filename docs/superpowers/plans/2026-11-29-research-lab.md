# Воспроизводимая исследовательская лаборатория

> Execution: superpowers:executing-plans, inline; пользователь явно поручил непосредственное выполнение без очередного согласования общего плана.

Goal: проверить существующие результаты, установить независимую первую группу инструментов, выполнить короткий автоматический Gazebo-сеанс с доказательствами.
Spec: docs/UIRS_CODEX_START_2026-11-29.md + дополнение пользователя (400 GB, резерв 30 GB, независимые методы).
Architecture: простые JSON-конфиги, отдельные CLI для установки, последовательной очереди и сбора. Переиспользовать record_session/export_session, карты и математические функции. Никакого общего базового класса моделей.
Tech: Python 3.12 для CPU-геометрии, stdlib для управления; ROS Python 3.8 внутри существующего контейнера.

## Ограничения
- Общий бюджет 400,000,000,000 байт; резерв системного раздела 30,000,000,000 байт. Старый лимит 30 GiB загрузок отменён.
- Не менять исходные окружения/данные, не управлять физическим роботом, не запускать тяжёлые задачи одновременно.
- Сохранять альтернативы A–P; установка инструмента не означает выбор метода.
- Изолированная копия ~/uirs/research-lab: исходный репозиторий содержит изменения, native worktree привязан к другому пустому репозиторию ~/uirs. Полный локальный clone без бинарных данных сохраняет исходник.

## Review focus
- Недостаток места, разные файловые системы, распаковка и RAM-backed /tmp.
- Повтор после прерывания: не перетирать чужие/готовые результаты; не принимать повреждённые файлы.
- Конкурирующие очереди и процессы: общий lock, только свои process groups.
- Отсутствующий/stalled ROS clock, неподтверждённый Gazebo, timeout и stop в finally.
- Утечка GT и неверные заявления об accuracy при нулевом покрытии.

## Task 1: аудит и baseline
- [x] Сохранить команды/версии, SHA, веса, размеры, результаты EXP020–022; проверить provenance и покрытие.
- [x] Воспроизвести падающий тест; исправить только доказанную причину, полный unittest.
Files: docs/LAB_AUDIT_2026-11-29.md, tests/test_exp021_reference_selection.py, .lab/logs/.

## Task 2: установка и очередь
- [x] Тесты: резерв диска, budget, corrupted checksum, повторный запуск, timeout, конфликт lock.
- [x] uirs/research/lab.py: disk_preflight(root, additional_bytes), hash_file(path), run_job(argv, output, timeout).
- [x] scripts/lab_install.py: dry-run, isolated env, lock with hashes, official PyPI wheels, resume stages, реестр версий и лицензий.
- [x] configs/lab/: manifest, первая группа pycolmap/Open3D/evo/NetworkX/FAISS; отдельные планы остальных групп.
- [x] Реальная установка и scripts/lab_smoke.py: 3D roundtrip, pose error, graph, retrieval, реконструкция/геометрия.
- [x] scripts/lab_queue.py: последовательные задания, профили RAM/VRAM/disk, промежуточный JSON и логи.

## Task 3: Gazebo
- [x] Тесты конфигурации, simulator guards, swept clearance, speed/time bounds.
- [x] scripts/lab_simulation.py и ROS runner: dry-run, isolated ROS/Gazebo master, readiness, краткий first_room, отдельные bags, export, контроль качества.
- [x] Запустить реальный короткий first_room; сохранить непустые кадры, отсутствие GT в sensors, timestamps и contact sheet.
- [x] Small House: assets + существующий survey, не выдумывать collision-free маршрут. Дальнейшая автоматизация дома только после проверки геометрии.

## Task 4: итог и review
- [x] Полный unittest, smoke, git diff --check; независимый review изменений по executing-plans.
- [x] Дополнить PROJECT_STATE/PLAN/README фактами, командами, ограничениями и следующими задачами. Сохранить компактные результаты в docs/lab_evidence, большие файлы в .lab/data.

## Ledger
2026-11-29: base f4a4343490ee5a74f227eaf7e49cb713b29a561c, branch codex/research-lab-2026-11-29. Исходник 87acde0, удалённая ветка содержит дополнительный реестр кандидатов. Прочитан. Baseline: 56 tests, 1 failure (старые координаты table в fixture).
Ruling: локальная изолированная копия вместо worktree — native tool указывает на пустой другой repo; исходный .git не изменён. Цена: отдельная ветка нуждается в последующем переносе/PR.

2026-11-29: этап инфраструктуры сохранён. Дополнительные journal checks отменены пользователем; test-tools env установлен, но pytest не запускался. Новый приоритет — AWS Small House, независимая RGB-D камера, научные методы и сравнения.
