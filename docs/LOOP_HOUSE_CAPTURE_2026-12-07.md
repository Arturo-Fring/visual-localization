# Первые наблюдения Loop House и динамический пилот youBot

## Сбор и контроль ресурсов

На хосте `gz sdf -k` подтвердил все четыре варианта SDF.
Пилот из трёх кадров запущен через `configs/lab/loop-house-camera-pilot.json`.
После добавления ориентиров на обычные стеновые переходы RGB-std бокового
вида вырос с 5,2 до 25,4; участок E1–E2 оставлен гладким. Обе версии
пилота и их SHA сохранены в `.lab/queue/loop-house-camera-pilot/`;
они исключены из исследовательских split.

Последовательно записаны **42 reference** и **30 development** RGB-D
кадров в отдельных мирах с разным освещением. Очередь имела порог
`MemAvailable≥2,5 ГБ`, единичный запуск Gazebo и контроль 30 ГБ резерва
диска. Обе сессии завершились `passed` за 35,2 и 28,1 с; пик суммарного
RSS внутри контейнера — **0,81 ГиБ** для каждой. Загрузка GPU этими
операциями не требовалась. Полные sensor RGB/depth и отдельные GT-позы
остаются в игнорируемом `.lab`; [аудит SHA и качества](lab_evidence/2026-12-07/loop-house-capture/audit.json),
[reference-лист](lab_evidence/2026-12-07/loop-house-capture/reference-sheet.png),
[development-лист](lab_evidence/2026-12-07/loop-house-capture/development-sheet.png)
сохранены компактно в Git.

Минимальная доля валидной глубины: **0,937** reference и **0,904**
development. Запрошенные и фактические позы совпали численно. Пять
reference-кадров и два development-кадра имеют `rgb_std<10`;
`reference_020` и `reference_023` побайтово одинаковы. Между сессиями
побайтовых RGB-дубликатов нет. Эти изображения не удалены: низкая
текстурность и повторы важны для диагностики, но при отборе эталонов
дубликаты нужно учитывать.

Готовый сенсорный индекс `.lab/datasets/loop-house-v1/{reference,development}.json`
содержит только ID, RGB-путь и SHA. Метки мест и GT-позы находятся
отдельно в `evaluation/`. Модельным скриптам не передаются ни depth,
ни GT, когда исследуется RGB-only локализация. Роль `transition`
обозначает середину физического ребра; это не единое топологическое место.
Отдельно сняты **45 calibration** RGB-D кадров: статус `passed`,
минимальная доля валидной глубины **0,931**, два кадра с `rgb_std<10`.
Побайтовых RGB-дубликатов между тремя сессиями нет. Calibration не
использовалась для выбора эталонов или настройки Pair Margin. Test пока
не снималась и остаётся закрытой до фиксации протокола оценки.

## Переход виртуального youBot

Отдельный маршрутный пилот W0→C0→E0 проверил два физических перехода
на **8 м**. Первая попытка достигла обеих точек и сохранила sensor/GT bag,
но очередь остановила финальную очистку по лимиту 180 с; статус этой
попытки — `timeout`, её данные не входят в результат. При повторе запись
ограничена 95 с симуляции, лимит очереди увеличен до 240 с: и очередь,
и сценарий завершились `passed`. Экспортировано **96 RGB-кадров**;
колёсная одометрия и команды находятся в sensor bag, GT — в отдельном.

Максимальное поперечное отклонение от оси сертифицированного маршрута —
**0,0347 м**, 95-я квантиль — **0,0100 м**, ошибка последней сохранённой
позы относительно цели — **0,0347 м**. Движение заняло 73,8 с симуляции,
полный цикл с записью, экспортом и очисткой — 220 с реального времени.
Пик RSS контейнера — **1,39 ГиБ**, максимум измеренной VRAM — 119 МиБ.
Все процессы Gazebo после работы остановлены. [Числа](lab_evidence/2026-12-07/loop-house-capture/route-pilot.json)
и [GT-траектория](lab_evidence/2026-12-07/loop-house-capture/route-pilot.png).
Два проверенных ребра не подтверждают проходимость остальных 13.

## Воспроизведение

```bash
python3 scripts/lab_queue.py configs/lab/loop-house-camera-pilot.json --execute
python3 scripts/lab_queue.py configs/lab/loop-house-reference-development.json --execute
python3 scripts/lab_queue.py configs/lab/loop-house-calibration-capture.json --execute
PYTHONPATH=. .lab/envs/scene-geometry/bin/python scripts/lab_prepare_loop_house_dataset.py
PYTHONPATH=. .lab/envs/scene-geometry/bin/python examples/library/audit_loop_house_captures.py --include-calibration
python3 scripts/lab_queue.py configs/lab/loop-house-route-pilot.json --execute
MPLCONFIGDIR=/tmp/mpl-uirs .lab/envs/scene-geometry/bin/python \
  examples/library/audit_loop_house_route_pilot.py
```

Очередь повторно использует успешные checkpoint; новая версия входа
создаёт новую попытку, не удаляя старые записи. Запускать маршрут только
в изолированном ROS-контейнере с виртуальным youBot. Для полного графа
нужны самостоятельные динамические проходы по остальным рёбрам.
