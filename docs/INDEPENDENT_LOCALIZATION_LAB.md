# Small House: независимые наборы, Keyviews и геометрия

Этап 29–30 ноября 2026, продолжение коммита `61b3b4f`. Это измеренный
контролируемый пилот, не окончательный выбор стека и не обследование всего дома.
Исторические эксперименты и приложение журнала повторно не проверялись.

## Данные и границы выводов

Три отдельных запуска Gazebo дали **96 reference + 48 validation + 48 query**.
Reference: шесть пространственных anchors, высоты0.85/1.35м, восемь yaw через45°.
Validation: смещение(-0.13,+0.12)м, высота1.05м, yaw+12°.
Query: смещение(+0.22,-0.15)м, высота1.2м, yaw+24°.
RGB320×240; HFOV70°; номинальное угловое перекрытие25° (≈36% ширины).
Это не гарантия перекрытия видимых поверхностей: его дополнительно характеризуют
измеренные визуальные связи. Позиции покрывают общую жилую зону, не все комнаты.

Все192RGB имеют разные SHA256; кадры не делились из одной записи.
Однако условия освещения/мебели одинаковы: эти наборы **не являются независимыми
доменами** и не заменяют реальные проходы робота. Минимальная доля валидной глубины:
reference0.766, validation0.875, query0.851; доля depth<0.3м равна0.
Эти проверки не доказывают отсутствие камеры внутри любой возможной геометрии.

Шесть прямоугольных областей `configs/scenarios/house-areas-v2.json` заданы до
локализации. Границы полуоткрытые; вне областей — unknown; пересечение областей
считается ошибкой разметки. Это **экспериментальные ячейки**, не семантические комнаты
и не доказанные компоненты свободного пространства. В этом query все48видов относятся
к известным областям; качество обнаружения неизвестных мест здесь не измеряется.

`lab_prepare_splits.py` создаёт отдельные `*-rgb.json` с id/path/hash и отдельные
`*-labels.json`. GT доступен только разметчику/evaluator; reference labels — разрешённая
часть карты. RGB scoring не читает poses, depth, labels или acquisition config.

[Покрытие](lab_evidence/2026-11-30/independent-localization/split-coverage.png) ·
[Контактный лист](lab_evidence/2026-11-30/independent-localization/contact-sheet.png) ·
[Аудит кадров](lab_evidence/2026-11-30/independent-localization/split-audit.json).

## RGB-локализация и выбор Keyviews

SIFT≤512признаков, ratio0.8, mutual nearest matching. Score пары — максимум числа
RANSAC inliers для fundamental matrix и homography, порог2pixels, seed42.
Homography сохраняет случаи вращения/плоских поверхностей. Это эвристическая мера
визуальной совместимости, **не вероятность и не доказательство 3D-соседства**.
Часть слабых связей может быть ложной. Данные scores сохраняются один раз для
reference×reference, validation×reference, query×reference.

Условие визуального ребра: `min(score(i,j),score(j,i)) >= threshold`, i≠j.
При порогах8/16/32 получено1620/470/143рёбер на96вершинах.
Greedy максимизирует число вершин в объединении закрытых соседств выбранных видов;
при насыщении coverage оставшийся бюджет заполняется по стабильному порядку.
Таким образом uniform и greedy всегда используют ровно12/24/48эталонов.
Лексикографическое разрешение равных gains воспроизводимо, но само по себе не
имеет геометрического смысла. Сохраняется исходный acquisition order.

По месту используется max score его эталонов; число эталонов на место не выровнено
и остаётся фактором этого опыта. Порог принятия8/16/32 выбирается **только по validation**:
полезность `(число верных − число принятых неверных)/N`; отказ даёт0.
Затем сохраняются frozen configurations, после них query predictions, затем читается
query truth. Все заранее объявленные графовые пороги публикуются; лучший вариант
по query не объявляется выбранным методом.

При нулевом score или равенстве максимальных оценок разных мест — отказ.
Recall@3 включает только места с положительным score; равные положительные scores
упорядочиваются лексикографически (в том числе на границе Top-3). Отдельно сохраняются
raw Top-1, accuracy с отказами, accepted accuracy, число ошибок и macro recall.
Поле `confident_errors` означает **принятые ошибки**, а не калиброванную уверенность.
Ошибка первоначального Recall@3 с нулевыми кандидатами исправлена отдельным тестом;
опубликованные ниже JSON пересчитаны по тем же сохранённым scores.

| Эталоны | Uniform: верных /48 | Greedy τ=8 | Greedy τ=16 | Greedy τ=32 |
|---:|---:|---:|---:|---:|
|12|8|6|17|20|
|24|14|9|25|26|
|48|39|16|30|37|
|96, все|42|—|—|—|

Отказы входят в знаменатель. Полный набор: accuracy87.5%, Recall@3=100%.
Измеренный вывод: большой coverage на слабом визуальном графе не гарантирует
качество локализации новых изображений. Порог и бюджет существенно влияют на результат.
Выборка мала, поэтому сравнение не является общим рейтингом методов.

[График](lab_evidence/2026-11-30/independent-localization/keyview-sensitivity.png) ·
[Метрики](lab_evidence/2026-11-30/independent-localization/localization.json) ·
[Замороженные конфигурации](lab_evidence/2026-11-30/independent-localization/frozen-configurations.json).

## RGB-реконструкция

Общий поднабор: шесть reference кадров с одинаковым yaw и нижней высотой, по одному
на anchor, выбранные до реконструкций. PyCOLMAP получает известную K; MapAnything
и MASt3R получают только RGB и сами оценивают intrinsics. Никакой истинной глубины
или позы при реконструкции нет. Разрешения предобработки различаются: COLMAP исходные
320×240; MapAnything longest-side280; MASt3R штатный loader size512. Это не сравнение
при равной вычислительной стоимости.

MASt3R: pair pointmaps на полном графе + **DUSt3R PointCloudOptimizer**,100итераций,
MST initialization. Это не полный MASt3R-SfM sparse pipeline.
MapAnything:6видов, memory-efficient inference, minibatch1, bf16.
PyCOLMAP: SIFT2048, exhaustive matching, incremental mapping с local/global BA,
фиксированные intrinsics. В логе есть ошибки Cholesky при BA; зарегистрировано
лишь2/6кадров и33точки. Успешный процесс не означает полноценную реконструкцию.

При экспорте COLMAP исправлена коллизия имён `rgb.png`: ID определяется по полному
разрешённому пути. Модель переэкспортирована без повторного SfM; исходный ошибочный
экспорт сохранён в локальном журнале попыток.

Оценка фиксирует первую позу каждой компоненты и подбирает один положительный масштаб
`s=max(0,Σ p̂ᵢ·pᵢ / Σ||p̂ᵢ||²)` только в evaluator. Корень исключён из ошибок.
Такое выравнивание масштаба **не измеряет точность метрического масштаба**.

| Метод | Позы /6 | Медиана rotation | Медиана position после scale alignment |
|---|---:|---:|---:|
|PyCOLMAP|2|4.33°|0.293м (лишь1некорневая поза)|
|MapAnything|6|0.395°|0.171м|
|MASt3R + global alignment|6|0.413°|0.108м|

Масштабы evaluator:0.129/0.632/2.656соответственно. Плотная геометрия нейросетей
сохранена, но её поверхностная точность пока не измерена. Шесть видов и разная
полнота реконструкций недостаточны для выбора победителя.
[Результаты](lab_evidence/2026-11-30/independent-localization/reconstruction.json).

## RGB-D и Pose Graph Optimization

Отдельные запуски `--sensor-mode rgb` и `--sensor-mode rgbd`: RGB не загружает depth.
На15парах общего шестикадрового поднабора выполнены SIFT и SuperPoint+LightGlue.
RGB оценивает essential pose без масштаба; RGB-D — PnP по истинной сенсорной depth
первого кадра. Эти режимы не объединяются в один рейтинг качества.

PGO использует только RGB-D edges с≥12inliers; по9SIFT и15LightGlue связей.
Для поз `X_i=T_component_camera_i` и измерений `Z_ji` предсказание `inv(X_j)X_i`.
Остаток: `[Log(R_ZᵀR_pred)/0.1rad, (t_pred−t_Z)/0.1m]`.
SciPy least_squares, soft_l1, максимум100оценок; по одному фиксированному корню
на компоненту. Это раздельный residual вращения/переноса, не полный SE(3)Log.
Весовые масштабы задают допущение об ошибках, а не измеренную covariance.
Ни GT, ни physical topology не входят в оптимизатор.

| RGB-D matcher | Forest position | PGO position | Forest rotation | PGO rotation |
|---|---:|---:|---:|---:|
|SIFT|0.109м|0.057м|0.677°|0.947°|
|SuperPoint+LightGlue|0.073м|0.079м|0.774°|0.849°|

Медианы по5некорневым позам. Оба оптимизатора сошлись и снизили внутренний residual,
но GT-ошибка улучшилась не везде. Это основание исследовать отбраковку связей,
робастные веса и BA, а не обещать автоматическое устранение дрейфа.
[PGO](lab_evidence/2026-11-30/independent-localization/pgo.json) ·
[Графики геометрии](lab_evidence/2026-11-30/independent-localization/geometry-comparison.png).

## Инструменты и ресурсы

XFeat: официальный `verlab/accelerated_features`, commit
`e92685f57f8318b18725c5c8c0bd28c7fe188d9a`, Apache-2.0, веса6,247,949bytes.
Центральное хранение использует hardlink к pinned checkout, без дополнительной копии
payload. SHA256 и лицензия сохранены в реестре. CPU feature extraction на6query кадрах
проверен; XFeat ещё не участвовал в сравнении локализации.
`tqdm4.70.1` добавлен из уже скачанного официального wheel в лабораторный CPU env;
lockfile дополнен хешем. Рабочие ROS/CUDA-окружения не изменялись.

Нейросети запускались последовательно. MapAnything:≈38.7с, sampled RSS4.52GB,
PyTorch peak allocated2.49GB; MASt3R:≈62.8с, RSS6.49GB, allocated3.33GB.
Device-wide peak2750/3670MiB включает другие процессы и отличается от allocator peak.
Нулевые sampled peaks коротких CPU-задач означают пропуск пика монитором, не нулевую RAM.
Gazebo host RSS относится к клиенту podman; container RSS находится в capture/status.json.
Свободное место и консервативный бюджет: [capacity.json](lab_evidence/2026-11-30/independent-localization/capacity.json).

## Команды и продолжение

Все команды из корня `research-lab`. Очереди пропускают только неизменившиеся успешные
задачи с целыми выходами. После изменения кода конфиг считается новой задачей;
для анализа старых артефактов используйте сохранённые пути, не перезапускайте inference.

```bash
python3 scripts/lab_queue.py configs/lab/house-splits-v2.json --execute
# lab_prepare_splits.py --reference <capture> --validation <capture> --query <capture>
#   --areas configs/scenarios/house-areas-v2.json --output <new-dataset-directory>
python3 scripts/lab_queue.py configs/lab/house-scores-v2.json --execute
bash scripts/lab_fetch_xfeat.sh
python3 scripts/lab_queue.py configs/lab/house-geometry-v2.json --execute
python3 scripts/lab_queue.py configs/lab/house-geometry-matches-v2.json --execute
python3 scripts/lab_queue.py configs/lab/house-geometry-pairs-v2.json --execute
python3 scripts/lab_queue.py configs/lab/house-pgo-v2.json --execute
```

Точные argv для дешёвых evaluator сохранены в
`configs/lab/house-localization-v2-command.json` и
`configs/lab/house-reconstruction-evaluate-command.json`; перед повтором поменяйте
`--output` на новый каталог. Полные run records: [runs.json](lab_evidence/2026-11-30/independent-localization/runs.json).
Камера и модели поддерживают общие явные RGB manifests, поэтому методы можно запускать
независимо. Для возобновления camera есть `--resume-from`; score rows сохраняются
атомарно с input signature. Прерванные neural runs сохраняются как отдельные попытки,
но **внутреннее состояние нейросетевого inference пока не возобновляется**.

Физическая карта остаётся незавершённой: physical_edges пусты, визуальные связи
не используются для маршрутов. Добавлен проверяемый запрет принимать visual similarity
как evidence физического ребра. Для настоящего graph localization следующему этапу
нужны проверенные collision-aware переходы/проходы и временные последовательности
query; телепортации разных yaw нельзя выдавать за непрерывный маршрут робота.
Также остаются расширение на другие комнаты, unknown queries, альтернативные
retrieval descriptors и сравнение поверхности реконструкций. Реестр A–P остаётся открытым.
