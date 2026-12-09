# Loop House: ошибки VPR и проверка локальной геометрией

## Протокол

Сравнивались только открытые RGB reference (42 кадра) и development
(30 кадров). Из reference 14 переходных кадров не превращались в класс
`transition`: карта содержит 28 эталонов десяти мест. В development
оцениваются 20 известных кадров; десять переходных кадров не входят в
Top-K. Calibration и test не читались. Места получают максимальный cosine
по своим эталонным ракурсам; Top-K считает **разные места**, а не кадры.

Повторные RGB-пиксели исключаются при диагностике reference методом
leave-one-out. Эта проверка использует то же освещение и тот же маршрут,
поэтому не является независимой оценкой. CosPlace и EigenPlaces взяты из
предыдущего запуска; MixVPR и BoQ впервые обработали все 72 кадра на CPU,
по одной загруженной модели. MixVPR: 71 вычисленный дескриптор, один
повторно использованный, 16,0 с; BoQ: 71+1, 33,9 с. Кэш связан с SHA
изображения и весов, test в нём отсутствует.

| Модель | Размер вектора | Reference LOO Top-1/3/5 | Development Top-1/3/5 |
|---|---:|---:|---:|
| CosPlace | 512 | 0,286 / 0,536 / 0,571 | 0,55 / 0,75 / 0,85 |
| EigenPlaces | 512 | 0,357 / 0,500 / 0,571 | 0,45 / 0,70 / 0,85 |
| MixVPR | 512 | 0,214 / 0,464 / 0,500 | 0,30 / 0,70 / 0,75 |
| BoQ | 16384 | 0,321 / 0,464 / 0,571 | 0,50 / 0,70 / 0,85 |

Малые доли получены на 20 development и 28 reference запросах; разница
в один кадр меняет метрику на 0,05/0,036. Это диагностика сцены, а не
обоснование окончательного выбора модели.

## Конкурирующие места и факторы

У всех моделей два development кадра с `rgb_std<10` ошибочны: W2
`development_005` и E0 `development_023`. Второй имеет `rgb_std≈0,8` и
азимут на π от ближайшего ракурса E0. Это совместное влияние фактуры
и ориентации; разделить причины по этим данным нельзя. Между reference
и development меняется освещение, но одновременно меняются траектория
и направления, поэтому изолировать эффект света также нельзя.

Из 20 известных запросов 9 имеют разницу азимута ≥1,5 рад до ближайшего
эталона того же места. У CosPlace правильно 4/9 против 7/11 при меньшей
разнице; у EigenPlaces 2/9 против 7/11; у MixVPR 0/9 против 6/11;
у BoQ 0/9 против 10/11. Это наблюдаемая связь, не причинная оценка.
Распределение reference ракурсов неравномерно: C0 — 6, C1/E1 — по 4,
остальные места — по 2. Поэтому `max`-агрегация сама по себе даёт местам
с большим числом видов больше возможностей получить высокий score.
Повторяющиеся ошибки: E2→E0, W2→C2, E1→C0, S→C2; подробные списки,
матрицы ошибок, сходства и направления камер сохранены в
[`loop-house-vpr/`](lab_evidence/2026-12-09/loop-house-vpr/).

## SIFT после CosPlace

Для каждого из 20 запросов взяты три лучших **разных** места CosPlace и
по одному наиболее похожему эталонному кадру каждого места: 60 пар.
SIFT(512) + взаимная ratio-проверка + F-RANSAC(1,5 px) измерили число
геометрических инлайеров. Наивное переупорядочение трёх мест только по
числу инлайеров дало Top-1 **0,45** вместо 0,55 у CosPlace. Потолок
Top-3 кандидатов был 0,75. Это отрицательный результат для конкретного
правила; фундаментальная матрица не различает идеально плоскостные
сцены и не даёт метрический масштаб. Подбор порога/весов по test не
проводился. [Пары и числа](lab_evidence/2026-12-09/loop-house-vpr/cosplace-sift.json),
[график инлайеров](lab_evidence/2026-12-09/loop-house-vpr/cosplace-sift.png).

## Воспроизведение

```bash
OMP_NUM_THREADS=1 PYTHONPATH=. .lab/envs/mixvpr-cpu/bin/python scripts/lab_loop_house_mixvpr.py
OMP_NUM_THREADS=1 PYTHONPATH=. .lab/envs/local-matching/bin/python scripts/lab_loop_house_boq.py
for model in cosplace eigenplaces mixvpr boq; do
  MPLCONFIGDIR=/tmp/mpl-uirs PYTHONPATH=. .lab/envs/cpu-geometry/bin/python \
    examples/library/diagnose_loop_house_vpr.py --model "$model"
done
OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-uirs PYTHONPATH=. \
  .lab/envs/local-matching/bin/python examples/library/verify_loop_house_vpr_sift.py
```

Следующий опыт должен добавлять независимые development проходы с
контролем ориентации и освещения. Перед открытием test нужно выбрать
методы и правила отказа на development, а calibration использовать
только для калибровки уверенности.

## Два дополнительных открытых прохода

После первичной диагностики сняты `development_reverse` и
`development_cross`: по 30 RGB-D кадров в том же варианте света
`day_side`, но с другими маршрутами, seed, направлениями и высотой
камеры. Оба задания завершились `passed`; проверены SHA, K, depth и
раздельные GT. Минимальная доля валидной глубины 0,950 и 0,912.
Сырьё лежит в `.lab/queue`, компактные [аудит и контактные листы](lab_evidence/2026-12-09/loop-house-vpr/development-extensions-audit.json)
сохранены в Git. Из 60 новых дескрипторов CosPlace 55 вычислены, пять
повторно использованы по идентичным RGB.

При неизменной reference карте CosPlace на 20 известных кадрах каждого
прохода дал Top-1/3/5 **0,60/0,85/0,90** (reverse) и
**0,20/0,65/0,70** (cross). У reverse лишь три кадра имеют разницу
азимута ≥1,5 рад до ближайшего эталона того же места: правильных 0/3;
для остальных — 12/17. У cross таких кадров девять, правильных 1/9;
даже среди 11 кадров с меньшей разницей правильных только три.
Следовательно, ориентация важна, но не объясняет все ошибки cross.

Аудит выявил побайтово одинаковое почти пустое RGB у
`development_023`, двух кадров reverse и трёх кадров cross. Эти
независимые *сессии* не дают независимого визуального свидетельства для
таких кадров. Их нельзя удалять после просмотра результатов: они
характеризуют слепую область сцены и требуют заранее объявленной
политики качества/отказа. Результаты всех трёх development проходов
по-прежнему диагностические, без слепого test.

```bash
python3 scripts/lab_build_loop_house_development.py
python3 scripts/lab_queue.py configs/lab/loop-house-development-extensions.json --execute
PYTHONPATH=. .lab/envs/scene-geometry/bin/python examples/library/audit_loop_house_development_extensions.py
PYTHONPATH=. .lab/envs/scene-geometry/bin/python scripts/lab_prepare_loop_house_dataset.py --include-extensions
OMP_NUM_THREADS=2 PYTHONPATH=. .lab/envs/local-matching/bin/python \
  scripts/lab_vpr_descriptors.py --dataset .lab/datasets/loop-house-v1 \
  --model cosplace --output .lab/features/loop-house-v1/cosplace \
  --splits development_reverse development_cross
```
