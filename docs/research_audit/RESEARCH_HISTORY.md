# Что менялось в codex/dust2-routes

[Границы](AUDIT_COVERAGE.md) · [Реестр](EXPERIMENT_REGISTRY.csv) · [Материалы](EVIDENCE_INDEX.md) · [Исполнение](ARCHITECTURE_MATRIX.md) · [Технологии](TECHNOLOGY_AUDIT.md) · [Гипотезы](HYPOTHESIS_REGISTRY.md) · [Концепция](SCIENTIFIC_CONCEPT.md) · [Пробелы](RESEARCH_GAPS.md)

**Главный результат аудита.** Ветка несколько раз меняла определение успеха. Наиболее убедительное объяснение резкого падения качества даёт возврат предыдущего локализатора на общей Wheel. На тех же изображениях Joint редко получал правильную позу среди кандидатов. На реальных данных картина неоднородна. На Chess потеря происходит преимущественно при принятии решения, на части коридора даже выбор с подсказкой не нашёл бы правильного варианта. Ни одно число не характеризует сразу все эти режимы.

## 12 декабря. Что можно увидеть и где можно ехать

**D01–D11.** В [пилоте](../DUST2_ORIGINAL_PILOT.md) исследовали проекцию и оптическую глубину. [Встречная съёмка](../DUST2_ORIGINAL_EXTENDED.md) дала 70 опорных и 73 контрольных кадра. Затем при фиксированном бюджете сравнили оборот на месте и распределение направлений. Даже правильная проекция не исключала отдельных сбоев глубины. У [глобального обследования](../DUST2_GLOBAL_SURVEY.md) сходство описаний 0,777 между G14 и G26 при расстоянии 84,62 м и нулевом перекрытии показало риск ложной связи. Видимость и физическое движение потребовали разных графов.

Изменение порогов прореживания пути экономило узлы, но не разрешало пропущенные обходы. В [Wheel](../../scripts/dust2_study/WHEEL.md) отдельно проверяли опору на уклоне, ступени и объём. Сеть 9677 вершин в 97 частях отличается от сети 4980 вершин для Relay. Возврат к спорным проходам 17 декабря подтвердил два случая влияния визуальных эффектов. Ещё три связи потребовали виртуальных пандусов. Число 92 относится к изменённому рельефу. W01 использует исходные 97 частей.

**A01–A06, M01–M06.** [Anchor](../DUST2_ANCHOR.md) ответил, насколько хорошо RGB определяет место, если карта известна. На 640 тестах 311 у EigenPlaces и 625 у полной геометрии, с восемью отказами. В другом рендере все 56 первых проб закончились отказом. На отдельном наборе из 164 LightGlue вернул много решений, проверка геометрии снизила число дальних ошибок с 42 до двух. Перенос между рендерами остался самостоятельной проблемой.

[Motion](../DUST2_MOTION.md) снял требование готовых поз. Последовательные пары раздробили модель, добавление визуальных возвратов подняло результат сырого PnP с 64 до 93 верных мест из 95. Точная форма после подбора подобия по эталону скрывала ошибку масштаба. На четырёх проездах одинаковые оценки дали 986 совпадений по своим местам и 999 по меткам Anchor из 1014. Коммит 2d93f0a восстановил пятикомпонентные позы запросов и проверку воспроизведения кадров. Он не добавил независимую выборку.

## 13 декабря. От сборки карты к границам распознавания

**AT01–AT06.** В [Atlas](../DUST2_ATLAS.md) точность отдельных девятикадровых окон не предсказала дрейф цепочки. В Mid даже Pi3X накопил ATE 3,636 м. Выбран совместный SfM с двумя типами треков, очисткой ядра и мостами через интервалы без опор. На Court и Vault совпадений с контрольной сетью стало 142 вместо 90 из 149. Фильтрация и заполнение пропусков влияют на разные множества камер. В Vault у 15 мест есть все 105 визуальных пар и только 23 наблюдавшихся перехода.

**T01–T05.** [Topology](../DUST2_TOPOLOGY.md) разделила адрес области и непрерывную часть допуска корпуса. Штраф за малый просвет помог на Mid и Vault, а Court остался на 153/200. Одно ребро 58–59 входило в 43 маршрута с проблемами. При [исправлении fc7d828 → 2514f49](https://github.com/Arturo-Fring/visual-localization/compare/fc7d828...2514f49) устранены замыкание краёв сетки и повторные пересечения границы, пересмотрены четыре ребра. Оба расстояния при проверке области переведены в метры, строгих совпадений стало 1546 вместо 1547. Для одной выдачи возможны три разных отчёта. Ближайшая метка верна 1696/1800, строгая 1546/1800, условно среди покрытых 1546/1620.

**F01–F05, L01–L03.** [Field](../DUST2_FIELD.md) оценивал вероятность удачной регистрации до наблюдения. При одинаковом числе поворотов в двух сериях стало больше попаданий по XY в 25 см. Однако в одном проходе Vault при прогнозе 0,832 не было ни одного успеха из 150. Досъёмка новых позиций дополнительно требовала включения в карту, удалось 43 из 70. [Lattice](../DUST2_LATTICE.md) сравнил кандидатов двух карт и ввёл явную цену ошибки. На repeat оба варианта риска дали 1339 точных результатов из 1442 внутри, интервал разности включал ноль. Сложность передачи сообщений не получила самостоятельного обоснования.

**X01–X07.** В [Transfer](../TRANSFER.md) повторяющиеся интерьеры Office нарушили предположения Motion. Переход на два RGB-D обхода дал метрические связи. Отдельный дефект обработки пустых SIFT в квартире приводил к NaN. Исправление 0484099 изменило число компонент с семи до одной и подняло контроль HLoc с 1602 до 1697. Замороженный Lattice дал 911, переобученный temporal 1739 из 2266 по совместному критерию. У последних различаются обучение и доступные виды. На frontier выросли как успехи, так и выдачи вне маски.

## 14 декабря. Два разных способа обойтись без готовой мировой карты

**R01–R08, ST01–ST02.** [ROOM](../ROOM.md) использовал почти горизонтальное движение и структуру стен. Стерео с учётом роста ошибки дальности оказалось пригодно в обеих сценах. Более заполненная нейросетевая глубина не спасла сборку Office. В потоке 1712 мест у plain против 1718 у обученного варианта из 2126. Редактор [STUDIO](../STUDIO.md) позволил проверить, какое препятствие и какой профиль разрывают путь. Ручная правка Replica для 60 см не входит в итоговый base.

**Y01–Y09.** [Relay](../RELAY.md) использовал сеть локальных панорам. После сравнения на test и repeat был зафиксирован [протокол blind](../../scripts/relay/BLIND.md). Fresh обновляет геометрию по текущему кадру при срыве регистрации. В blind доля XYZ в радиусе 0,5 м выросла с 7987 до 8200 из 8640, дальних ошибок стало 3 вместо 26. Сумма 8200 верных, 10 остальных принятых и 430 отказов даёт весь знаменатель. Среди 430 были 240 закрытых кадров. Проверялось расстояние в базисе опоры без порога на угол. Точных адресов S было 8070. Дополнительная доводка до 8107 получена уже после открытия серии. Вариант filter_union дал 8239 правильных, но 14 дальних. Выбор time отражает цену ложной выдачи.

## 17 декабря. Упрощение и цена разрывов

**S01–S14.** [Survey Lab](../SURVEY_LAB.md) убрал предположение о равномерном шаге. Перезапуск после потери опоры позволил пройти Office, оставив 34 компоненты. Синтетические промежуточные виды уступили реальным при равном бюджете. Спектральная регистрация увеличила число истинных дальних связей со 124 до 297, число ошибочных выросло с 41 до 461. На Chess 05 с вставками TUM лёгкий поток дал 198/200 при отсутствии выдач на 90 чужих кадрах. Это конкретная последовательность, с иной логикой выбора, чем поздний Relay.

**J01–J10, G01–G08.** [Joint](../SURVEY_JOINT.md) восстановил связь через промежуточные RGB-D кадры. Все 1516 соседних шагов Office выдержали проверку, адреса стали точнее. Применение того же принципа на TUM walking оставило 11 частей при 101/101 локальных попаданиях. [Парный контроль Office](../REGRESSION.md) объяснил 101 потерю из 450 по первой неудачной стадии — направление 28, поиск 25, регистрация 16, порог 23, ранжирование 9. Это разбиение причин по правилу диагностики. Нельзя перемножать доли наличия близкого вида и точного PnP, решение бывает успешным и с дальней опорой. При тех же 852 видах охват двух направлений поднял число попаданий с 349 до 385.

## 18 декабря. Обратная проверка регрессии

**P01–P04, B01–B05.** В [сериях сопровождения](../REGRESSION.md#passive) повторное построение пар давало выигрыш в Office. Одно обновление всех треков уступило сохранению резерва. Изменение частоты влияет и на число промежуточных наблюдений. Вмешательства в BA разделили влияние оптимизатора и невязок. Более точная производная не исправила деградацию. На Stairs важнее оказались проходы с другими направлениями. Коридор проверялся раздельно на наличие перекрытия и на отказ.

**W01–W09.** [Условия](../../scripts/regression/PROTOCOL.md) зафиксированы до парного сравнения, сами кадры к этому моменту открыты. [Общие данные](../lab_evidence/regression/wheel_relay.json) дают следующий разбор 3356 кадров движения.

| Этап | Правильная гипотеза или ответ | Что менялось |
|---|---:|---|
| Есть в восьмёрке Joint | 1339 | Верхняя граница выбора из готового множества |
| Выдал Joint | 1204 | При повторе на checked 1201 |
| Есть у прямых регистраций Relay | 3188 | Поиск, дескрипторы, фильтры, решатель и бюджет |
| После объединения | 3208 | Геометрия соседних опор |
| С LK | 3288 | Перенос пар с новым PnP |
| Выдал time до Fresh | 3221 | Выбор с возможностью отказа |
| Выдал Relay Fresh | 3269 | Дополнительная регистрация |
| Выдал Relay с истинными станциями | 3270 | Диагностический контроль |

У Joint идеальный выбор из восьмёрки мог вернуть максимум 135 поз, до Relay не хватало 2065. Замена только привязки Joint на checked дала −3. В парном срезе из 335 замена одного глобального поиска подняла наличие с 145 до 199, AP3P до 215, тест отношения до 246. У комплекта RootSIFT и AP3P получилось 301. Это сравнение процедур, включая разные фильтры Z. При сбросе памяти Relay всё ещё дал 303 против 106 у Joint. Вывод о потерянной стадии обоснован без предположения, что весь выигрыш обеспечил один дескриптор.

**Z01–Z03, V01–V02.** [Реальные записи](../FIELD_TRANSFER.md) выявили иной предел. На Chess 05 у Relay 200 доступных, 69 верных и 126 отказов, у простого максимума 200 верных. В corridor1-4 не нашлось ни одной верной позы среди кандидатов, но максимум выдал 24 грубые ошибки. На последнем снимке выбран [стенд для защиты](../EXPERIMENT_PROTOCOL.md) с ROOM, Relay и STUDIO. На обоих известных проездах почти все XY верны, при этом на Replica провалились все 276 выданных путей к выбранной цели. Прототип локализации и гарантия движения имеют разные границы доказательства.


## Журнал фиксаций

Числа показывают изменённые пути внутри одного коммита. Документация и сохранённые результаты вынесены отдельно. Остальное включает код, настройки и веса.

| Дата | SHA | Док. | Данные | Ост. | Сообщение Git |
|---|---|---|---|---|---|
| 2026-12-12 | [25f66bb](https://github.com/Arturo-Fring/visual-localization/commit/25f66bba74788b4425dac9ec0fefd95bceca1a1e) | 10 | 0 | 29 | Add Dust II survey, traversability audit, and route planning tools |
| 2026-12-12 | [f3b47de](https://github.com/Arturo-Fring/visual-localization/commit/f3b47de2109f2c3eb93177189a4c24b802701d43) | 3 | 0 | 13 | Compare Dust II coverage, identify local bypasses and recheck smoothed routes in Rerun |
| 2026-12-12 | [f917551](https://github.com/Arturo-Fring/visual-localization/commit/f917551b69c165401c7887db0fac75010d0cc048) | 4 | 0 | 5 | Check wheeled Dust II routes against inclined support, visible steps and collision geometry |
| 2026-12-12 | [367ccf9](https://github.com/Arturo-Fring/visual-localization/commit/367ccf96cf231f93cb1a7a3ff9c02191b8fe9c26) | 1 | 0 | 10 | Freeze Dust II RGB localization, survey design and evaluation protocol after development |
| 2026-12-12 | [9b85043](https://github.com/Arturo-Fring/visual-localization/commit/9b85043c23615760bde19b0fdc6b65c416ac49b7) | 7 | 8 | 18 | Validate Dust II RGB place localization, graph transitions, transfer and Rerun diagnostics |
| 2026-12-12 | [13ebd10](https://github.com/Arturo-Fring/visual-localization/commit/13ebd102e342057e8f0ceaec0a2ed21b77b28fad) | 1 | 0 | 15 | Freeze RGB mapping and query protocol after Dust II Motion development |
| 2026-12-12 | [88857e4](https://github.com/Arturo-Fring/visual-localization/commit/88857e49bacc31dcade22614065fefc0480c1617) | 1 | 0 | 1 | Specify four held-out traversals and causal validation before inference |
| 2026-12-12 | [c3b81e8](https://github.com/Arturo-Fring/visual-localization/commit/c3b81e891d92a42f208ab0680077d0b3fe459139) | 6 | 5 | 25 | Validate RGB-only Dust II mapping, spatial layers, held-out localization and native Rerun diagnostics |
| 2026-12-12 | [2d93f0a](https://github.com/Arturo-Fring/visual-localization/commit/2d93f0a08bff606f3fab16042bf8762ed19f7f77) | 0 | 0 | 3 | Restore five-component Motion query poses and check exact image replay |
| 2026-12-13 | [c59e592](https://github.com/Arturo-Fring/visual-localization/commit/c59e592773c18bc2a2f433cb4449e3d5c2d18829) | 1 | 0 | 12 | Define Atlas survey and held-out protocol, integrate VGGT, SPARK, MapAnything, DA3, Pi3X and MASt3R solvers |
| 2026-12-13 | [42e2453](https://github.com/Arturo-Fring/visual-localization/commit/42e2453d6a5065c1a2807704dda1a55f308e7e62) | 1 | 0 | 23 | Freeze Atlas transfer with joint SfM tracks, Pi3X gap closure, calibrated dense layers and multi-view ray checks |
| 2026-12-13 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 6 | 14 | 25 | Validate Atlas on Court and Vault, analyse SLAM closures, recover gaps and export Rerun diagnostics |
| 2026-12-13 | [88299d7](https://github.com/Arturo-Fring/visual-localization/commit/88299d7cdfd14dfb3ca1a3b0e6b39f4ed9b2a395) | 1 | 0 | 2 | Specify independent topology tests and generate eight variable-motion passes per Atlas zone |
| 2026-12-13 | [ddc4ff8](https://github.com/Arturo-Fring/visual-localization/commit/ddc4ff82431f28e1879e46dc012156685a3583eb) | 1 | 0 | 21 | Freeze clearance filtration, component routing, causal localization and equal-budget acquisition protocols |
| 2026-12-13 | [7d329be](https://github.com/Arturo-Fring/visual-localization/commit/7d329befb7fecf342b8219c831741803fbf8e3f8) | 1 | 0 | 17 | Audit swept graph edges, add Rerun and freeze independent test of two-frame map fallback |
| 2026-12-13 | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 6 | 43 | 12 | Validate passive localization with a second view bank on 54 runs and document Atlas topology and routing |
| 2026-12-13 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 6 | 24 | 25 | Fix topology transitions, unify causal tracking and correct metric evaluation after fc7d828 |
| 2026-12-13 | [25a4a58](https://github.com/Arturo-Fring/visual-localization/commit/25a4a584987f40f4b29a0de851b133b0308571b3) | 1 | 0 | 13 | Freeze pre-observation localization forecasts and four acquisition strategies after Mid |
| 2026-12-13 | [620c421](https://github.com/Arturo-Fring/visual-localization/commit/620c421aec05a9159abf4ca6494209cf3abaadda) | 1 | 0 | 4 | Define adjacency constrained Ward partition and visual recovery on new stations |
| 2026-12-13 | [2664ff0](https://github.com/Arturo-Fring/visual-localization/commit/2664ff0117176b7c165a00969231831efc0b5322) | 1 | 0 | 9 | Freeze second spatial holdout, feasibility model and turn controls |
| 2026-12-13 | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 1 | 15 | 0 | Checkpoint first Dust II field evaluation and document unfinished controls |
| 2026-12-13 | [5074b97](https://github.com/Arturo-Fring/visual-localization/commit/5074b97c56ef70be08838b7618fc84c97fe759ad) | 1 | 0 | 0 | Freeze spatial extrapolation test and peripheral acquisition controls before third holdout |
| 2026-12-13 | [29c974c](https://github.com/Arturo-Fring/visual-localization/commit/29c974c37f956b36e1a5954c71f1927af723359e) | 1 | 0 | 24 | Extend field beyond topology and freeze independent test of graph versus reset timing |
| 2026-12-13 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 6 | 68 | 17 | Verify risk-directed survey and isolate reset effects on held-out passive RGB streams |
| 2026-12-13 | [071cb91](https://github.com/Arturo-Fring/visual-localization/commit/071cb91bbbac80298348c5c4faa06d4106782862) | 1 | 0 | 9 | Freeze multi-map graph hypotheses, controls and decision costs before scoring new RGB |
| 2026-12-13 | [d7f9888](https://github.com/Arturo-Fring/visual-localization/commit/d7f98889ef63e67f8d9fdf063573401ed02b209c) | 1 | 0 | 10 | Freeze repeated-scene risk estimator and temporal ablations before second evaluation |
| 2026-12-13 | [c75e1d1](https://github.com/Arturo-Fring/visual-localization/commit/c75e1d1c9ccf0dc0c83d0c0ad0daa8236605a60f) | 6 | 7 | 23 | Evaluate multi-map RGB hypothesis graphs, failure recovery and matched controls on two new Dust II streams |
| 2026-12-13 | [979e698](https://github.com/Arturo-Fring/visual-localization/commit/979e698ef7e52cdecb8dd25e7b5d9c7a34357fec) | 1 | 2 | 30 | Record frozen Field and Lattice transfer with Office and Replica RGB streams and HLoc control |
| 2026-12-13 | [0230442](https://github.com/Arturo-Fring/visual-localization/commit/02304429c90f3501df9665be9a1ff80cb13056f0) | 6 | 1 | 24 | Verify RGB-D loop closures and synchronize two surveys in Office and Replica |
| 2026-12-13 | [0484099](https://github.com/Arturo-Fring/visual-localization/commit/048409980cd7ed707755854ca0d199e8df1e6cd0) | 1 | 0 | 15 | Fix empty-frame pooling and freeze candidate scoring and independent boundary controls before evaluation |
| 2026-12-13 | [efbf168](https://github.com/Arturo-Fring/visual-localization/commit/efbf1688f4d1a6734ad299bb85c967689961c9ac) | 1 | 0 | 1 | Specify independent visual support check before the boundary challenge |
| 2026-12-13 | [c7d5558](https://github.com/Arturo-Fring/visual-localization/commit/c7d55587a4e0eaf9be2531ad74fc1b79d50eae16) | 7 | 7 | 23 | Evaluate passive RGB transfer across Office and Replica with map boundaries, streaming inference and Rerun |
| 2026-12-14 | [5aeef90](https://github.com/Arturo-Fring/visual-localization/commit/5aeef90f8ab2eb3e263362c1875cee0c8a0b33d3) | 7 | 7 | 64 | Compare monocular, stereo and RGB-D room maps with passive RGB localization, surface and route audits, and spatial Rerun views |
| 2026-12-14 | [9b9bef4](https://github.com/Arturo-Fring/visual-localization/commit/9b9bef4b40b3333f24db038f123f4a929a3b1df4) | 1 | 0 | 12 | Add isolated ROOM drive replay, configurable traversability and layered Rerun views |
| 2026-12-14 | [7fd3fa8](https://github.com/Arturo-Fring/visual-localization/commit/7fd3fa8cca47a8703fba692d1f4ffd21ab639b1e) | 6 | 1 | 16 | Integrate ROOM map editor, graph inspection and verified continuous RGB replays |
| 2026-12-14 | [250004e](https://github.com/Arturo-Fring/visual-localization/commit/250004e942b177313e7f34e70be2d7e91d311fb8) | 2 | 0 | 8 | Edit ROOM obstacles before clearance checks and diagnose Replica M11–M12 gap |
| 2026-12-14 | [c2d47f5](https://github.com/Arturo-Fring/visual-localization/commit/c2d47f51c7b315d47f07bafee3de121f183abb50) | 0 | 0 | 1 | Save Replica operator obstacle correction for 60 cm platform |
| 2026-12-14 | [05236e9](https://github.com/Arturo-Fring/visual-localization/commit/05236e966ede7efb73376589d902b6283952f662) | 3 | 7 | 44 | Save Relay graph localization checkpoint, Dust II benchmarks and Studio replay tools |
| 2026-12-14 | [78800a7](https://github.com/Arturo-Fring/visual-localization/commit/78800a728eeae29193f1b8ff9303c8f70073f77b) | 1 | 1 | 13 | Freeze Relay inter-frame transport and independent Dust II protocol before scoring |
| 2026-12-14 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 7 | 10 | 21 | Validate Relay transport, add partial-map acquisition and replay RGB decisions |
| 2026-12-14 | [62bc8a9](https://github.com/Arturo-Fring/visual-localization/commit/62bc8a94130dce7637d4e5b03787a27290c4b553) | 6 | 1 | 2 | Isolate Relay station edges, tracking and temporal messages on identical RGB queries |
| 2026-12-17 | [f3cf829](https://github.com/Arturo-Fring/visual-localization/commit/f3cf829d36e51910fc19653a594bbd7f93c8fc1d) | 2 | 0 | 1 | Freeze observation-only survey, cross-scene and open-set evaluation protocol |
| 2026-12-17 | [37a7329](https://github.com/Arturo-Fring/visual-localization/commit/37a732905e7f78e6f809eef060920b750d361c1a) | 1 | 1 | 12 | Build RGB-D station graphs without a step prior and isolate RGB decisions from evaluation |
| 2026-12-17 | [02ba8a2](https://github.com/Arturo-Fring/visual-localization/commit/02ba8a2decf42c56f913d965a0400c54b5caf114) | 1 | 5 | 14 | Audit view synthesis and RGB tracking, connect measured survey to Studio and route queries |
| 2026-12-17 | [1f0d940](https://github.com/Arturo-Fring/visual-localization/commit/1f0d94021c75a3b32ff47ad9280f2f92123cdde2) | 1 | 2 | 9 | Freeze depth-conflict ablation and held-out Office route with controlled occlusions |
| 2026-12-17 | [d411510](https://github.com/Arturo-Fring/visual-localization/commit/d41151092f3017844e0eea40fb79d655ea255cea) | 1 | 4 | 9 | Expose full survey, edge witnesses and RGB decision timelines in Rerun, audit dynamic changes and depth sources |
| 2026-12-17 | [1c92b61](https://github.com/Arturo-Fring/visual-localization/commit/1c92b6155c233dcd6231b957f0d766a77d483c58) | 1 | 8 | 27 | Pack an RGB-only CPU runtime, benchmark causal fallback and validate place IDs and route starts |
| 2026-12-17 | [a721674](https://github.com/Arturo-Fring/visual-localization/commit/a72167444c5c3fec13c909b7c082401d838adbcb) | 2 | 0 | 4 | Reproduce five local Dust II crossings and isolate three simulated ramps from original terrain |
| 2026-12-17 | [de7ea38](https://github.com/Arturo-Fring/visual-localization/commit/de7ea3837717fa37b82f9b1aa5d3b2b1b014b123) | 2 | 3 | 8 | Control keyframe reserve and spectral registration, freeze mixed-room Chess 05 protocol |
| 2026-12-17 | [957ae5e](https://github.com/Arturo-Fring/visual-localization/commit/957ae5ea576202f9972a1b84e7765999f24d3318) | 4 | 1 | 3 | Report observation-only graph and CPU experiments and replay independent Chess/TUM transitions in Rerun |
| 2026-12-17 | [2e7d84d](https://github.com/Arturo-Fring/visual-localization/commit/2e7d84d79829c56f9a6222216f9aef5bc99ede84) | 1 | 0 | 0 | Freeze paired Survey Lab checks and TUM xyz and Office holdouts |
| 2026-12-17 | [d30f5ae](https://github.com/Arturo-Fring/visual-localization/commit/d30f5ae6747135b4184369ab0e1350d3089a8310) | 0 | 0 | 16 | Reconstruct Survey stations through intermediate RGB-D, audit aliases, uncertainty, pose graphs and depth BA |
| 2026-12-17 | [f80936c](https://github.com/Arturo-Fring/visual-localization/commit/f80936c567a853c863ba9d5e9e994cff78610593) | 1 | 0 | 7 | Fix coverage, same-budget search, graph and RGB hypothesis controls before scoring new drives |
| 2026-12-17 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 1 | 39 | 20 | Integrate Studio routes, RGB replay, Rerun inspection and verified paired measurements |
| 2026-12-17 | [096f1e0](https://github.com/Arturo-Fring/visual-localization/commit/096f1e0a8fa787bcb365f137a6c5142e9bd95a5b) | 7 | 0 | 0 | Document joint map experiments, held-out results, deployment tradeoffs and replay commands |
| 2026-12-17 | [174199a](https://github.com/Arturo-Fring/visual-localization/commit/174199aab4b2ce28c8a4122dba41d30fab4d58b6) | 1 | 0 | 0 | Freeze regression audit, paired Office acquisition and RGB holdout before evaluation |
| 2026-12-17 | [6b82e6e](https://github.com/Arturo-Fring/visual-localization/commit/6b82e6ed6e4e133bb51e8fdbd48e8f4ccf8eb93b) | 0 | 0 | 6 | Separate acquisition, RGB-only paired hypotheses, BA convergence and held-out scoring |
| 2026-12-17 | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 9 | 10 | 28 | Audit Office regressions across surveys, graphs and poses, check robot profiles and add Rerun replays |
| 2026-12-18 | [d7d3ce5](https://github.com/Arturo-Fring/visual-localization/commit/d7d3ce51902b6fe0d237820e45a47193e77ac143) | 1 | 0 | 0 | Freeze paired passive tracking, Stairs and global Dust II controls before testing |
| 2026-12-18 | [9aaf0ab](https://github.com/Arturo-Fring/visual-localization/commit/9aaf0ab7040f2d73b752c7ec8a4c45a9995ec702) | 1 | 0 | 10 | Fix RGB verification, compatibility and fresh measurement policies before evaluation |
| 2026-12-18 | [2acf6f6](https://github.com/Arturo-Fring/visual-localization/commit/2acf6f6a362337c5f9023fdf606f7c3ddb4745c1) | 5 | 5 | 11 | Integrate Joint RGB tracking with Studio routes and verify multi-session coverage, Relay rate, BA and Wheel levels |
| 2026-12-18 | [92b8c34](https://github.com/Arturo-Fring/visual-localization/commit/92b8c34d64262e227c948f2415542b1c92eb7731) | 1 | 0 | 0 | Specify full Wheel and independent OpenLORIS controls before prediction |
| 2026-12-18 | [0ebef06](https://github.com/Arturo-Fring/visual-localization/commit/0ebef06997d14e2059d9c38147df458be27ae5d0) | 1 | 0 | 0 | Разделить проверки распознавания коридора и отказа при отсутствии покрытия |
| 2026-12-18 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 8 | 12 | 15 | Проверить перенос Joint на OpenLORIS и полную Wheel, добавить резервные 3D-пары, RGB-маршрут и контроль Rerun |
| 2026-12-18 | [ecdf9bc](https://github.com/Arturo-Fring/visual-localization/commit/ecdf9bc0c2bb139d1a8fd2ff75ae0e243f4f66e4) | 1 | 0 | 0 | Зафиксировать общий контроль Wheel и независимость эталонной геометрии |
| 2026-12-18 | [1ebe12c](https://github.com/Arturo-Fring/visual-localization/commit/1ebe12c3cdfa6b1c8be9146625a29b98f188afc8) | 5 | 2 | 15 | Вернуть Relay Fresh в Wheel, сопоставить кандидатов и восстановить пространственные слои STUDIO |
| 2026-12-18 | [a03cdea](https://github.com/Arturo-Fring/visual-localization/commit/a03cdea1372a3ab87b5b1103d31c1beea03420ec) | 5 | 1 | 2 | Проверить перенос Relay Fresh на Chess, Stairs и OpenLORIS |
| 2026-12-18 | [ef3a934](https://github.com/Arturo-Fring/visual-localization/commit/ef3a93471647808b1aad6eba0dc400a85a8d6117) | 6 | 2 | 7 | Зафиксировать стереокарты ROOM, Relay Fresh и маршруты STUDIO для защиты УИРС |
