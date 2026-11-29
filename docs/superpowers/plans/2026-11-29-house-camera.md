# Следующий этап: AWS Small House и независимая RGB-D камера

Пользователь остановил углублённый аудит исторического кода. Используем существующие
очередь, ресурсы и ROS lifecycle, меняем только компоненты текущего сценария.

1. Проверить имеющийся RGB-D plugin, зафиксировать convention depth и camera optical frame.
2. Чистые функции поз/валидации с focused tests: T_world_optical, finite bounds, unique IDs.
3. Независимый camera-only Gazebo run в pinned AWS world, без физического driver/youBot.
4. Явные20 keyviews (5 начальных anchors ×4yaw), одна высота1.1м; anchors из прежнего
   обследования служат только начальными кандидатами поз, не метками мест и не GT локализатора.
5. После установки позы дождаться новых синхронных RGB/depth, проверить истинную позу;
   PNG RGB, float32 depth metres, K, отдельный evaluation pose, checkpoint после каждого вида.
6. Реальный pilot; contact sheet, depth validity/near clipping, render integrity и resource report.
7. На измеренных наблюдениях подготовить следующие сценарии покрытия/Keyview и сравнения
   геометрических методов. Телепортация камеры не является проверкой проходимости youBot.

Не добавлять общий model framework, не переписывать старые experiments и journal.

Результат:40RGB-Dвидов,16пар×2matchers×2sensor modes,4-компонентные карты поз, Keyview coverage при бюджете8. Все шесть очередей завершены. Focused16tests passed; старый journal не запускался. Итоги:docs/HOUSE_CAMERA_LAB.md. Полный охват дома/проходимостьyouBot и graph localization на query остаются следующими исследованиями.
