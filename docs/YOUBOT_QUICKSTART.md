# KUKA youBot в аудитории

Для подготовленного ноутбука. [Первая установка, инвентаризация и откат](YOUBOT_CONNECTION.md).
Команды выполняйте **на ноутбуке**. Для SSH и DHCP репозиторий не нужен.

## 1. Кабель и сеть

Включите ноутбук и бортовой ПК по правилам лаборатории. Соедините
`enp4s0` напрямую с проверенным внешним портом `enp0s25` робота.
Не трогайте `ens36` (EtherCAT). Для видео подключите D435 к USB робота. Приводы,
манипулятор и старые launch-файлы не запускать.

```bash
nmcli connection up KUKA-youBot && sudo systemctl start kuka-dhcp
systemctl is-active kuka-dhcp
ip route get 192.168.77.2
```

Ждите `active` и `dev enp4s0 src 192.168.77.1`. При другом маршруте остановитесь.
После выдачи адреса проверьте связь.

```bash
ping -I 192.168.77.1 -c 3 -W 1 192.168.77.2
ip neigh show 192.168.77.2 dev enp4s0
ssh kuka
```

Нужны MAC `00:0b:ab:a0:48:d2` и имя `youbot-PC3` по команде `hostname`.
При смене ключа SSH сверьте отпечаток с администратором. Из SSH выйдите
командой `exit`. После вынимания и возврата кабеля повторите шаг 1.

## 2. Проверка ROS1 без движения

Откройте **два терминала Ubuntu** на ноутбуке и третий для просмотра.
Во всех перейдите в корень ветки `codex/youbot-connect`. На этом ноутбуке выполните следующую команду.

```bash
cd ~/.codex/worktrees/youbot-connect/visual-localization
```

**Терминал A.**
Создайте общий сеанс SSH и запустите только
`roscore` на роботе. Введите пароль робота в терминале при запросе.

```bash
ssh -MNf kuka && bash scripts/youbot/core.sh
```

Дождитесь `started core service [/rosout]`. Если Master уже работает,
не останавливайте его и не запускайте второй. Таймер — 10 минут.
По истечении времени завершите свои ноды камеры и повторите
`bash scripts/youbot/core.sh` с действующим SSH-сокетом.

**Терминал Б.** До запуска камеры можно проверить оба направления через Distrobox.

```bash
bash scripts/youbot/check-ros.sh
```

За полминуты должны появиться две разные строки `data: probe_…` и итог
`OK`. Краткое предупреждение об ожидании топика допустимо до получения
строки. Для проверки дат выполните `date -u; ssh kuka date -u`.
**Не совмещайте D435 и одометрию, пока часы расходятся.**

<a id="camera"></a>

## 3. Камера D435

**Терминал Б.** Найдите YUYV на `/dev/video4` и запустите JPEG.
Скрипт сам выполняет захват на роботе. Вручную заходить в SSH не нужно.

```bash
bash scripts/youbot/camera.sh formats
bash scripts/youbot/camera.sh start --device 4 --width 640 --height 480 --capture 15 --fps 5 --quality 75
```

**Терминал В.** После строки `V4L2` откройте просмотр на ноутбуке.

```bash
bash scripts/youbot/camera.sh view jpeg
```

Остановите просмотр Ctrl+C в В, затем камеру Ctrl+C в Б. Для несжатого
RGB повторите в Б с `bash scripts/youbot/camera.sh start --mode raw`,
в В с `bash scripts/youbot/camera.sh view raw`.

**Замер вместо просмотра.** Когда в A работает только Master, а Б и В
свободны, выполните в Б `bash scripts/youbot/camera.sh measure jpeg5`.
После запуска и 25 секунд измерений появятся счётчики и JSON
по пути, напечатанному в начале. [Все режимы и результаты](YOUBOT_CAMERA.md).

## 4. Завершение

Если шла трансляция, остановите В → Б. Проверьте в Б
`ssh kuka 'fuser /dev/video4'` — при свободной камере нет вывода.
Нажмите Ctrl+C **в терминале A**. Дождитесь остановки своего Master.
Проверка порта должна вернуть пустой вывод. Закройте созданное на шаге 2
соединение, затем остановите DHCP и профиль.

```bash
ssh kuka 'ss -H -ltn "sport = :11311"'
ssh -O exit kuka
sudo systemctl stop kuka-dhcp
nmcli connection down KUKA-youBot
```

Если шаг 2 пропущен, достаточно выйти из SSH и выполнить последние две
команды. Отключите кабель. Завершите работу бортового ПК по правилам лаборатории.

## Если связи нет

- **Чёрный экран или камера занята** — проверьте `bash scripts/youbot/camera.sh status`,
  режим просмотра и `ssh kuka 'fuser /dev/video4'`. Не останавливайте чужие процессы.
  Если истёк таймер Master, сначала закройте В и Б, затем повторите A → Б → В.

- **Нет адреса** — проверьте `cat /sys/class/net/enp4s0/carrier` (нужна 1),
  `journalctl -u kuka-dhcp -n 40 --no-pager` (ищите DHCPACK) и
  `ss -lun 'sport = :67'`. Остановите только свой прежний ручной dnsmasq.
- **SSH работает, тест не входит** — проверьте `ssh -O check kuka`.
  Если сокета нет, выполните `ssh -MNf kuka`. При действующем сокете
  запустите `bash scripts/youbot/core.sh` без повторного `ssh -MNf`.
- **Master виден, строк нет** — проверьте `distrobox list` и
  `distrobox enter ros1-nvidia -- ip route get 192.168.77.2`.
  Не отключайте VPN или защиту сети. [Разбор по симптомам](YOUBOT_CONNECTION.md#diagnostics).
