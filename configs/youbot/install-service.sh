#!/bin/bash
# Запускать через sudo только на ноутбуке. Сеть и работающий dnsmasq не трогает.
set -euo pipefail
cd "$(dirname "$0")"
conf=/etc/kuka-dhcp.conf
unit=/etc/systemd/system/kuka-dhcp.service
hook=/etc/NetworkManager/dispatcher.d/90-kuka-dhcp
[[ $EUID = 0 ]] || { echo 'Требуется sudo на ноутбуке' >&2; exit 1; }
for path in "$conf" "$unit" "$hook"; do
    if [[ -e "$path" || -L "$path" ]]; then
        echo "Остановлено без замены $path" >&2
        exit 1
    fi
done
/usr/sbin/dnsmasq --test --conf-file="$PWD/dnsmasq.conf"
systemd-analyze verify "$PWD/kuka-dhcp.service"
install -o root -g root -m 0644 dnsmasq.conf "$conf"
install -o root -g root -m 0644 kuka-dhcp.service "$unit"
install -o root -g root -m 0755 90-kuka-dhcp "$hook"
systemctl daemon-reload
systemctl show -p LoadState -p ActiveState kuka-dhcp.service
