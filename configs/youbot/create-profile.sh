#!/bin/sh
set -eu
if nmcli connection show id KUKA-youBot >/dev/null 2>&1; then
    echo 'Профиль KUKA-youBot уже есть. Проверьте его параметры перед запуском.' >&2
    exit 1
fi
nmcli connection add type ethernet ifname enp4s0 con-name KUKA-youBot \
    connection.autoconnect no ipv4.method manual ipv4.addresses 192.168.77.1/24 \
    ipv4.never-default yes ipv4.ignore-auto-dns yes ipv6.method disabled
