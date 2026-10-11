#!/usr/bin/env bash
set -euo pipefail
app_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
uv_path="$(command -v uv || true)"
if [[ -z "$uv_path" ]]; then
  echo 'Не найден uv. Установите uv или запустите приложение через uv run python main.py.' >&2
  exit 1
fi
mkdir -p "$HOME/.local/share/applications"
# Desktop entries use a shell to set the working directory. POSIX single-quote each path.
quote() { printf '%s' "$1" | sed "s/'/'\\\\''/g"; }
working="$(quote "$app_dir")"
uv_quoted="$(quote "$uv_path")"
cat > "$HOME/.local/share/applications/uirs-journal.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=UIRS Journal
Comment=Исследовательский планер и дневник визуальной локализации
Exec=/bin/bash -lc "cd '$working' && '$uv_quoted' run python main.py"
Icon=accessories-text-editor
Terminal=false
Categories=Education;Office;
StartupNotify=true
EOF
chmod 644 "$HOME/.local/share/applications/uirs-journal.desktop"
echo 'Создан ярлык UIRS Journal. Найди приложение в меню программ Ubuntu.'
