"""EXP-013: получить список официальных файлов OpenLORIS-Location и скачать выбранный.

Выполняется на компьютере пользователя с доступом к GitHub.
Данные не скачиваются без явного --asset/--match.

python scripts/exp013_openloris_download.py --list
python scripts/exp013_openloris_download.py --match corridor
python scripts/exp013_openloris_download.py --asset ARCHIVE_NAME_FROM_LIST
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
API_URL = (
    "https://api.github.com/repos/"
    "lifelong-robotic-vision/OpenLORIS-Location/releases/tags/1.0"
)
RELEASE_URL = (
    "https://github.com/lifelong-robotic-vision/OpenLORIS-Location/releases/tag/1.0"
)
DEFAULT_DIR = ROOT / "data/raw/openloris_location"


def get_assets():
    request = Request(
        API_URL,
        headers={
            "User-Agent": "KUKA-UIRS-EXP013",
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urlopen(request, timeout=30) as response:
            release = json.load(response)
    except HTTPError as error:
        print(f"GitHub API: HTTP {error.code}. Релиз: {RELEASE_URL}", file=sys.stderr)
        raise SystemExit(2) from error
    except URLError as error:
        print(f"Нет доступа к GitHub API: {error}. Релиз: {RELEASE_URL}", file=sys.stderr)
        raise SystemExit(2) from error

    assets = release.get("assets", [])
    if not assets:
        raise SystemExit(f"Нет файлов в ответе API. Открой релиз вручную: {RELEASE_URL}")
    return assets


def show_assets(assets):
    print("OpenLORIS-Location — официальные файлы релиза 1.0:")
    for item in assets:
        size = item["size"] / 1024**2
        print(f"  {item['name']:<45} {size:>9.1f} МиБ")
    print("\nДля загрузки одного файла: --asset ТОЧНОЕ_ИМЯ_ИЗ_СПИСКА")
    print("Релиз:", RELEASE_URL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="Показать файлы релиза (по умолчанию)")
    action.add_argument("--asset", help="Скачать один файл с точным именем")
    action.add_argument("--match", help="Скачать один файл, в имени которого есть подстрока")
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR,
                        help="Каталог загрузки, по умолчанию data/raw/openloris_location")
    args = parser.parse_args()

    assets = get_assets()
    if not (args.asset or args.match):
        show_assets(assets)
        return

    if args.asset:
        selected = [a for a in assets if a["name"] == args.asset]
    else:
        selected = [a for a in assets if args.match.lower() in a["name"].lower()]

    if len(selected) != 1:
        print(f"Найдено файлов: {len(selected)} (нужен ровно один).")
        show_assets(assets)
        raise SystemExit(2)

    item = selected[0]
    if not shutil.which("curl"):
        raise SystemExit("Требуется curl: sudo apt install curl")

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / item["name"]
    if target.exists() and target.stat().st_size == item["size"]:
        print(f"Уже скачано: {target} ({item['size'] / 1024**2:.1f} МиБ)")
        return

    print(f"Скачиваем: {item['name']} ({item['size'] / 1024**2:.1f} МиБ)")
    print(f"Куда: {target}")
    command = [
        "curl", "--fail", "--location", "--retry", "4",
        "--retry-delay", "3", "--continue-at", "-",
        "--output", str(target), item["browser_download_url"],
    ]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"Ошибка скачивания curl (код {error.returncode}). Можно повторить команду.") from error

    actual = target.stat().st_size
    if actual != item["size"]:
        raise SystemExit(
            f"Размер не совпадает: {actual} байт вместо {item['size']}. "
            "Не распаковывай файл; проверь соединение и повтори скачивание."
        )
    print("Загрузка завершена, размер совпадает с GitHub API.")
    print("Файл:", target)
    print("Пока НЕ распаковываем автоматически: сначала изучим состав релиза и разметку.")


if __name__ == "__main__":
    main()
