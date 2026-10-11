# UIRS Journal для ~/workbench/visual-localization

## Установка

1. Скопируйте содержимое этого архива в корень `~/workbench/visual-localization`, с объединением папок, без замены существующих файлов.
2. Из корня проекта запустите:

```bash
cd ~/workbench/visual-localization/apps/uirs-journal
uv run --project . python main.py
```

`uv` создаёт отдельную `.venv` внутри `apps/uirs-journal`; главное окружение с PyTorch не меняется.

## Файлы

- `plan/2026-10-11_to_2026-11-10.yaml` — план с задачами и статусами.
- `docs/daily/YYYY-MM-DD.md` — дневниковые записи.
- `apps/uirs-journal/` — код GUI и его зависимости.

Точка входа определяет корень проекта автоматически. Запуск `uv run --project . python main.py` из другой директории также допустим, если передан правильный путь к main.py.

## Проверка без GUI

```bash
uv run --project . python test_storage.py
```

**Важно:** приложение перезаписывает файл плана при изменении статусов задач, поэтому перед внесением изменений в уже существующий план сделайте резервную копию.
