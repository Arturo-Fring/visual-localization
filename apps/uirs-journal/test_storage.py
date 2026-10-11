from pathlib import Path
from tempfile import TemporaryDirectory
from storage import Store, FIELDS


def test_roundtrip():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'plan').mkdir()
        (root / 'plan' / 'a.yaml').write_text('days:\n  "2026-10-11":\n    title: Start\n    tasks:\n      - id: X\n        title: Run\n        status: todo\n', encoding='utf-8')
        s = Store(root)
        s.set_task_done('2026-10-11', 'X', True)
        assert s.progress() == (1, 1)
        fields = {k: f'Заметка {k}' for k in FIELDS}
        s.save_note('2026-10-11', fields)
        assert s.read_note('2026-10-11') == fields
        assert Store(root).progress() == (1, 1)


if __name__ == '__main__':
    test_roundtrip()
    print('OK: YAML + Markdown roundtrip')
