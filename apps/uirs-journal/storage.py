"""File based data store for UIRS Journal. No Qt dependency."""
from __future__ import annotations

import os
import re
import tempfile
from datetime import date
from pathlib import Path

import yaml

FIELDS = ("done", "results", "problems", "conclusion", "next", "files")
TITLES = {
    "done": "Что сделано",
    "results": "Результаты и измерения",
    "problems": "Проблемы и вопросы",
    "conclusion": "Вывод",
    "next": "Следующий шаг",
    "files": "Связанные файлы",
}


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.plan_dir = self.root / "plan"
        self.daily_dir = self.root / "docs" / "daily"
        self.plans: dict[Path, dict] = {}
        self.date_to_plan: dict[str, Path] = {}
        self.reload()

    def reload(self):
        self.plans.clear()
        self.date_to_plan.clear()
        for path in sorted(self.plan_dir.glob("*.yaml")):
            with path.open(encoding="utf-8") as file:
                data = yaml.safe_load(file)
            if not isinstance(data, dict) or not isinstance(data.get("days"), dict):
                continue
            self.plans[path] = data
            for key in data["days"]:
                day = str(key)
                if day in self.date_to_plan:
                    raise ValueError(f"Повтор даты {day}: {path}")
                self.date_to_plan[day] = path

    def day(self, day: str) -> dict:
        path = self.date_to_plan.get(day)
        return self.plans[path]["days"][day] if path else {}

    def set_task_done(self, day: str, task_id: str, done: bool):
        path = self.date_to_plan.get(day)
        if path is None:
            return
        for task in self.day(day).get("tasks", []):
            if task.get("id") == task_id:
                task["status"] = "done" if done else "todo"
                self.save_plan(path)
                return

    def save_plan(self, path: Path):
        data = yaml.safe_dump(self.plans[path], allow_unicode=True, sort_keys=False, width=110)
        atomic_write(path, data)

    def note_path(self, day: str) -> Path:
        date.fromisoformat(day)
        return self.daily_dir / f"{day}.md"

    def read_note(self, day: str) -> dict[str, str]:
        path = self.note_path(day)
        fields = {key: "" for key in FIELDS}
        if not path.exists():
            return fields
        content = path.read_text(encoding="utf-8")
        for key in FIELDS:
            match = re.search(
                rf"<!-- UIRS:{key}:START -->\n(.*?)\n<!-- UIRS:{key}:END -->",
                content, flags=re.DOTALL,
            )
            if match:
                fields[key] = match.group(1)
        return fields

    def save_note(self, day: str, fields: dict[str, str]):
        # The generated file is application-owned; avoid silent loss of unrelated manual edits.
        path = self.note_path(day)
        if path.exists():
            existing = path.read_text(encoding="utf-8")
            if not all(f"<!-- UIRS:{key}:START -->" in existing for key in FIELDS):
                raise ValueError(f"Файл {path} был изменён вне приложения; сохранение отменено")
        info = self.day(day)
        lines = [f"# {day} — {info.get('title', 'Дневник УИРС')}", ""]
        if info.get("goal"):
            lines += [f"**Цель:** {info['goal']}", ""]
        if info.get("tasks"):
            lines.extend(["## Задачи", ""])
            for task in info["tasks"]:
                check = "x" if task.get("status") == "done" else " "
                lines.append(f"- [{check}] {task['title']} (`{task['id']}`)")
                if task.get("done_when"):
                    lines.append(f"  - Критерий: {task['done_when']}")
            lines.append("")
        for key in FIELDS:
            lines.extend([
                f"## {TITLES[key]}", "",
                f"<!-- UIRS:{key}:START -->",
                fields.get(key, "").strip(),
                f"<!-- UIRS:{key}:END -->", "",
            ])
        atomic_write(path, "\n".join(lines))

    def progress(self) -> tuple[int, int]:
        tasks = [t for p in self.plans.values() for day in p["days"].values() for t in day.get("tasks", [])]
        return sum(t.get("status") == "done" for t in tasks), len(tasks)

    # -- Editable plans: preserve the original days/tasks schema used by v0.1/v0.2. --
    def _target_file(self, day: str) -> Path:
        date.fromisoformat(day)
        if day in self.date_to_plan:
            return self.date_to_plan[day]
        # Prefer an existing plan whose period contains the new date.
        for path, data in self.plans.items():
            period = data.get('period') or {}
            if str(period.get('start', '')) <= day <= str(period.get('end', '')):
                return path
        # Append to the earliest existing plan. Do not create new overlapping plans.
        if self.plans:
            return next(iter(self.plans))
        path = self.plan_dir / 'journal-plan.yaml'
        self.plans[path] = {'schema_version': 1, 'days': {}}
        return path

    def ensure_day(self, day: str) -> dict:
        path = self._target_file(day)
        data = self.plans[path]
        if day not in data['days']:
            data['days'][day] = {
                'title': 'Исследовательский день', 'goal': '',
                'category': 'other', 'estimate_minutes': 0, 'tasks': [],
            }
            self.date_to_plan[day] = path
            self.save_plan(path)
        return data['days'][day]

    def set_day(self, day: str, title: str, goal: str, estimate_minutes: int):
        info = self.ensure_day(day)
        info.update(title=title.strip() or 'Исследовательский день',
                    goal=goal.strip(), estimate_minutes=max(0, int(estimate_minutes)))
        self.save_plan(self.date_to_plan[day])

    def find_task(self, day: str, task_id: str) -> dict | None:
        return next((t for t in self.day(day).get('tasks', []) if str(t.get('id')) == task_id), None)

    def add_task(self, day: str, title: str, done_when: str = '',
                 estimate_minutes: int = 30, milestone_id: str = '') -> str:
        from uuid import uuid4
        info = self.ensure_day(day)
        tid = f"T-{uuid4().hex[:10]}"
        info.setdefault('tasks', []).append({
            'id': tid, 'title': title.strip(), 'done_when': done_when.strip(),
            'estimate_minutes': max(0, int(estimate_minutes)),
            'milestone_id': milestone_id, 'status': 'todo',
        })
        self.save_plan(self.date_to_plan[day])
        return tid

    def update_task(self, day: str, task_id: str, *, title: str, done_when: str,
                    estimate_minutes: int, milestone_id: str = '') -> bool:
        task = self.find_task(day, task_id)
        if task is None:
            return False
        task.update(title=title.strip(), done_when=done_when.strip(),
                    estimate_minutes=max(0, int(estimate_minutes)), milestone_id=milestone_id)
        self.save_plan(self.date_to_plan[day])
        return True

    def delete_task(self, day: str, task_id: str) -> bool:
        tasks = self.day(day).get('tasks', [])
        after = [task for task in tasks if str(task.get('id')) != task_id]
        if len(after) == len(tasks):
            return False
        self.day(day)['tasks'] = after
        self.save_plan(self.date_to_plan[day])
        return True

    def move_task(self, day: str, task_id: str, destination: str) -> bool:
        date.fromisoformat(destination)
        task = self.find_task(day, task_id)
        if not task:
            return False
        if day == destination:
            return True
        dst = self.ensure_day(destination)
        src_path = self.date_to_plan[day]
        dst_path = self.date_to_plan[destination]
        self.day(day)['tasks'] = [t for t in self.day(day)['tasks'] if str(t.get('id')) != task_id]
        dst.setdefault('tasks', []).append(task)
        self.save_plan(src_path)
        if dst_path != src_path:
            self.save_plan(dst_path)
        return True

    @property
    def semester_path(self) -> Path:
        return self.plan_dir / 'semester_2026_fall.yaml'

    def read_semester(self) -> dict:
        if self.semester_path.exists():
            data = yaml.safe_load(self.semester_path.read_text(encoding='utf-8'))
            if isinstance(data, dict) and isinstance(data.get('milestones'), list):
                return data
        return {
            'name': 'УИРС · 5 семестр',
            'description': 'Исследование визуальной локализации в известном помещении',
            'milestones': [],
        }

    def save_semester(self, data: dict):
        atomic_write(self.semester_path, yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=110))

    def upsert_milestone(self, *, milestone_id: str | None, title: str,
                         description: str, due: str, estimate_minutes: int) -> str:
        from uuid import uuid4
        if due:
            date.fromisoformat(due)
        data = self.read_semester()
        found = next((m for m in data['milestones'] if m.get('id') == milestone_id), None)
        if found is None:
            milestone_id = f"M-{uuid4().hex[:8]}"
            found = {'id': milestone_id, 'status': 'todo'}
            data['milestones'].append(found)
        found.update(title=title.strip(), description=description.strip(), due=due,
                     estimate_minutes=max(0, int(estimate_minutes)))
        self.save_semester(data)
        return milestone_id

    def toggle_milestone(self, milestone_id: str, done: bool):
        data = self.read_semester()
        for milestone in data['milestones']:
            if milestone.get('id') == milestone_id:
                milestone['status'] = 'done' if done else 'todo'
                self.save_semester(data)
                return

    def delete_milestone(self, milestone_id: str):
        data = self.read_semester()
        data['milestones'] = [m for m in data['milestones'] if m.get('id') != milestone_id]
        self.save_semester(data)
