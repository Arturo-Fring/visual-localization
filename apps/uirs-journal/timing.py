"""Safe, local, opt-out-by-pause work-time log. Uses monotonic clock for durations."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from storage import atomic_write


class WorkTimer:
    def __init__(self, root: Path, auto_start: bool = True):
        self.directory = root / 'docs' / 'time'
        self.active = False
        self.task_id: str | None = None
        self.start_wall = ''
        self.start_day = ''
        self._last = time.monotonic()
        self._seconds = 0.0
        self._last_saved = 0.0
        self._session_id = ''
        if auto_start:
            self.resume()

    def _path(self, day: str) -> Path:
        return self.directory / f'{day}.json'

    def _read(self, day: str) -> dict:
        path = self._path(day)
        if not path.exists():
            return {'version': 1, 'sessions': []}
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or not isinstance(data.get('sessions'), list):
            raise ValueError(f'Некорректный журнал времени: {path}')
        return data

    def _write_session(self):
        if not self.start_day:
            return
        data = self._read(self.start_day)
        entry = {
            'id': self._session_id,
            'started_at': self.start_wall,
            'last_saved_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'task_id': self.task_id,
            'seconds': round(self._seconds, 2),
        }
        sessions = data['sessions']
        for i, item in enumerate(sessions):
            if item.get('id') == self._session_id:
                sessions[i] = entry
                break
        else:
            sessions.append(entry)
        atomic_write(self._path(self.start_day), json.dumps(data, ensure_ascii=False, indent=2) + '\n')
        self._last_saved = self._seconds

    def _accumulate(self):
        if self.active:
            now = time.monotonic()
            self._seconds += max(0, now - self._last)
            self._last = now

    def tick(self):
        if not self.active:
            return
        # Split activity across midnight rather than giving yesterday tomorrow's time.
        if datetime.now().astimezone().date().isoformat() != self.start_day:
            self.pause()
            self.resume()
            return
        self._accumulate()
        if self._seconds - self._last_saved >= 10:
            self._write_session()

    def pause(self):
        if self.active:
            self._accumulate()
            self.active = False
            self._write_session()

    def resume(self):
        if self.active:
            return
        from uuid import uuid4
        moment = datetime.now().astimezone()
        self.start_wall = moment.isoformat(timespec='seconds')
        self.start_day = moment.date().isoformat()
        self._session_id = uuid4().hex
        self._last = time.monotonic()
        self._seconds = 0.0
        self._last_saved = 0.0
        self.active = True
        self._write_session()

    def select_task(self, task_id: str | None):
        if self.task_id == task_id:
            return
        was_active = self.active
        self.pause()
        self.task_id = task_id
        if was_active:
            self.resume()

    def seconds_for(self, day: str, task_id: str | None = None) -> float:
        if self.active and day == self.start_day:
            self.tick()
        result = 0.0
        for item in self._read(day)['sessions']:
            if task_id is None or item.get('task_id') == task_id:
                result += float(item.get('seconds', 0))
        if self.active and day == self.start_day:
            # Disk is checkpointed at intervals; display any unsaved fractional time too.
            result += self._seconds - self._last_saved
        return result

    def total_seconds(self) -> float:
        return self.seconds_for(datetime.now().astimezone().date().isoformat())

    def task_seconds(self, task_id: str) -> float:
        # Task IDs survive date moves, so historical time stays attached to the task.
        if not self.directory.exists():
            return 0.0
        total = 0.0
        for file in self.directory.glob('????-??-??.json'):
            for session in self._read(file.stem)['sessions']:
                if session.get('task_id') == task_id:
                    total += float(session.get('seconds', 0))
        if self.active and self.task_id == task_id:
            self.tick()
            total += max(0.0, self._seconds - self._last_saved)
        return total

    def all_time_seconds(self) -> float:
        return sum(self.seconds_for(p.stem) for p in self.directory.glob('????-??-??.json')) if self.directory.exists() else 0

    def worked_days(self, threshold_minutes: int = 5) -> set[str]:
        if not self.directory.exists():
            return set()
        return {p.stem for p in self.directory.glob('????-??-??.json')
                if self.seconds_for(p.stem) >= threshold_minutes * 60}


def display_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, leftover = divmod(seconds, 3600)
    m, s = divmod(leftover, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'
