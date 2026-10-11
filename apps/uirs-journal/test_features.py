"""Pure-Python regression tests: no Qt/display required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import date
import json
import time

import pytest
from storage import Store, FIELDS
from timing import WorkTimer, display_duration


def make_store(root):
    plan = root / 'plan'
    plan.mkdir()
    (plan / 'old.yaml').write_text(
        "period:\n  start: '2026-10-11'\n  end: '2026-11-10'\ndays:\n"
        "  '2026-10-11':\n    title: Old plan\n    goal: Build something\n"
        "    estimate_minutes: 75\n    tasks:\n"
        "    - id: D01-T01\n      title: Old task\n      status: done\n"
        "      done_when: Measured\n",
        encoding='utf-8',
    )
    return Store(root)


def test_legacy_plan_and_markdown_survive_editing(tmp_path):
    store = make_store(tmp_path)
    old_fields = {key: 'Текст ' + key for key in FIELDS}
    store.save_note('2026-10-11', old_fields)
    assert store.day('2026-10-11')['tasks'][0]['status'] == 'done'
    task_id = store.add_task('2026-10-11', 'Сравнить ORB', 'Есть CSV', 50)
    assert store.find_task('2026-10-11', task_id)['status'] == 'todo'
    store.update_task('2026-10-11', task_id, title='ORB/SIFT', done_when='Есть график', estimate_minutes=75)
    assert store.find_task('2026-10-11', task_id)['estimate_minutes'] == 75
    assert store.move_task('2026-10-11', task_id, '2026-10-13')
    assert store.find_task('2026-10-11', task_id) is None
    assert store.find_task('2026-10-13', task_id)['title'] == 'ORB/SIFT'
    assert store.read_note('2026-10-11') == old_fields
    assert Store(tmp_path).find_task('2026-10-13', task_id)['done_when'] == 'Есть график'
    assert store.delete_task('2026-10-13', task_id)
    assert store.find_task('2026-10-13', task_id) is None


def test_semester_and_day_metadata(tmp_path):
    s = make_store(tmp_path)
    s.set_day('2026-10-12', 'Свободный день', 'Наблюдения', 100)
    mid = s.upsert_milestone(milestone_id=None, title='Литература', description='10 работ', due='2026-12-01', estimate_minutes=600)
    assert s.read_semester()['milestones'][0]['id'] == mid
    tid = s.add_task('2026-10-12', 'Почитать статью', milestone_id=mid)
    assert s.find_task('2026-10-12', tid)['milestone_id'] == mid
    s.toggle_milestone(mid, True)
    assert s.read_semester()['milestones'][0]['status'] == 'done'
    s.delete_milestone(mid)
    assert s.read_semester()['milestones'] == []
    assert s.day('2026-10-12')['title'] == 'Свободный день'


def test_timer_pause_resume_and_reload(tmp_path):
    t = WorkTimer(tmp_path, auto_start=True)
    assert t.active
    time.sleep(0.025)
    t.pause()
    assert not t.active
    today = date.today().isoformat()
    path = tmp_path / 'docs' / 'time' / f'{today}.json'
    assert path.exists()
    previous = t.seconds_for(today)
    assert previous >= 0
    t.select_task('D01-T01')
    assert not t.active
    t.resume()
    time.sleep(0.025)
    t.pause()
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert len(saved['sessions']) == 2
    assert saved['sessions'][1]['task_id'] == 'D01-T01'
    assert WorkTimer(tmp_path, auto_start=False).seconds_for(today) >= previous
    assert display_duration(3661.9) == '01:01:01'


def test_markdown_protection(tmp_path):
    s = make_store(tmp_path)
    p = s.note_path('2026-10-11')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('# Hand-written notes\nDo not overwrite', encoding='utf-8')
    with pytest.raises(ValueError):
        s.save_note('2026-10-11', {k: '' for k in FIELDS})
