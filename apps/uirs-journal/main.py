"""UIRS Journal v0.3 · A botanical, file-based research planner for PySide6.

Run: uv run python main.py
Storage: plan/*.yaml, docs/daily/*.md, docs/time/*.json, docs/rewards.json.
"""
from __future__ import annotations

import calendar
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

from PySide6.QtCore import QDate, QPointF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QBrush, QPolygonF, QCloseEvent
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDateEdit, QDialog, QDialogButtonBox,
    QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QSplitter, QStackedWidget, QTabWidget,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from storage import FIELDS, TITLES, Store, atomic_write
from timing import WorkTimer, display_duration

RU_MONTHS = ('', 'января', 'февраля', 'марта', 'апреля', 'мая', 'июня',
             'июля', 'августа', 'сентября', 'октября', 'ноября', 'декабря')
RU_MONTHS_N = ('', 'Январь', 'Февраль', 'Март', 'Апрель', 'Май', 'Июнь',
               'Июль', 'Август', 'Сентябрь', 'Октябрь', 'Ноябрь', 'Декабрь')
RU_WEEKDAYS = ('понедельник', 'вторник', 'среда', 'четверг', 'пятница', 'суббота', 'воскресенье')

PALETTES = {
    'rose': {'bg': '#F6F0E8', 'sidebar': '#F9EAE8', 'paper': '#FFFDFA', 'ink': '#293D37',
             'muted': '#796F6D', 'edge': '#E5D8CF', 'accent': '#788E77', 'soft': '#E6ECE2',
             'pink': '#D9A8B7', 'rose_soft': '#F7E6EB', 'marker': '#B7798D'},
    'iris': {'bg': '#F4F1EB', 'sidebar': '#EBEBE5', 'paper': '#FFFEFA', 'ink': '#273D44',
             'muted': '#74767A', 'edge': '#DDD9D2', 'accent': '#637E87', 'soft': '#E4EDED',
             'pink': '#AFA5C9', 'rose_soft': '#ECE8F6', 'marker': '#7F76A7'},
}


def make_styles(p: dict, scale: int = 100) -> str:
    sz = lambda n: max(10, int(n * scale / 100))
    return f'''
    QWidget {{ color: {p['ink']}; background: {p['bg']}; font-family: 'Lato', 'DejaVu Sans'; font-size: {sz(13)}px; }}
    QFrame#sidebar {{ background: {p['sidebar']}; border: 1px solid {p['edge']}; border-radius: 18px; }}
    QFrame#paper {{ background: {p['paper']}; border: 1px solid {p['edge']}; border-radius: 18px; }}
    QFrame#cover {{ background: {p['paper']}; border: 1px solid {p['edge']}; border-radius: 19px; }}
    QFrame#taskCard {{ background: {p['paper']}; border-bottom: 1px solid {p['edge']}; border-radius: 0px; }}
    QFrame#miniCard {{ background: {p['soft']}; border: 0; border-radius: 11px; }}
    QLabel {{ background: transparent; border: none; }}
    QLabel#hero {{ font-family: 'Liberation Serif','DejaVu Serif'; font-size: {sz(32)}px; font-weight: bold; }}
    QLabel#brand {{ font-family: 'Liberation Serif','DejaVu Serif'; font-size: {sz(24)}px; font-weight: bold; }}
    QLabel#heading {{ font-family: 'Liberation Serif','DejaVu Serif'; font-size: {sz(21)}px; font-weight: bold; }}
    QLabel#muted {{ color: {p['muted']}; }}
    QLabel#eyebrow {{ color: {p['marker']}; font-size: {sz(11)}px; font-weight: bold; letter-spacing: 2px; }}
    QLabel#bigNumber {{ font-family: 'Liberation Serif','DejaVu Serif'; font-size: {sz(34)}px; font-weight: bold; }}
    QPushButton {{ background: {p['paper']}; border: 1px solid {p['edge']}; border-radius: 10px;
                  padding: 8px 12px; font-weight: bold; text-align: center; }}
    QPushButton:hover {{ background: {p['soft']}; border-color: {p['accent']}; }}
    QPushButton:pressed {{ background: {p['rose_soft']}; }}
    QPushButton#primary {{ background: {p['accent']}; color: white; border: 0; padding: 10px 16px; }}
    QPushButton#primary:hover {{ background: {p['marker']}; }}
    QPushButton#nav {{ background: transparent; border: 0; text-align: left; padding: 12px 13px; font-size: {sz(14)}px; }}
    QPushButton#navActive {{ background: {p['paper']}; border: 1px solid {p['edge']}; text-align: left;
                            padding: 12px 13px; font-size: {sz(14)}px; }}
    QPushButton#subtle {{ background: transparent; border: none; color: {p['marker']}; padding: 5px; }}
    QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDateEdit {{
        background: {p['paper']}; color: {p['ink']}; border: 1px solid {p['edge']};
        border-radius: 9px; padding: 9px; selection-background-color: {p['pink']};
    }}
    QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDateEdit:focus {{ border: 1px solid {p['accent']}; }}
    QComboBox QAbstractItemView {{ background: {p['paper']}; selection-background-color: {p['soft']}; }}
    QScrollArea {{ border: none; background: transparent; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QCheckBox {{ spacing: 10px; background: transparent; }}
    QCheckBox::indicator {{ width: 17px; height: 17px; }}
    QCheckBox::indicator:checked {{ background: {p['accent']}; border-radius: 4px; border: 2px solid {p['accent']}; }}
    QCheckBox::indicator:unchecked {{ background: {p['paper']}; border: 2px solid {p['pink']}; border-radius: 4px; }}
    QProgressBar {{ border: 0; border-radius: 6px; height: 10px; background: {p['rose_soft']}; text-align: center; }}
    QProgressBar::chunk {{ background: {p['accent']}; border-radius: 6px; }}
    QTreeWidget, QListWidget {{ background: {p['paper']}; border: 1px solid {p['edge']}; border-radius: 12px;
                              alternate-background-color: {p['bg']}; }}
    QTreeWidget::item {{ padding: 9px 5px; }}
    QTreeWidget::item:selected, QListWidget::item:selected {{ background: {p['soft']}; color: {p['ink']}; }}
    QHeaderView::section {{ background: {p['rose_soft']}; color: {p['ink']}; padding: 10px;
                            border: 0; border-bottom: 1px solid {p['edge']}; }}
    QTabWidget::pane {{ border: 1px solid {p['edge']}; background: {p['paper']}; border-radius: 10px; }}
    QTabBar::tab {{ padding: 11px 21px; border: none; background: {p['sidebar']}; }}
    QTabBar::tab:selected {{ background: {p['paper']}; border-bottom: 3px solid {p['accent']}; }}
    QSplitter::handle {{ background: {p['bg']}; width: 12px; }}
    QScrollBar:vertical {{ width: 8px; background: transparent; }}
    QScrollBar::handle:vertical {{ background: {p['edge']}; border-radius: 4px; min-height: 26px; }}
    QToolTip {{ background: {p['paper']}; color: {p['ink']}; border: 1px solid {p['edge']}; }}
    '''


def lbl(text: str = '', style: str = '', wrap: bool = False) -> QLabel:
    w = QLabel(text)
    if style:
        w.setObjectName(style)
    w.setWordWrap(wrap)
    return w


def button(text: str, action=None, style: str = '') -> QPushButton:
    b = QPushButton(text)
    if style:
        b.setObjectName(style)
    if action:
        b.clicked.connect(action)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def column(widget: QWidget, margin: int = 16, gap: int = 11) -> QVBoxLayout:
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(gap)
    return layout


def scrollable(content: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(content)
    return area


def wipe(layout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget() is not None:
            item.widget().deleteLater()
        elif item.layout() is not None:
            wipe(item.layout())


class Flowers(QWidget):
    """Tiny hand-drawn botanical stamp; no external assets or fonts needed."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(140, 80)
        self.setToolTip('Маленький гербарий исследователя')

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor('#698476'), 2.0))
        painter.drawLine(62, 74, 57, 26)
        painter.drawLine(76, 74, 91, 39)
        painter.drawLine(50, 74, 31, 46)
        for x, y, a in ((48, 54, -28), (66, 60, 18), (82, 53, 35), (38, 60, -50)):
            painter.save()
            painter.translate(x, y)
            painter.rotate(a)
            painter.setBrush(QColor('#9DB09B'))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(-13, -5, 25, 10)
            painter.restore()
        for cx, cy, col, pet, core in ((55, 27, '#DEA4AD', 12, '#EAC46F'),
                                       (91, 38, '#AFA7CD', 10, '#E9BC6C'),
                                       (29, 44, '#DCB987', 7, '#AA798B')):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(col))
            for ang in range(0, 360, 60):
                t = math.radians(ang)
                painter.drawEllipse(QPointF(cx + 8*math.cos(t), cy + 8*math.sin(t)), pet/2, pet/2)
            painter.setBrush(QColor(core))
            painter.drawEllipse(QPointF(cx, cy), 4, 4)
        painter.end()


class PaperCalendar(QFrame):
    selected_day = Signal(str)

    def __init__(self, store: Store):
        super().__init__()
        self.store = store
        self.today = date.today()
        self.selected = self.today
        self.month = self.today.month
        self.year = self.today.year
        layout = column(self, 3, 7)
        bar = QHBoxLayout()
        self.heading = lbl('', 'heading')
        bar.addWidget(button('‹', lambda: self.change_month(-1), 'subtle'))
        bar.addWidget(self.heading, 1, Qt.AlignmentFlag.AlignCenter)
        bar.addWidget(button('›', lambda: self.change_month(1), 'subtle'))
        layout.addLayout(bar)
        weeks = QGridLayout()
        weeks.setHorizontalSpacing(3)
        weeks.setVerticalSpacing(4)
        for i, weekday in enumerate(('ПН', 'ВТ', 'СР', 'ЧТ', 'ПТ', 'СБ', 'ВС')):
            d = lbl(weekday, 'muted')
            d.setAlignment(Qt.AlignmentFlag.AlignCenter)
            weeks.addWidget(d, 0, i)
        self.grid = weeks
        self.cells = []
        for row in range(6):
            for col in range(7):
                b = QPushButton('')
                b.setFixedHeight(36)
                b.setMinimumWidth(24)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.clicked.connect(lambda checked=False, widget=b: self.selected_day.emit(widget.property('dayISO')))
                weeks.addWidget(b, row+1, col)
                self.cells.append(b)
        layout.addLayout(weeks)
        self.render()

    def change_month(self, delta: int):
        first = date(self.year, self.month, 1)
        m = first.month + delta
        self.year += (m-1) // 12
        self.month = (m-1) % 12 + 1
        self.render()

    def set_selected(self, iso: str):
        d = date.fromisoformat(iso)
        self.selected = d
        self.year, self.month = d.year, d.month
        self.render()

    def render(self):
        self.heading.setText(f'{RU_MONTHS_N[self.month]} {self.year}')
        first = date(self.year, self.month, 1)
        offset = first.weekday()
        start = first - timedelta(days=offset)
        p = PALETTES.get(getattr(self, 'palette_key', 'rose'), PALETTES['rose'])
        for i, b in enumerate(self.cells):
            d = start + timedelta(days=i)
            iso = d.isoformat()
            info = self.store.day(iso)
            total = len(info.get('tasks', []))
            completed = sum(t.get('status') == 'done' for t in info.get('tasks', []))
            planned = bool(info)
            same = d.month == self.month
            bg = p['paper'] if same else p['sidebar']
            fg = p['ink'] if same else '#B6B0AC'
            edge = 'transparent'
            if d == self.today:
                edge = p['pink']
            if planned and same:
                bg = p['rose_soft']
            if total and total == completed:
                bg = p['soft']
            if d == self.selected:
                bg, fg, edge = p['accent'], '#FFFFFF', p['accent']
            dot = ' •' if planned and same else ''
            b.setText(f'{d.day}{dot}')
            b.setStyleSheet(f'QPushButton {{ background: {bg}; color: {fg}; border: 1px solid {edge}; border-radius: 9px; padding: 2px; font-weight: bold; }} '
                            f'QPushButton:hover {{ border: 1px solid {p["marker"]}; }}')
            b.setToolTip(f'{iso}  ·  {completed}/{total} задач' if planned else iso)
            b.setProperty('dayISO', iso)


class TaskDialog(QDialog):
    def __init__(self, store: Store, day: str, task: dict | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Редактирование задачи' if task else 'Новая задача')
        self.setMinimumWidth(420)
        self.day = QDateEdit(QDate.fromString(day, 'yyyy-MM-dd'))
        self.day.setCalendarPopup(True)
        self.day.setDisplayFormat('dd.MM.yyyy')
        self.title_edit = QLineEdit(task.get('title', '') if task else '')
        self.title_edit.setPlaceholderText('Например, сравнить ORB и SIFT')
        self.condition = QPlainTextEdit(task.get('done_when', '') if task else '')
        self.condition.setPlaceholderText('Что должно существовать после выполнения?')
        self.condition.setFixedHeight(76)
        self.minutes = QSpinBox()
        self.minutes.setRange(0, 10000)
        self.minutes.setSuffix(' мин')
        self.minutes.setValue(int(task.get('estimate_minutes', 45)) if task else 45)
        self.goal_box = QComboBox()
        self.goal_box.addItem('— без привязки —', '')
        for milestone in store.read_semester()['milestones']:
            self.goal_box.addItem(milestone.get('title','Цель'), milestone.get('id'))
        if task:
            idx = self.goal_box.findData(task.get('milestone_id', ''))
            self.goal_box.setCurrentIndex(idx if idx >= 0 else 0)
        form = QFormLayout(self)
        form.setContentsMargins(20, 20, 20, 20)
        form.addRow('Дата', self.day)
        form.addRow('Задача', self.title_edit)
        form.addRow('Готово, когда…', self.condition)
        form.addRow('Оценка', self.minutes)
        form.addRow('Цель семестра', self.goal_box)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.validate)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def validate(self):
        if not self.title_edit.text().strip():
            QMessageBox.warning(self, 'Нужен заголовок', 'Введи название задачи.')
        else:
            self.accept()

    def values(self):
        return {'day': self.day.date().toString('yyyy-MM-dd'),
                'title': self.title_edit.text().strip(), 'done_when': self.condition.toPlainText(),
                'estimate_minutes': self.minutes.value(), 'milestone_id': self.goal_box.currentData()}


class DayDialog(QDialog):
    def __init__(self, day: str, info: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle('План дня')
        self.setMinimumWidth(410)
        self.day = QDateEdit(QDate.fromString(day, 'yyyy-MM-dd'))
        self.day.setCalendarPopup(True)
        self.day.setDisplayFormat('dd.MM.yyyy')
        self.title = QLineEdit(info.get('title',''))
        self.goal = QPlainTextEdit(info.get('goal',''))
        self.goal.setFixedHeight(75)
        self.minutes = QSpinBox()
        self.minutes.setRange(0, 10000)
        self.minutes.setSuffix(' мин')
        self.minutes.setValue(int(info.get('estimate_minutes', 60)))
        form = QFormLayout(self)
        form.setContentsMargins(20, 20, 20, 20)
        for label_, control in [('Дата', self.day), ('Тема дня', self.title),
                                ('Главная цель', self.goal), ('Плановое время', self.minutes)]:
            form.addRow(label_, control)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)


class MilestoneDialog(QDialog):
    def __init__(self, info: dict | None = None, parent=None):
        super().__init__(parent)
        info = info or {}
        self.setWindowTitle('Семестровая цель')
        self.setMinimumWidth(420)
        self.title = QLineEdit(info.get('title', ''))
        self.details = QPlainTextEdit(info.get('description', ''))
        self.details.setFixedHeight(86)
        self.due = QDateEdit()
        self.due.setCalendarPopup(True)
        self.due.setDisplayFormat('dd.MM.yyyy')
        self.due.setDate(QDate.fromString(info.get('due','2026-12-20'), 'yyyy-MM-dd'))
        self.estimate = QSpinBox()
        self.estimate.setRange(0, 100000)
        self.estimate.setSuffix(' мин')
        self.estimate.setValue(int(info.get('estimate_minutes', 180)))
        form = QFormLayout(self)
        form.setContentsMargins(20, 20, 20, 20)
        for title, widget in [('Название', self.title), ('Результат и критерий', self.details),
                              ('Желаемый срок', self.due), ('Примерное время', self.estimate)]:
            form.addRow(title, widget)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.validate)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def validate(self):
        if not self.title.text().strip():
            QMessageBox.warning(self, 'Нужен заголовок', 'Укажи цель семестра.')
        else:
            self.accept()


class Popout(QMainWindow):
    """Temporarily reparents the *same* editor widget: there cannot be two conflicting copies."""
    returning = Signal(str, object)

    def __init__(self, kind: str, panel: QWidget):
        super().__init__()
        self.kind = kind
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle('UIRS Journal · ' + ('Задачи дня' if kind == 'tasks' else 'Исследовательский дневник'))
        self.setCentralWidget(panel)
        self.resize(510 if kind == 'tasks' else 650, 690)

    def closeEvent(self, event: QCloseEvent):
        # Disown before reattaching to the splitter in the owner.
        content = self.takeCentralWidget()
        self.returning.emit(self.kind, content)
        event.accept()


class TasksPane(QFrame):
    def __init__(self, main):
        super().__init__()
        self.setObjectName('paper')
        self.main = main
        self.day = ''
        self.setMinimumWidth(160)
        outer = column(self, 17, 12)
        row = QHBoxLayout()
        row.addWidget(lbl('Сегодня в плане', 'heading'), 1)
        row.addWidget(button('↗', lambda: main.float_panel('tasks'), 'subtle'))
        outer.addLayout(row)
        self.stats = lbl('', 'muted')
        outer.addWidget(self.stats)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        outer.addWidget(self.progress)
        content = QWidget()
        self.tasks_layout = column(content, 0, 6)
        outer.addWidget(scrollable(content), 1)
        row2 = QHBoxLayout()
        row2.addWidget(button('+  Новая задача', self.add_task, 'primary'), 1)
        row2.addWidget(button('✎ День', lambda: self.main.edit_day(), 'subtle'))
        outer.addLayout(row2)

    def add_task(self):
        self.main.edit_task(self.day)

    def show_day(self, day: str):
        self.day = day
        wipe(self.tasks_layout)
        info = self.main.store.day(day)
        tasks = info.get('tasks', [])
        ready = sum(t.get('status') == 'done' for t in tasks)
        self.progress.setMaximum(max(len(tasks), 1))
        self.progress.setValue(ready)
        self.stats.setText(f'{ready} из {len(tasks)} выполнено  ·  {int(info.get("estimate_minutes",0))} мин план')
        if not tasks:
            self.tasks_layout.addWidget(lbl('В этот день ещё нет задач. Можно запланировать первую прямо здесь.', 'muted', True))
        for index, task in enumerate(tasks):
            card = QFrame()
            card.setObjectName('taskCard')
            layout = column(card, 9, 4)
            line = QHBoxLayout()
            cb = QCheckBox('')
            title_label = lbl(task.get('title','Задача'), '', True)
            title_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            cb.setChecked(task.get('status') == 'done')
            cb.setToolTip(task.get('title', ''))
            cb.toggled.connect(lambda checked, d=day, tid=task.get('id',''): self.main.toggle_task(d, str(tid), checked))
            line.addWidget(cb)
            line.addWidget(title_label, 1)
            line.addWidget(button('✎', lambda checked=False, d=day, tid=task.get('id',''): self.main.edit_task(d, str(tid)), 'subtle'))
            layout.addLayout(line)
            condition = task.get('done_when','')
            if condition:
                layout.addWidget(lbl('Готово, когда: ' + condition, 'muted', True))
            mins = task.get('estimate_minutes')
            if mins is None:
                mins = round(int(info.get('estimate_minutes',0)) / len(tasks)) if tasks else 0
                note = '≈'
            else:
                note = ''
            measured = self.main.timer.task_seconds(str(task.get('id','')))
            link = task.get('milestone_id')
            meta = f'{note}{mins} мин в плане  ·  {display_duration(measured)} затрачено'
            if link:
                meta += '  ·  цель семестра'
            layout.addWidget(lbl(meta, 'muted', True))
            self.tasks_layout.addWidget(card)
        self.tasks_layout.addStretch(1)


class NotesPane(QFrame):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.setObjectName('paper')
        self.setMinimumWidth(160)
        outer = column(self, 18, 10)
        row = QHBoxLayout()
        row.addWidget(lbl('Полевой дневник', 'heading'), 1)
        row.addWidget(button('↗', lambda: main.float_panel('notes'), 'subtle'))
        outer.addLayout(row)
        outer.addWidget(lbl('Записывай маленькие открытия, ошибки, числа и вопросы.', 'muted', True))
        inner = QWidget()
        self.field_layout = column(inner, 1, 9)
        self.fields = {}
        hints = {
            'done': 'Какие действия реально выполнил?',
            'results': 'Метрики, числа, наблюдения, имена файлов…',
            'problems': 'Что пошло не так? Какие остались вопросы?',
            'conclusion': 'Что это означает для метода локализации?',
            'next': 'Один конкретный следующий шаг…',
            'files': 'docs/experiments/…   src/…   results/…',
        }
        for key in FIELDS:
            self.field_layout.addWidget(lbl(TITLES[key], 'eyebrow'))
            editor = QPlainTextEdit()
            editor.setPlaceholderText(hints[key])
            editor.setFixedHeight(105 if key not in ('done','results') else 145)
            editor.textChanged.connect(main.schedule_note_save)
            self.fields[key] = editor
            self.field_layout.addWidget(editor)
            self.field_layout.addSpacing(6)
        outer.addWidget(scrollable(inner), 1)
        self.save_status = lbl('Автосохранение включено', 'muted')
        row2 = QHBoxLayout()
        row2.addWidget(self.save_status, 1)
        row2.addWidget(button('Сохранить', self.main.save_note, 'primary'))
        outer.addLayout(row2)

    def load(self, values: dict):
        for key, editor in self.fields.items():
            editor.blockSignals(True)
            editor.setPlainText(values.get(key, ''))
            editor.blockSignals(False)

    def values(self) -> dict:
        return {key: editor.toPlainText() for key, editor in self.fields.items()}


class JournalWindow(QMainWindow):
    def __init__(self, root: Path):
        super().__init__()
        self.root = root.resolve()
        self.store = Store(self.root)
        self.settings = QSettings('UIRS', 'BotanicalJournal')
        self.theme = str(self.settings.value('theme','rose'))
        if self.theme not in PALETTES:
            self.theme = 'rose'
        self.font_scale = int(self.settings.value('font_scale',100))
        self.selected = date.today().isoformat()
        self._loading = False
        self._dirty = False
        self._refreshing_sem = False
        self.floating: dict[str, Popout] = {}
        self.work_timer = WorkTimer(self.root, auto_start=True)
        self.timer = self.work_timer
        self.mini_timer = None
        self.note_delay = QTimer(self)
        self.note_delay.setSingleShot(True)
        self.note_delay.setInterval(850)
        self.note_delay.timeout.connect(self.save_note)
        self.tick_clock = QTimer(self)
        self.tick_clock.setInterval(1000)
        self.tick_clock.timeout.connect(self.tick)
        self.daily_timer_ticks = 0
        self.setWindowTitle('UIRS Journal · ботанический исследовательский дневник')
        self.resize(1270, 830)
        self.setMinimumSize(540, 480)
        self.build_ui()
        self.apply_style()
        geometry = self.settings.value('geometry')
        if geometry:
            self.restoreGeometry(geometry)
        self.select_day(self.selected)
        self.refresh_planner()
        self.refresh_semester()
        self.update_rewards()
        self.refresh_timer_choices()
        self.tick_clock.start()

    def build_ui(self):
        body = QWidget()
        self.setCentralWidget(body)
        layout = QHBoxLayout(body)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        self.sidebar = QFrame()
        self.sidebar.setObjectName('sidebar')
        self.sidebar.setFixedWidth(260)
        left = column(self.sidebar, 18, 12)
        left.addWidget(lbl('HERBARIUM  /  UIRS', 'eyebrow'))
        left.addWidget(lbl('Research diary', 'brand'))
        left.addWidget(lbl('Локализация робота · маленькие шаги каждый день', 'muted', True))
        left.addWidget(Flowers(), 0, Qt.AlignmentFlag.AlignCenter)
        self.nav_buttons = []
        for i, text in enumerate(('⌂    Рабочий день', '▤    Планы и задачи', '✿    Сад достижений')):
            b = button(text, lambda checked=False, page=i: self.page(page), 'nav')
            left.addWidget(b)
            self.nav_buttons.append(b)
        left.addSpacing(10)
        self.calendar = PaperCalendar(self.store)
        self.calendar.selected_day.connect(self.select_day)
        left.addWidget(self.calendar)
        left.addWidget(button('Сегодня  ↗', lambda: self.select_day(date.today().isoformat()), 'subtle'))
        left.addStretch(1)
        self.progress_global = QProgressBar()
        self.progress_global.setTextVisible(False)
        left.addWidget(self.progress_global)
        self.global_label = lbl('', 'muted')
        left.addWidget(self.global_label)
        self.coins_label = lbl('✿  0 монеток', 'eyebrow')
        left.addWidget(self.coins_label)
        layout.addWidget(self.sidebar)

        right = QVBoxLayout()
        right.setSpacing(13)
        layout.addLayout(right, 1)
        self.banner = QFrame()
        self.banner.setObjectName('cover')
        banner = QHBoxLayout(self.banner)
        banner.setContentsMargins(20, 13, 20, 13)
        banner.setSpacing(8)
        menu = button('☰', self.toggle_sidebar, 'subtle')
        menu.setToolTip('Свернуть или открыть боковую панель')
        banner.addWidget(menu)
        self.brand_block = QWidget()
        brand = QVBoxLayout(self.brand_block)
        brand.setContentsMargins(0, 0, 0, 0)
        brand.setSpacing(2)
        brand.addWidget(lbl('НАУЧНЫЙ ПЛАНЕР', 'eyebrow'))
        brand.addWidget(lbl('Мой исследовательский сад', 'heading'))
        banner.addWidget(self.brand_block, 1)
        self.task_caption = lbl('Над чем работаем?', 'muted')
        banner.addWidget(self.task_caption)
        self.timer_task = QComboBox()
        self.timer_task.setMinimumWidth(125)
        self.timer_task.setMaximumWidth(230)
        self.timer_task.currentIndexChanged.connect(self.choose_timing_task)
        banner.addWidget(self.timer_task)
        self.timer_display = lbl('00:00:00', 'heading')
        banner.addWidget(self.timer_display)
        self.pause_button = button('Пауза Ⅱ', self.toggle_timer, 'primary')
        banner.addWidget(self.pause_button)
        banner.addWidget(button('↗', self.open_mini_timer, 'subtle'))
        right.addWidget(self.banner)

        self.pages = QStackedWidget()
        right.addWidget(self.pages, 1)
        self.build_day_page()
        self.build_planner_page()
        self.build_rewards_page()
        self.page(0)

        footer = QHBoxLayout()
        self.status = lbl('Дневник хранится локально · Markdown + YAML', 'muted')
        footer.addWidget(self.status, 1)
        footer.addWidget(lbl('Оформление', 'muted'))
        self.theme_choice = QComboBox()
        self.theme_choice.addItem('Розовый сад', 'rose')
        self.theme_choice.addItem('Ирис и шалфей', 'iris')
        self.theme_choice.setCurrentIndex(max(0, self.theme_choice.findData(self.theme)))
        self.theme_choice.currentIndexChanged.connect(self.change_style)
        footer.addWidget(self.theme_choice)
        self.font_choice = QComboBox()
        for value, name in ((90,'90%'), (100,'100%'), (110,'110%'), (120,'120%')):
            self.font_choice.addItem(name, value)
        self.font_choice.setCurrentIndex(max(0, self.font_choice.findData(self.font_scale)))
        self.font_choice.currentIndexChanged.connect(self.change_style)
        footer.addWidget(self.font_choice)
        right.addLayout(footer)

    def build_day_page(self):
        page = QWidget()
        body = column(page, 0, 12)
        header = QFrame()
        header.setObjectName('paper')
        content = column(header, 19, 5)
        self.day_overline = lbl('', 'eyebrow')
        content.addWidget(self.day_overline)
        self.day_heading = lbl('', 'hero', True)
        content.addWidget(self.day_heading)
        self.day_goal = lbl('', 'muted', True)
        content.addWidget(self.day_goal)
        body.addWidget(header)
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.tasks_panel = TasksPane(self)
        self.notes_panel = NotesPane(self)
        self.split.addWidget(self.tasks_panel)
        self.split.addWidget(self.notes_panel)
        self.split.setChildrenCollapsible(True)
        self.split.setSizes([430, 690])
        try:
            saved_split = self.settings.value('split_sizes')
            if saved_split:
                self.split.setSizes([int(x) for x in saved_split])
        except (ValueError, TypeError):
            pass
        body.addWidget(self.split, 1)
        self.pages.addWidget(page)

    def build_planner_page(self):
        page = QFrame()
        page.setObjectName('paper')
        main = column(page, 20, 12)
        main.addWidget(lbl('План — это черновик, который можно менять', 'hero', True))
        main.addWidget(lbl('Переноси, уточняй и добавляй задачи. Оценки времени — ориентиры, не обязательства.', 'muted', True))
        tabs = QTabWidget()
        main.addWidget(tabs, 1)
        month = QWidget()
        ml = column(month, 13, 9)
        top = QHBoxLayout()
        self.month_filter = QComboBox()
        self.month_filter.currentIndexChanged.connect(self.populate_plan_tree)
        top.addWidget(self.month_filter)
        top.addStretch(1)
        top.addWidget(button('+ День', self.edit_day))
        top.addWidget(button('+ Задача', lambda: self.edit_task(self.selected), 'primary'))
        ml.addLayout(top)
        self.plan_tree = QTreeWidget()
        self.plan_tree.setHeaderLabels(['День / задача', 'Оценка', 'Факт', 'Статус'])
        self.plan_tree.setAlternatingRowColors(True)
        self.plan_tree.setColumnWidth(0, 450)
        self.plan_tree.itemDoubleClicked.connect(self.plan_open_item)
        ml.addWidget(self.plan_tree, 1)
        bar = QHBoxLayout()
        bar.addWidget(button('✎ Редактировать выбранное', self.edit_selected_plan))
        bar.addWidget(button('→ Перенести задачу', self.move_selected_task))
        bar.addWidget(button('Удалить задачу', self.delete_selected_task, 'subtle'))
        ml.addLayout(bar)
        self.month_caption = lbl('', 'muted')
        ml.addWidget(self.month_caption)
        tabs.addTab(month, 'На месяц / по дням')

        semester = QWidget()
        sl = column(semester, 13, 9)
        row = QHBoxLayout()
        row.addWidget(lbl('Большие цели на семестр', 'heading'), 1)
        row.addWidget(button('+ Цель', self.edit_milestone, 'primary'))
        sl.addLayout(row)
        sl.addWidget(lbl('Связывай ежедневные задачи с целями семестра через поле «Цель семестра».', 'muted', True))
        self.sem_tree = QTreeWidget()
        self.sem_tree.setHeaderLabels(['Семестровый результат', 'Дедлайн', 'Оценка', 'Статус'])
        self.sem_tree.setColumnWidth(0, 465)
        self.sem_tree.itemChanged.connect(self.on_milestone_toggle)
        self.sem_tree.itemDoubleClicked.connect(lambda item, col: self.edit_milestone())
        sl.addWidget(self.sem_tree, 1)
        actions = QHBoxLayout()
        actions.addWidget(button('✎ Изменить цель', self.edit_milestone))
        actions.addWidget(button('Удалить цель', self.delete_milestone, 'subtle'))
        sl.addLayout(actions)
        self.sem_caption = lbl('', 'muted')
        sl.addWidget(self.sem_caption)
        tabs.addTab(semester, 'На семестр')
        self.pages.addWidget(page)

    def build_rewards_page(self):
        page = QFrame()
        page.setObjectName('paper')
        outer = column(page, 21, 14)
        outer.addWidget(lbl('Маленькие победы', 'hero'))
        outer.addWidget(lbl('Здесь отмечаются реальные шаги — не количество часов, проведённых в окне.', 'muted', True))
        self.reward_numbers = lbl('', 'heading')
        outer.addWidget(self.reward_numbers)
        self.reward_streak = lbl('', 'muted')
        outer.addWidget(self.reward_streak)
        self.reward_pizza = lbl('', 'heading', True)
        outer.addWidget(self.reward_pizza)
        outer.addWidget(button('Отметить награду «Пицца» 🍕', self.claim_pizza))
        outer.addWidget(lbl('ГЕРБАРИЙ ДОСТИЖЕНИЙ', 'eyebrow'))
        holder = QWidget()
        self.achievement_layout = column(holder, 2, 8)
        outer.addWidget(scrollable(holder), 1)
        self.fact_label = lbl('', 'muted', True)
        outer.addWidget(self.fact_label)
        self.pages.addWidget(page)

    def page(self, idx: int):
        if idx == 1:
            self.refresh_planner()
            self.refresh_semester()
        if idx == 2:
            self.update_rewards()
        self.pages.setCurrentIndex(idx)
        for j, b in enumerate(self.nav_buttons):
            b.setObjectName('navActive' if j == idx else 'nav')
            b.style().unpolish(b)
            b.style().polish(b)

    def toggle_sidebar(self):
        self.sidebar.setVisible(not self.sidebar.isVisible())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, 'split') or not hasattr(self, 'brand_block'):
            return
        compact = self.width() < 1020
        self.brand_block.setVisible(not compact)
        self.task_caption.setVisible(not compact)
        self.split.setOrientation(Qt.Orientation.Vertical if compact else Qt.Orientation.Horizontal)
        if self.width() < 810 and self.sidebar.isVisible():
            self.sidebar.hide()

    def apply_style(self):
        self.setStyleSheet(make_styles(PALETTES[self.theme], self.font_scale))
        self.calendar.palette_key = self.theme
        self.calendar.render()

    def change_style(self, *_):
        self.theme = self.theme_choice.currentData()
        self.font_scale = self.font_choice.currentData()
        self.settings.setValue('theme', self.theme)
        self.settings.setValue('font_scale', self.font_scale)
        self.apply_style()
        if self.mini_timer is not None:
            self.mini_timer.setStyleSheet(make_styles(PALETTES[self.theme], self.font_scale))

    def select_day(self, day: str):
        try:
            day_date = date.fromisoformat(day)
        except ValueError:
            return
        if self.selected != day and not self.save_note():
            return
        self.selected = day
        self.calendar.set_selected(day)
        info = self.store.day(day)
        self.day_overline.setText(f'{RU_WEEKDAYS[day_date.weekday()].upper()} · {day_date.day} {RU_MONTHS[day_date.month].upper()} {day_date.year}')
        self.day_heading.setText(info.get('title', 'Свободная страница'))
        spent = self.timer.seconds_for(day)
        estimate = int(info.get('estimate_minutes',0))
        self.day_goal.setText((info.get('goal') or 'Сегодня можно запланировать работу или записать результаты.') +
                              f'    ·    в плане: {estimate} мин    ·    затрачено: {display_duration(spent)}')
        self.tasks_panel.show_day(day)
        self._loading = True
        try:
            self.notes_panel.load(self.store.read_note(day))
        except Exception as error:
            QMessageBox.warning(self, 'Ошибка чтения', str(error))
        finally:
            self._loading = False
        self._dirty = False
        self.notes_panel.save_status.setText('Все записи сохраняются локально')
        self.refresh_global_progress()
        self.page(0)

    def schedule_note_save(self):
        if not self._loading:
            self._dirty = True
            self.notes_panel.save_status.setText('Сохраняю…')
            self.note_delay.start()

    def save_note(self) -> bool:
        if not hasattr(self,'notes_panel'):
            return True
        if self._loading or not self._dirty:
            return True
        self.note_delay.stop()
        try:
            # Save even when another panel is detached: it is the same live widget.
            self.store.save_note(self.selected, self.notes_panel.values())
            self._dirty = False
            self.notes_panel.save_status.setText(f'✓  docs/daily/{self.selected}.md')
            return True
        except Exception as error:
            self.notes_panel.save_status.setText('⚠ Не удалось сохранить')
            QMessageBox.warning(self, 'Не удалось сохранить дневник', str(error))
            return False

    def refresh_global_progress(self):
        done, total = self.store.progress()
        self.progress_global.setMaximum(max(total,1))
        self.progress_global.setValue(done)
        self.global_label.setText(f'{done} / {total} выполненных задач')
        self.coins_label.setText(f'✿  {self.coins()} монеток')

    def toggle_task(self, day: str, task_id: str, done: bool):
        try:
            self.store.set_task_done(day, task_id, done)
            # Do not reset the journal text while its editor has focus.
            self.tasks_panel.show_day(day)
            self.calendar.render()
            self.refresh_global_progress()
            self.refresh_timer_choices()
            self.update_rewards()
            self.schedule_note_save()
        except Exception as error:
            QMessageBox.warning(self, 'Ошибка записи задачи', str(error))

    def edit_day(self):
        info = self.store.day(self.selected)
        dlg = DayDialog(self.selected, info, self)
        if info:
            dlg.day.setEnabled(False)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            day = dlg.day.date().toString('yyyy-MM-dd')
            try:
                self.store.set_day(day, dlg.title.text(), dlg.goal.toPlainText(), dlg.minutes.value())
                self.select_day(day)
                self.refresh_planner()
            except Exception as error:
                QMessageBox.warning(self, 'Ошибка редактирования', str(error))

    def edit_task(self, day: str, task_id: str = ''):
        task = self.store.find_task(day, task_id) if task_id else None
        dlg = TaskDialog(self.store, day, task, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        values = dlg.values()
        dst = values.pop('day')
        try:
            if task:
                self.store.update_task(day, task_id, **values)
                if dst != day:
                    self.store.move_task(day, task_id, dst)
            else:
                self.store.add_task(dst, **values)
            self.select_day(dst)
            self.calendar.render()
            self.refresh_planner()
            self.refresh_timer_choices()
        except Exception as error:
            QMessageBox.warning(self, 'Ошибка редактирования', str(error))

    def float_panel(self, kind: str):
        if kind in self.floating:
            self.floating[kind].raise_()
            self.floating[kind].activateWindow()
            return
        panel = self.tasks_panel if kind == 'tasks' else self.notes_panel
        panel.setParent(None)
        popup = Popout(kind, panel)
        popup.returning.connect(self.return_panel)
        self.floating[kind] = popup
        popup.show()

    def return_panel(self, kind: str, content=None):
        panel = content or (self.tasks_panel if kind == 'tasks' else self.notes_panel)
        index = 0 if kind == 'tasks' else 1
        self.split.insertWidget(index, panel)
        self.floating.pop(kind, None)

    # ---- Month planner and the separate, editable semester roadmap ----
    def refresh_planner(self):
        self.month_filter.blockSignals(True)
        previously = self.month_filter.currentData()
        self.month_filter.clear()
        self.month_filter.addItem('Все дни плана', '')
        months = sorted({day[:7] for day in self.store.date_to_plan})
        for ym in months:
            yy, mm = [int(x) for x in ym.split('-')]
            self.month_filter.addItem(f'{RU_MONTHS_N[mm]} {yy}', ym)
        index = self.month_filter.findData(previously)
        if index < 0:
            index = self.month_filter.findData(self.selected[:7])
        self.month_filter.setCurrentIndex(max(index,0))
        self.month_filter.blockSignals(False)
        self.populate_plan_tree()

    def populate_plan_tree(self, *_):
        if not hasattr(self, 'plan_tree'):
            return
        self.plan_tree.clear()
        period = self.month_filter.currentData() or ''
        days = [d for d in sorted(self.store.date_to_plan) if d.startswith(period)]
        planned_minutes = completed = total = 0
        for day in days:
            info = self.store.day(day)
            top = QTreeWidgetItem([
                f'{day[8:]}.{day[5:7]}   ·   {info.get("title","Исследовательский день")}',
                f'{int(info.get("estimate_minutes",0))} мин',
                display_duration(self.timer.seconds_for(day)),
                '',
            ])
            top.setData(0, Qt.ItemDataRole.UserRole, ('day', day, ''))
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            self.plan_tree.addTopLevelItem(top)
            planned_minutes += int(info.get('estimate_minutes',0))
            for task in info.get('tasks', []):
                done = task.get('status') == 'done'
                total += 1
                completed += int(done)
                estimate = task.get('estimate_minutes', '≈' + str(round(int(info.get('estimate_minutes',0)) / max(1,len(info.get('tasks',[]))))))
                child = QTreeWidgetItem([
                    f'     {"✓" if done else "○"}   {task.get("title", "")}',
                    f'{estimate} мин', display_duration(self.timer.task_seconds(str(task.get('id','')))),
                    'Готово' if done else 'В процессе',
                ])
                child.setData(0, Qt.ItemDataRole.UserRole, ('task',day,str(task.get('id',''))))
                top.addChild(child)
            top.setExpanded(day == self.selected)
        self.month_caption.setText(f'{len(days)} дней · {completed}/{total} задач · {planned_minutes//60} ч {planned_minutes%60} мин в плане')

    def selected_plan_item(self):
        item = self.plan_tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def plan_open_item(self, item, col):
        kind, day, tid = item.data(0, Qt.ItemDataRole.UserRole)
        if kind == 'day':
            self.select_day(day)
        else:
            self.edit_task(day, tid)

    def edit_selected_plan(self):
        selected = self.selected_plan_item()
        if not selected:
            return self.edit_day()
        kind, day, tid = selected
        if kind == 'day':
            self.select_day(day)
            self.edit_day()
        else:
            self.edit_task(day, tid)

    def move_selected_task(self):
        selection = self.selected_plan_item()
        if not selection or selection[0] != 'task':
            QMessageBox.information(self, 'Перенести задачу', 'Выбери конкретную задачу в списке.')
            return
        _, day, tid = selection
        # The task editor includes an editable date, and preserves ID, status and history.
        self.edit_task(day, tid)

    def delete_selected_task(self):
        selection = self.selected_plan_item()
        if not selection or selection[0] != 'task':
            QMessageBox.information(self, 'Удаление', 'Выбери задачу в списке.')
            return
        _, day, tid = selection
        task = self.store.find_task(day,tid)
        if QMessageBox.question(self, 'Удалить задачу?',
               f'Удалить «{task.get("title", "") if task else tid}» из плана? Записи дневника не удаляются.',
               QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.store.delete_task(day,tid)
        self.select_day(self.selected)
        self.refresh_planner()
        self.refresh_timer_choices()

    def refresh_semester(self):
        self._refreshing_sem = True
        self.sem_tree.clear()
        data = self.store.read_semester()
        planned = 0
        ready = 0
        for entry in data['milestones']:
            done = entry.get('status') == 'done'
            ready += int(done)
            planned += int(entry.get('estimate_minutes',0))
            item = QTreeWidgetItem([
                entry.get('title',''), entry.get('due','—'),
                f'{int(entry.get("estimate_minutes",0))//60} ч {int(entry.get("estimate_minutes",0))%60} мин',
                'Выполнено' if done else 'В планах',
            ])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(0, Qt.CheckState.Checked if done else Qt.CheckState.Unchecked)
            item.setData(0, Qt.ItemDataRole.UserRole, entry.get('id'))
            item.setToolTip(0, entry.get('description',''))
            self.sem_tree.addTopLevelItem(item)
        self.sem_caption.setText(f'{ready}/{len(data["milestones"])} больших целей · {planned//60} ч {planned%60} мин ориентировочно')
        self._refreshing_sem = False

    def current_milestone(self):
        item = self.sem_tree.currentItem()
        if item:
            mid = item.data(0, Qt.ItemDataRole.UserRole)
            for milestone in self.store.read_semester()['milestones']:
                if milestone.get('id') == mid:
                    return milestone
        return None

    def edit_milestone(self):
        old = self.current_milestone()
        dlg = MilestoneDialog(old, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                self.store.upsert_milestone(
                    milestone_id=old['id'] if old else None,
                    title=dlg.title.text(), description=dlg.details.toPlainText(),
                    due=dlg.due.date().toString('yyyy-MM-dd'), estimate_minutes=dlg.estimate.value())
                self.refresh_semester()
            except Exception as error:
                QMessageBox.warning(self, 'Не удалось сохранить цель', str(error))

    def delete_milestone(self):
        entry = self.current_milestone()
        if not entry:
            return
        if QMessageBox.question(self, 'Удалить цель?',
             'Удалить семестровую цель? Существующие задачи дня останутся в плане.',
             QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self.store.delete_milestone(entry['id'])
            self.refresh_semester()

    def on_milestone_toggle(self, item, col):
        if self._refreshing_sem or col != 0:
            return
        mid = item.data(0, Qt.ItemDataRole.UserRole)
        if mid:
            self.store.toggle_milestone(mid, item.checkState(0) == Qt.CheckState.Checked)
            self.refresh_semester()
            self.update_rewards()

    # ---- Tracked work time, automatically starts at application launch ----
    def refresh_timer_choices(self):
        if not hasattr(self,'timer_task'):
            return
        previous = self.timer.task_id or ''
        self.timer_task.blockSignals(True)
        self.timer_task.clear()
        self.timer_task.addItem('Общая работа', '')
        today = date.today().isoformat()
        for task in self.store.day(today).get('tasks',[]):
            self.timer_task.addItem(task.get('title','Задача'), str(task.get('id','')))
        found = self.timer_task.findData(previous)
        self.timer_task.setCurrentIndex(found if found >= 0 else 0)
        self.timer_task.blockSignals(False)
        if found < 0 and previous:
            self.timer.select_task(None)

    def choose_timing_task(self, *_):
        if not hasattr(self,'timer_task'):
            return
        selected = self.timer_task.currentData() or None
        try:
            self.timer.select_task(selected)
        except Exception as error:
            QMessageBox.warning(self, 'Не удалось сохранить время', str(error))
        self.tick()

    def toggle_timer(self):
        try:
            self.timer.pause() if self.timer.active else self.timer.resume()
            self.tick()
        except Exception as error:
            QMessageBox.warning(self, 'Ошибка журнала времени', str(error))

    def tick(self):
        try:
            self.timer.tick()
            self.timer_display.setText(display_duration(self.timer.total_seconds()))
            self.pause_button.setText('Пауза Ⅱ' if self.timer.active else 'Продолжить ▶')
            if hasattr(self, 'mini_timer') and self.mini_timer is not None:
                self.mini_counter.setText(display_duration(self.timer.total_seconds()))
                self.mini_toggle.setText('Пауза Ⅱ' if self.timer.active else 'Продолжить ▶')
            self.daily_timer_ticks += 1
            if self.daily_timer_ticks % 30 == 0:
                self.refresh_global_progress()
                if self.pages.currentIndex() == 2:
                    self.update_rewards()
            if self.daily_timer_ticks % 60 == 0:
                self.tasks_panel.show_day(self.selected)
                if self.pages.currentIndex() == 1:
                    self.populate_plan_tree()
        except Exception as error:
            self.status.setText('Не удалось обновить таймер: ' + str(error))
            self.tick_clock.stop()

    def open_mini_timer(self):
        if getattr(self, 'mini_timer', None):
            self.mini_timer.show()
            self.mini_timer.raise_()
            return
        # Parentless utility window can stay visible when main app is minimized.
        mini = QWidget(None, Qt.WindowType.Window)
        mini.setWindowTitle('UIRS · Таймер')
        mini.setMinimumSize(240, 140)
        l = column(mini, 18, 12)
        l.addWidget(lbl('ВРЕМЯ ИССЛЕДОВАНИЯ', 'eyebrow'))
        self.mini_counter = lbl(display_duration(self.timer.total_seconds()), 'hero')
        l.addWidget(self.mini_counter)
        self.mini_toggle = button('Пауза Ⅱ' if self.timer.active else 'Продолжить ▶', self.toggle_timer, 'primary')
        l.addWidget(self.mini_toggle)
        mini.setStyleSheet(make_styles(PALETTES[self.theme], self.font_scale))
        self.mini_timer = mini
        mini.show()

    # ---- Gentle, derived achievements. No network calls and no purchases. ----
    ACHIEVEMENTS = (
        ('seed', 'Первое семечко', 'Заверши первую задачу', '✿'),
        ('five', 'Маленький гербарий', '5 выполненных задач', '❀'),
        ('ten', 'Десять шагов', '10 выполненных задач', '✧'),
        ('twenty', 'Первые двадцать', '20 выполненных задач', '✿'),
        ('hour', 'Час исследователя', 'Суммарно 60 минут работы', '◷'),
        ('five_hours', 'Пять часов упорства', 'Суммарно 5 часов работы', '◴'),
        ('streak3', 'Три дня подряд', 'Активность 3 дня подряд', '❀'),
        ('streak7', 'Неделя привычки', 'Активность 7 дней подряд', '❋'),
        ('orb', 'Привет, ORB!', 'Заверши задачу по ORB', '⌘'),
        ('vpr', 'Глаз исследователя', 'Заверши задачу по VPR/DINOv2', '◎'),
    )
    FACTS = (
        'Факт: ORB использует бинарные дескрипторы — их часто сравнивают расстоянием Хэмминга.',
        'Факт: Recall@1 проверяет, находится ли правильное место на первой позиции поиска.',
        'Факт: DINOv2 даёт полезные признаки изображения, но сам по себе не вычисляет координаты (x, y, θ).',
        'Факт: хороший отрицательный результат эксперимента часто важнее случайно удачной демонстрации.',
        'Факт: в VPR retrieval и точная метрическая локализация — разные задачи.',
    )

    @property
    def rewards_path(self):
        return self.root / 'docs' / 'rewards.json'

    def rewards_state(self):
        if self.rewards_path.exists():
            result = json.loads(self.rewards_path.read_text(encoding='utf-8'))
            return result if isinstance(result,dict) else {}
        return {'unlocked': [], 'claimed_pizza': False}

    def activity_days(self):
        days = set(self.timer.worked_days())
        for day in self.store.date_to_plan:
            if any(t.get('status') == 'done' for t in self.store.day(day).get('tasks', [])):
                days.add(day)
        return days

    def streak(self):
        today = date.today()
        days = self.activity_days()
        current = today if today.isoformat() in days else today - timedelta(days=1)
        count = 0
        while current.isoformat() in days:
            count += 1
            current -= timedelta(days=1)
        return count

    def badge_conditions(self):
        completed, _ = self.store.progress()
        seconds = self.timer.all_time_seconds()
        streak = self.streak()
        orb = vpr = False
        for plan in self.store.plans.values():
            for day in plan['days'].values():
                if any(t.get('status') == 'done' for t in day.get('tasks', [])):
                    group = str(day.get('category','')).lower()
                    orb |= group == 'orb' or any('orb' in t.get('title','').lower() and t.get('status')=='done' for t in day.get('tasks', []))
                    vpr |= group in ('vpr','dinov2') or any(('vpr' in t.get('title','').lower() or 'dino' in t.get('title','').lower()) and t.get('status') == 'done' for t in day.get('tasks', []))
        return {
            'seed': completed >= 1, 'five': completed >= 5, 'ten': completed >= 10,
            'twenty': completed >= 20, 'hour': seconds >= 3600,
            'five_hours': seconds >= 5 * 3600, 'streak3': streak >= 3,
            'streak7': streak >= 7, 'orb': orb, 'vpr': vpr,
        }

    def unlock_badges(self):
        state = self.rewards_state()
        old = set(state.get('unlocked', []))
        new = set(old)
        for badge, met in self.badge_conditions().items():
            if met:
                new.add(badge)
        if new != old:
            state['unlocked'] = sorted(new)
            atomic_write(self.rewards_path, json.dumps(state, ensure_ascii=False, indent=2) + '\n')
        return state

    def coins(self):
        completed, _ = self.store.progress()
        # Avoid rewarding mere app uptime with huge amounts of credits.
        time_coins = int(self.timer.all_time_seconds() // 1500)
        badges = len(self.rewards_state().get('unlocked', []))
        return completed * 10 + time_coins + badges * 15

    def update_rewards(self):
        if not hasattr(self, 'reward_numbers'):
            return
        state = self.unlock_badges()
        badges = set(state.get('unlocked', []))
        self.reward_numbers.setText(f'✿  {self.coins()} монеток     ·     {len(badges)}/{len(self.ACHIEVEMENTS)} значков')
        self.reward_streak.setText(f'Непрерывная серия: {self.streak()} дн.  ·  за активность считается задача или от 5 минут работы')
        if len(badges) == len(self.ACHIEVEMENTS):
            pizza_msg = '🍕 Все 10 значков собраны! Пицца заслужена.'
            if state.get('claimed_pizza'):
                pizza_msg += '  ·  награда отмечена'
        else:
            pizza_msg = f'До «пиццы за 10 достижений» осталось {len(self.ACHIEVEMENTS)-len(badges)} значков.'
        self.reward_pizza.setText(pizza_msg)
        wipe(self.achievement_layout)
        for key, name, condition, symbol in self.ACHIEVEMENTS:
            line = QFrame()
            line.setObjectName('miniCard')
            content = QHBoxLayout(line)
            content.setContentsMargins(13, 13, 13, 13)
            icon = lbl(symbol, 'heading')
            icon.setFixedWidth(35)
            content.addWidget(icon)
            words = QVBoxLayout()
            words.addWidget(lbl(name, 'heading'))
            words.addWidget(lbl(condition, 'muted', True))
            content.addLayout(words,1)
            content.addWidget(lbl('✓ Открыто' if key in badges else '○ Закрыто', 'muted'))
            self.achievement_layout.addWidget(line)
        self.achievement_layout.addStretch(1)
        self.fact_label.setText(self.FACTS[len(badges) % len(self.FACTS)])
        self.refresh_global_progress()

    def claim_pizza(self):
        state = self.unlock_badges()
        if len(state.get('unlocked', [])) < len(self.ACHIEVEMENTS):
            QMessageBox.information(self, 'Награда ещё впереди', 'Сначала собери все 10 значков.')
            return
        if state.get('claimed_pizza'):
            QMessageBox.information(self, 'Уже отмечено', 'Награда уже отмечена в дневнике.')
            return
        if QMessageBox.question(self, 'Отметить награду?', 'Отметить, что ты наградил себя пиццей?',
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            state['claimed_pizza'] = True
            atomic_write(self.rewards_path, json.dumps(state, ensure_ascii=False, indent=2) + '\n')
            self.update_rewards()

    def closeEvent(self, event: QCloseEvent):
        if not self.save_note():
            event.ignore()
            return
        try:
            self.timer.pause()
        except Exception as error:
            QMessageBox.warning(self, 'Ошибка записи времени', f'Не удалось сохранить таймер: {error}')
            event.ignore()
            return
        for popup in list(self.floating.values()):
            popup.close()
        if getattr(self, 'mini_timer', None):
            self.mini_timer.close()
        self.settings.setValue('geometry', self.saveGeometry())
        self.settings.setValue('split_sizes', self.split.sizes())
        event.accept()


def initialize_semester(store: Store):
    """Tentative, editable semester milestones. Never replace a user's existing file."""
    if store.semester_path.exists():
        return
    milestones = [
        ('M-LITERATURE', 'Систематизировать не менее 10 научных источников',
         'Для каждого источника: метод, особенности, достоинства, ограничения, применимость к УИРС.',
         '2026-12-15', 900),
        ('M-ARCH', 'Зафиксировать архитектуру системы локализации',
         'Выход системы, топологический граф и способы оценки результата описаны в docs/architecture/.',
         '2026-12-01', 240),
        ('M-DATA', 'Подготовить экспериментальный набор изображений',
         'Есть протокол съёмки, manifest, разбиение reference/query, идентификаторы мест.',
         '2026-11-02', 420),
        ('M-ORB', 'Проверить baseline на ORB',
         'Получены retrieval, визуализации совпадений, метрики и описание ошибок.',
         '2026-11-08', 420),
        ('M-VPR', 'Проверить предобученный VPR / DINOv2',
         'Есть повторяемый эксперимент и сопоставление с ORB на одних данных.',
         '2026-11-22', 450),
    ]
    store.save_semester({
        'name': 'УИРС · 5 семестр (черновой план)',
        'description': 'Черновые ориентиры; сроки и оценки времени можно менять в интерфейсе.',
        'milestones': [
            dict(id=mid, title=title, description=detail, due=due, estimate_minutes=minutes, status='todo')
            for mid, title, detail, due, minutes in milestones
        ],
    })


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('UIRS Journal')
    app.setOrganizationName('UIRS')
    app.setStyle('Fusion')
    root = Path(__file__).resolve().parents[2]
    if len(sys.argv) > 1:
        root = Path(sys.argv[1]).expanduser().resolve()
    if not (root / 'plan').is_dir():
        QMessageBox.critical(None, 'Не найден план', f'Папка plan/ отсутствует: {root}')
        return 1
    try:
        store = Store(root)
        initialize_semester(store)
        window = JournalWindow(root)
    except Exception as error:
        QMessageBox.critical(None, 'Ошибка запуска', str(error))
        return 1
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
