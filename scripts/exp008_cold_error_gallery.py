"""EXP-008: просмотр расхождений ORB и DINOv2 на COLD Cloudy -> Sunny.

Ничего не пересчитывает: использует predictions.csv из EXP-007.
Запуск из корня проекта: uv run python scripts/exp008_cold_error_gallery.py
"""

import csv
import html
import math
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
EXP7 = ROOT / "results/exp007_cold_cloudy_to_sunny"
OUT = ROOT / "results/exp008_cold_errors"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# Эти файлы уже созданы предыдущими экспериментами.
queries = {r["filename"]: r for r in read_csv(ROOT / "data/processed/cold_sunny_v1/query.csv")}
refs = {r["filename"]: r for r in read_csv(ROOT / "data/processed/cold_cloudy_v1/reference.csv")}
orb = {r["query"]: r for r in read_csv(EXP7 / "orb/predictions.csv")}
dino = {r["query"]: r for r in read_csv(EXP7 / "dinov2/predictions.csv")}

# Одинаковые Query обязательны для корректного попарного анализа.
assert queries.keys() == orb.keys() == dino.keys(), "Query в CSV не совпадают"

# Шрифт нужен только для удобных подписей; модель и изображения не меняем.
FONT_FILE = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
try:
    font = ImageFont.truetype(FONT_FILE, 18)
    title_font = ImageFont.truetype(FONT_FILE, 23)
except OSError:
    font = ImageFont.load_default()
    title_font = font

WIDTH, HEIGHT = 480, 360  # область каждой фотографии
HEADER = 155                # место под подписи над фотографией
GAP = 14


def num(value, digits=2):
    return f"{float(value):.{digits}f}" if value != "" else "нет"


def pose(row):
    return f"x={num(row['x'])}, y={num(row['y'])}, θ={math.degrees(float(row['angle'])):.0f}°"


def add_tile(canvas, index, row, lines, correct=None):
    """Одна колонка: заголовок, оценки, фотография без искажения пропорций."""
    left = GAP + index * (WIDTH + GAP)
    top = GAP
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((left, top, left + WIDTH, top + HEADER + HEIGHT),
                           radius=12, fill="#FFFFFF")

    color = "#222222" if correct is None else ("#168348" if correct else "#C33131")
    draw.text((left + 12, top + 8), lines[0], font=title_font, fill=color)
    for k, line in enumerate(lines[1:]):
        draw.text((left + 12, top + 42 + 24 * k), line, font=font, fill="#333333")

    if row is None:  # ORB вернул unknown и не выбрал эталон
        draw.text((left + 24, top + HEADER + 140), "Нет выбранного эталона", font=font, fill="#666666")
        return

    # Размещение JPEG в прямоугольнике без обрезки и растяжения.
    image_path = ROOT / row["path"]
    with Image.open(image_path) as file:
        photo = ImageOps.contain(ImageOps.exif_transpose(file).convert("RGB"), (WIDTH, HEIGHT))
    photo_x = left + (WIDTH - photo.width) // 2
    photo_y = top + HEADER + (HEIGHT - photo.height) // 2
    canvas.paste(photo, (photo_x, photo_y))


def make_card(query, a, b, group, number):
    """Три фотографии: истинный Query и два выбранных эталона."""
    q = queries[query]
    ra = refs.get(a["reference"])  # None для ORB unknown
    rb = refs.get(b["reference"])
    image = Image.new("RGB", (3 * WIDTH + 4 * GAP, HEADER + HEIGHT + 2 * GAP), "#E9EDF2")

    add_tile(image, 0, q, [
        f"QUERY — истина: {q['place']}",
        pose(q),
        f"Файл: {query[:34]}…",
    ])
    add_tile(image, 1, ra, [
        f"ORB → {a['predicted']}",
        f"Good matches: {num(a['score'], 0)} | margin: {num(a['margin_top2'], 0)}",
        f"XY: {num(a['xy_error_m'])} м | Δθ: {num(a['angle_error_deg'], 1)}°",
        f"Эталон: {pose(ra) if ra else 'нет'}",
    ], a["correct"] == "1")
    add_tile(image, 2, rb, [
        f"DINOv2 → {b['predicted']}",
        f"Cosine: {num(b['score'], 3)} | margin: {num(b['margin_top2'], 3)}",
        f"XY: {num(b['xy_error_m'])} м | Δθ: {num(b['angle_error_deg'], 1)}°",
        f"Эталон: {pose(rb) if rb else 'нет'}",
    ], b["correct"] == "1")

    dest = OUT / group / f"{number:02d}_{q['place']}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest, quality=88, optimize=True)
    return dest.relative_to(OUT).as_posix()


# Сравниваем именно правильность на каждом запросе, а не только предсказания.
counts = Counter()
report = []
cards = []
for query in queries:
    a, b = orb[query], dino[query]
    correct_orb = a["correct"] == "1"
    correct_dino = b["correct"] == "1"

    if correct_orb and not correct_dino:
        group = "only_orb"
    elif correct_dino and not correct_orb:
        group = "only_dinov2"
    elif not correct_orb and not correct_dino:
        group = "both_wrong"
    else:
        counts["both_correct"] += 1
        continue  # Эти кадры нас сейчас не интересуют.

    counts[group] += 1
    q = queries[query]
    report.append({
        "group": group,
        "query": query,
        "true_place": q["place"],
        "x": q["x"], "y": q["y"], "angle": q["angle"],
        "orb_place": a["predicted"], "orb_reference": a["reference"],
        "orb_matches": a["score"], "orb_margin": a["margin_top2"],
        "orb_xy_m": a["xy_error_m"],
        "dino_place": b["predicted"], "dino_reference": b["reference"],
        "dino_cosine": b["score"], "dino_margin": b["margin_top2"],
        "dino_xy_m": b["xy_error_m"],
    })
    card_path = make_card(query, a, b, group, counts[group])
    cards.append((group, card_path, q["place"], a["predicted"], b["predicted"]))

OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "cases.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=report[0].keys())
    writer.writeheader()
    writer.writerows(report)

# HTML удобнее огромной сводной картинки: можно листать все случаи в браузере.
labels = {
    "only_orb": "Прав только ORB",
    "only_dinov2": "Прав только DINOv2",
    "both_wrong": "Оба ошиблись",
}
sections = []
for group, label in labels.items():
    items = []
    for g, file, truth, a, b in cards:
        if g == group:
            items.append(
                f'<figure><img loading="lazy" src="{html.escape(file)}" alt="Сравнение">'
                f'<figcaption>Истина: {html.escape(truth)} · '
                f'ORB: {html.escape(a)} · DINOv2: {html.escape(b)}</figcaption></figure>'
            )
    sections.append(f'<h2>{label} — {counts[group]}</h2>' + "\n".join(items))

page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<title>EXP-008 — анализ ошибок COLD</title>
<style>
body{font-family:Arial,sans-serif;max-width:1600px;margin:30px auto;padding:0 18px;background:#f4f6f8;color:#222}
h1{font-size:27px}h2{margin-top:38px}figure{margin:14px 0 24px;background:white;padding:9px;border-radius:12px}
img{display:block;width:100%;height:auto}figcaption{font-size:14px;color:#555;margin:9px}
</style><h1>EXP-008 · Cloudy → Sunny · разбор ошибок</h1>
<p>Слева Query (истинное место), затем эталон ORB и эталон DINOv2.
Цвет названия метода: зелёный — правильно, красный — ошибка.
XY — расстояние до выбранного эталона, Δθ — разница ориентаций.</p>
""" + "\n".join(sections) + "</html>"
(OUT / "index.html").write_text(page, encoding="utf-8")

print(f"Оба правильны:     {counts['both_correct']}")
print(f"Только ORB:        {counts['only_orb']}")
print(f"Только DINOv2:    {counts['only_dinov2']}")
print(f"Оба ошиблись:     {counts['both_wrong']}")
print(f"Визуализации: {OUT / 'index.html'}")
print(f"Таблица:       {OUT / 'cases.csv'}")
