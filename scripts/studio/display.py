"""Оформление пространственных видов. Отдельная легенда каждого вида в координатах экрана."""

from functools import lru_cache

import numpy as np
import rerun as rr
import rerun.blueprint as bp
from PIL import Image, ImageDraw, ImageFont

BG = (18, 26, 37)
WHITE = (234, 240, 249)
BLUE = (73, 193, 255)
MINT = (36, 239, 178)
RED = (255, 83, 100)
GOLD = (255, 191, 65)
PURPLE = (194, 143, 255)
GREY = (145, 166, 193)
PALETTE = np.array(
    [
        [45, 201, 158],
        [129, 148, 174],
        [255, 197, 72],
        [247, 130, 68],
        [248, 66, 92],
        [162, 127, 231],
    ],
    "u1",
)
REASONS = ["доступно", "нет опоры", "уклон", "неровность", "препятствие", "габарит"]
REGIONS = np.array(
    [
        [64, 163, 218],
        [246, 183, 82],
        [66, 196, 160],
        [191, 143, 226],
        [221, 120, 143],
        [139, 182, 97],
        [108, 133, 217],
        [230, 139, 92],
    ],
    "u1",
)


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
        size,
    )


def strip(path, entries):
    width = 1560
    im = Image.new("RGB", (width, 68), BG)
    draw = ImageDraw.Draw(im)
    lengths = [draw.textlength(label, font=font(23)) for _, label in entries]
    gap = (width - sum(lengths) - 40 * len(entries)) / (len(entries) + 1)
    x = gap
    for (col, label), w in zip(entries, lengths, strict=True):
        draw.rounded_rectangle((x, 24, x + 21, 45), 4, fill=tuple(col))
        draw.text((x + 34, 34), label, fill=WHITE, font=font(23), anchor="lm")
        x += w + 40 + gap
    rr.log("ключ/" + path, rr.Image(np.asarray(im)), static=True)


def layout(xyz, title, tab, full, stats, before, metric):
    mid = (xyz.min(0) + xyz.max(0)) / 2
    extent = np.ptp(xyz, axis=0)

    def world(name, layers, angle=False, pair=False):
        span = max(extent[1] + 3, (extent[0] + 3) * (1.12 if pair else 0.79))
        delta = np.array([0.30, -0.60, 1.05]) if angle else np.array([0, -0.0001, 1.24])
        eye = bp.EyeControls3D(
            position=mid + span * delta,
            look_target=mid,
            eye_up=[0, 0, 1] if angle else [0, 1, 0],
        )
        return bp.Spatial3DView(
            origin="/зал",
            name=name,
            contents=["+ /зал/" + s + "/**" for s in layers.split()],
            eye_controls=eye,
            background=BG,
            line_grid=False,
        )

    def img(name, path):
        return bp.Spatial2DView(origin="/" + path, name=name, background=BG)

    def band(name, content, key):
        return bp.Vertical(
            content,
            img("Условные обозначения", "ключ/" + key),
            row_shares=[0.88, 0.12],
            name=name,
        )

    def twin(name, layer, angle=False):
        return bp.Horizontal(
            world("Исходная сцена  ·  контроль", "оригинал/срез " + layer, angle, True),
            world("Реконструкция  ·  " + title, "карта/срез " + layer, angle, True),
            name=name,
        )

    def stat(c):
        return (
            f"{c['area']:.1f} м²  ·  {c['parts']} комп.  ·  {c['places']} мест  ·  "
            + (f"{c['length']:.1f} м" if c["length"] is not None else "нет пути")
        )

    views = []
    if full:
        views.extend(
            [
                bp.Horizontal(
                    bp.Vertical(
                        world(
                            title + "   /   RGB-проезд",
                            "карта/срез след выдача истина варианты",
                            True,
                        ),
                        img("Состояние локализатора", "статус"),
                        row_shares=[0.80, 0.20],
                    ),
                    bp.Vertical(
                        img("Запрос  ·  новый RGB", "запрос"),
                        img("Обследование  ·  общие треки", "опора"),
                        bp.TimeSeriesView(
                            origin="/вес",
                            name="Оценки  ·  порог 0,90",
                            plot_legend=bp.PlotLegend(visible=False),
                            axis_y=bp.ScalarAxis(range=[0, 1.04]),
                        ),
                        row_shares=[0.395, 0.395, 0.21],
                    ),
                    column_shares=[0.66, 0.34],
                    name="Проезд",
                ),
                bp.Horizontal(
                    world(
                        "Поддержка PnP  ·  лучи к ориентирам",
                        "оригинал/срез выдача варианты лучи истина",
                        True,
                    ),
                    bp.Vertical(
                        img("Совпадения запроса и опоры", "пары"),
                        img("Состояние", "статус"),
                        bp.TimeSeriesView(origin="/ошибка", name="Ошибка XY, м"),
                        row_shares=[0.45, 0.24, 0.31],
                    ),
                    column_shares=[0.56, 0.44],
                    name="Связи",
                ),
                band(
                    "Траектории",
                    twin("Оценка и контроль", "эталон оценка выдача истина варианты"),
                    "проезд",
                ),
            ]
        )
    views.extend(
        [
            band("Опора", twin("Проверка центров", "допуск правка путь"), "опора"),
            band(
                "Места",
                bp.Horizontal(
                    world(
                        "Родительские области  ·  полости",
                        "оригинал/срез области",
                        pair=True,
                    ),
                    world(
                        "Локальные места и граф переходов",
                        "карта/срез места граф/переходы путь",
                        pair=True,
                    ),
                ),
                "места",
            ),
            band(
                "Путь",
                twin(
                    "Маршрут на двух поверхностях",
                    "места/границы граф/переходы путь контроль_пути выдача",
                ),
                "путь",
            ),
            band(
                "Изменения",
                bp.Horizontal(
                    world(
                        "База   /   " + stat(before), "оригинал/срез база", pair=True
                    ),
                    world(
                        "Версия   /   " + stat(stats),
                        "оригинал/срез разница путь места/границы",
                        pair=True,
                    ),
                ),
                "изменения",
            ),
            band("Съёмка", twin("Позиции камер", "сбор досъёмка", True), "сбор"),
            band(
                "Графы",
                bp.Horizontal(
                    world(
                        "Пары измерений  ·  до отбора"
                        if metric
                        else "Порядок съёмки  ·  диагностика",
                        "оригинал/срез граф/позы",
                        True,
                        True,
                    ),
                    world(
                        "Камеры  ·  общие треки",
                        "карта/срез граф/видимость",
                        True,
                        True,
                    ),
                ),
                "графы",
            ),
            band(
                "Точки",
                bp.Horizontal(
                    world(
                        "Ориентиры PnP  ·  один экземпляр на трек",
                        "карта/срез ориентиры",
                        True,
                        True,
                    ),
                    world("Поверхность TSDF  ·  вершины", "плотность", True, True),
                ),
                "точки",
            ),
            twin("Срез", "", True),
            bp.Horizontal(
                world("Исходная геометрия  ·  отключите верх", "оригинал", True, True),
                world(
                    "Восстановленная геометрия  ·  отключите верх", "карта", True, True
                ),
                name="Объём",
            ),
        ]
    )
    return bp.Blueprint(
        bp.Tabs(*views, active_tab=tab),
        bp.TimePanel(
            expanded=False,
            timeline="кадр",
            fps=8,
            play_state="Playing" if full else "Paused",
        ),
        bp.SelectionPanel(expanded=False),
        bp.BlueprintPanel(expanded=True),
        auto_layout=False,
        auto_views=False,
    )


def legends():
    strip(
        "опора",
        list(zip(PALETTE, REASONS, strict=True))
        + [(BLUE, "правка +"), (RED, "правка −")],
    )
    strip(
        "проезд",
        [
            (BLUE, "контрольный проезд"),
            (MINT, "выдача"),
            (GOLD, "гипотеза"),
            (RED, "ошибка более 0,5 м"),
        ],
    )
    strip(
        "места",
        [
            (WHITE, "граница места"),
            (GOLD, "контакт"),
            (BLUE, "соседство"),
            (MINT, "маршрут"),
        ],
    )
    strip(
        "путь",
        [
            (MINT, "путь по клеткам"),
            (WHITE, "граница места"),
            (BLUE, "ребро смежности"),
            (RED, "нарушение в контроле"),
        ],
    )
    strip(
        "изменения",
        [
            (PALETTE[0], "проход в базе"),
            (BLUE, "добавлено"),
            (RED, "исключено"),
            (WHITE, "новые границы"),
            (MINT, "путь"),
        ],
    )
    strip(
        "сбор",
        [
            (WHITE, "оценка камеры"),
            (BLUE, "ход обследования"),
            (GOLD, "оптическая ось"),
            (PURPLE, "досъёмка Field вне индекса"),
        ],
    )
    strip(
        "графы",
        [
            (BLUE, "соседние кадры"),
            (GOLD, "дальние пары"),
            (PURPLE, "сильнейшая совместная видимость"),
            (WHITE, "камеры"),
        ],
    )
    strip(
        "точки",
        [
            (GOLD, "трек RootSIFT"),
            (GREY, "TSDF используется для поверхности и опоры"),
            (MINT, "выдача строится по левому RGB"),
        ],
    )
