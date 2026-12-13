"""Rebuild the rehearsal PDF with ReportLab and a directory of Arial TTFs.

Usage: python slides.py FONT_DIRECTORY [OUTPUT_PDF]
The directory must include Arial.ttf, Arial Bold.ttf and Arial Italic.ttf.
Values refer to the validation run. This file does not read any private inputs.
"""

from argparse import ArgumentParser
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

INK = "#112E42"
TEAL = "#006D65"
TEXT = "#294557"
MUTED = "#536A79"
GRID = "#C7D6DA"
WHITE = "#FFFFFF"
MINT = "#8CE0CB"
W, H, M = 960, 540, 52
REPO = "https://github.com/incRED1bl/Deep-Hedging/"
DOCS = "blob/4c111dc6c82f151e6448c1c9bb7307bcde2d7855/docs/"
PROTOCOL = DOCS + "protocol.md"
VALIDATION = "issues/16#issuecomment-7649390128"


def line(x1, y1, x2, y2, color=GRID, width=0.8):
    canvas.setStrokeColor(HexColor(color))
    canvas.setLineWidth(width)
    canvas.line(x1, H - y1, x2, H - y2)


def text(x, y, value, size=19, color=TEXT, font="body", *, align="left", limit=None):
    """Place one baseline measured from the top and check available width."""
    length = pdfmetrics.stringWidth(value, font, size)
    left = x - {"left": 0, "right": 1, "center": 0.5}[align] * length
    if left < 0 or left + length > W or (limit is not None and length > limit + 0.1):
        raise ValueError(f"{value!r} width {length:.1f}, available {limit}")
    canvas.setFont(font, size)
    canvas.setFillColor(HexColor(color))
    canvas.drawString(left, H - y, value)
    return length


def para(x, y, rows, *, size=19, spacing=26, color=TEXT, limit=None):
    for i, row in enumerate(rows):
        text(x, y + i * spacing, row, size, color, limit=limit)


def title(headline, subtitle):
    assert not headline.endswith(".") and not subtitle.endswith(".")
    text(M, 67, headline, 32, INK, "bold", limit=W - 2 * M)
    text(M, 108, subtitle, 20, TEXT, limit=W - 2 * M)


def done(page, source, href):
    n = text(M, 510, source, 11, MUTED, "italic", limit=790)
    canvas.linkURL(REPO + href, (M, 26, M + n, 43), relative=0, thickness=0)
    text(W - M, 510, str(page), 13, MUTED, "bold", align="right")
    canvas.showPage()


def panel(x, w, value):
    text(x, 175, value, 19, INK, "bold", limit=w)
    line(x, 188, x + w, 188, INK, 1.1)


def cover():
    canvas.setFillColor(HexColor(INK))
    canvas.rect(0, 0, W, H, fill=1, stroke=0)
    text(M, 71, "Deep Hedging and Market Stability", 19, MINT, "bold")
    text(M, 205, "Как нейросетевое хеджирование", 48, WHITE, "bold", limit=W - 2 * M)
    text(M, 266, "влияет на устойчивость рынка?", 48, WHITE, "bold", limit=W - 2 * M)
    text(M, 327, "Сравнение четырёх стратегий на агентном рынке", 25, "#D8E9E9")
    text(M, 376, "Промежуточные результаты валидации", 18, MINT, "bold")
    text(
        M,
        453,
        "50 сценариев × 4 стратегии × 5 ставок комиссии = 1 000 запусков",
        18,
        WHITE,
        limit=W - 2 * M,
    )
    text(M, 488, "12 декабря 2026 года", 17, "#D8E9E9", "italic")
    canvas.showPage()


def market():
    title(
        "Заявки хеджеров влияют на рыночную цену",
        "В каждом запуске все продавцы опционов используют одну и ту же стратегию",
    )
    panel(M, 372, "Участники рынка")
    text(M, 244, "40", 38, TEAL, "bold")
    text(122, 243, "хеджеров", 22, INK, "bold")
    para(
        M,
        282,
        ["Они продают колл-опционы на одну акцию", "со сроком 20 торговых дней."],
        size=18,
        limit=372,
    )
    text(M, 372, "160", 38, TEAL, "bold")
    text(140, 371, "других трейдеров", 22, INK, "bold")
    para(
        M, 410, ["60 фундаментальных, 50 трендовых", "и 50 шумовых трейдеров."], size=18, limit=372
    )
    panel(478, 430, "Ежедневный аукцион")
    para(
        478,
        230,
        ["Хеджеры сравнивают целевую позицию", "с фактической и подают заявки."],
        limit=430,
    )
    para(
        478,
        308,
        ["Аукцион выбирает единую цену, при которой", "можно исполнить наибольший объём заявок."],
        limit=430,
    )
    para(
        478,
        386,
        [
            "Только сделки меняют позицию. Комиссию",
            "платят обе стороны. Неисполненный остаток",
            "заявки истекает в конце дня.",
        ],
        limit=430,
    )
    done(
        2,
        "Deep Hedging. Агентный рынок и исполнение заявок. В каждом запуске 500 "
        "дней разогрева и 2 000 дней наблюдения.",
        DOCS + "report/market-simulator.md",
    )


def calibration():
    title(
        "Симулятор завышает волатильность рынка",
        "Для калибровки мы взяли дневные цены закрытия S&P 500 за 2017–2022 годы",
    )
    panel(M, 495, "Отложенная проверка за 2023–2025 годы")
    x1, x2 = 429, 546
    for x, label in [(x1, "Модель"), (x2, "S&P 500")]:
        text(x, 222, label, 17, MUTED, "bold", align="right")
    for i, (metric, sim, sp) in enumerate(
        [
            ("Годовая волатильность", "47,42%", "15,02%"),
            ("5-й процентиль доходности", "−4,93%", "−1,46%"),
            ("95-й процентиль доходности", "+4,93%", "+1,44%"),
        ]
    ):
        y = 271 + 64 * i
        line(M, y - 31, 547, y - 31)
        text(M, y, metric, 17.5, INK, limit=275)
        for x, val in [(x1, sim), (x2, sp)]:
            text(x, y, val, 20, TEAL if not i else TEXT, "bold" if not i else "body", align="right")
    text(M, 454, "Процентили относятся к дневным логарифмическим доходностям.", 14, MUTED)
    panel(594, 314, "Границы сравнения")
    para(
        594,
        235,
        ["Из девяти вариантов мы выбрали", "один набор параметров для всех", "четырёх стратегий."],
        limit=314,
    )
    para(
        594,
        354,
        [
            "Колебания цен в модели сильнее.",
            "Оценки эффекта относятся только",
            "к этому агентному рынку.",
        ],
        limit=314,
    )
    done(
        3,
        "Deep Hedging. Рыночные данные и калибровка. Цены закрытия S&P 500 за "
        "2017–2025 годы из базы FRED SP500.",
        DOCS + "report/data-and-calibration.md",
    )


def training():
    title(
        "Мы выбрали сеть по риску убытков хеджера",
        "При обучении и отборе заявки хеджера не меняли заданную траекторию цены",
    )
    panel(M, 360, "Четыре стратегии")
    for i, (name, details) in enumerate(
        [
            ("Black–Scholes (BS)", "Хедж по дельте опциона"),
            ("Leland", "Оценка волатильности с учётом комиссии"),
            ("Зона бездействия", "Внутри полосы позиция не меняется"),
            ("Нейросеть (DL)", "Сеть учитывает позицию и комиссию"),
        ]
    ):
        y = 223 + 66 * i
        text(M, y, name, 18, TEAL if i == 3 else INK, "bold")
        text(M, y + 25, details, 17, TEXT, limit=360)
    panel(456, 452, "Обучение и выбор модели")
    para(
        456,
        226,
        [
            "Для обучения мы взяли 10 000 траекторий.",
            "На 50 других сравнили 80 наборов весов",
            "четырёх сетей при пяти ставках комиссии.",
        ],
        size=18,
        limit=452,
    )
    para(
        456,
        323,
        ["Чем больше убыток, тем сильнее его вклад", "в энтропический риск. Мы выбрали минимум."],
        size=18,
        limit=452,
    )
    text(456, 398, "Два скрытых слоя по 64 нейрона", 22, TEAL, "bold")
    para(
        456,
        431,
        ["Шаг обучения 0,001, эпоха 100.", "Средний риск по пяти ставкам составил 0,003998."],
        size=18,
        limit=452,
    )
    done(
        4,
        "Deep Hedging. Нейросетевое хеджирование, результаты обучения и отбора. "
        "Все стратегии используют одни и те же траектории при отборе.",
        DOCS + "report/deep-hedging.md",
    )


def execution(
    subtitle="Контрольный сценарий 30000, хеджер № 160, нейросеть и комиссия 10 базисных пунктов",
):
    title(
        "Почему позиция остаётся прежней после заявки?",
        subtitle,
    )
    panel(M, 490, "Позиция в акциях на закрытии каждого дня")
    left, right, base, height = 97, 524, 383, 160
    # Hedger 160, closes 500–520 in validation-30000-dl-10bps. One lot is 0.01 share.
    lots = [92, 92, 22, 22, 22, 22, 22, 22, 29, 34, 41, 48, 48, 48, 52, 58, 78, 85, 87, 87, 87]
    for v in [0, 25, 50, 75, 100]:
        y = base - v * height / 100
        line(left, y, right, y)
        text(left - 10, y + 5, f"{v / 100:.2f}".replace(".", ","), 14, MUTED, align="right")
    for i, curr in enumerate(lots):
        x = left + i * (right - left) / 20
        y = base - curr * height / 100
        if i:
            prev_y = base - lots[i - 1] * height / 100
            line(x - (right - left) / 20, prev_y, x, prev_y, TEAL, 2.5)
            line(x, prev_y, x, y, TEAL, 2.5)
        canvas.setFillColor(HexColor(TEAL))
        canvas.circle(x, H - y, 3.2, stroke=0, fill=1)
        if i % 2 == 0:
            text(x, 408, str(i + 500), 14, MUTED, align="center")
    text((left + right) / 2, 443, "Торговый день", 16, TEXT, align="center")
    panel(588, 320, "Заявки и сделки")
    for i, (label, note) in enumerate(
        [
            (
                "День 501",
                ["Заявка на продажу 0,61 акции", "не исполнилась. Осталось 0,92."],
            ),
            (
                "День 502",
                ["Хеджер продаёт 0,70 акции по $94,56.", "Позиция снижается до 0,22 акции."],
            ),
            (
                "Дни 503–508",
                [
                    "Пять заявок на покупку остаются",
                    "без исполнения. На 508-й день",
                    "хеджер покупает 0,07 акции.",
                ],
            ),
        ]
    ):
        y = 220 + 85 * i
        text(588, y, label, 18, TEAL, "bold")
        para(588, y + 24, note, size=17, spacing=22, limit=320)
    done(
        5,
        "Deep Hedging. Журнал контрольного прогона от 7 декабря 2026 года, "
        "закрытия 500–520. Один лот равен 0,01 акции.",
        "issues/16#issuecomment-7483586203",
    )


def transfer():
    title(
        "На валидации оборот ниже, а волатильность выше",
        "Сравниваем нейросеть с Black–Scholes при комиссии 10 б.п. с каждой стороны",
    )
    panel(M, 478, "Ошибка хеджирования (RMSE), % номинала")
    for i, (label, rmse) in enumerate(
        [
            ("Black–Scholes", 13.66),
            ("Leland", 13.46),
            ("Зона бездействия", 4.07),
            ("Нейросеть", 4.95),
        ]
    ):
        y = 232 + 54 * i
        left = 218
        length = rmse / 15 * 261
        color = TEAL if i == 3 else "#50748A"
        font = "bold" if i == 3 else "body"
        text(M, y, label, 17, TEAL if i == 3 else INK, font, limit=160)
        canvas.setFillColor(HexColor(color))
        canvas.rect(left, H - y - 4, length, 21, stroke=0, fill=1)
        text(left + length + 8, y, f"{rmse:.2f}%".replace(".", ","), 17, INK, font)
    text(M, 456, "В расчёт RMSE входят только завершённые контракты.", 16, MUTED)
    panel(577, 331, "Нейросеть относительно BS")
    text(577, 250, "−12,23%", 40, TEAL, "bold")
    para(
        577,
        283,
        ["Изменение среднего дневного", "оборота всего рынка"],
        size=18,
        spacing=23,
        limit=331,
    )
    text(577, 373, "+1,85 п.п.", 40, INK, "bold")
    para(
        577, 406, ["Разница годовой реализованной", "волатильности"], size=18, spacing=23, limit=331
    )
    done(
        6,
        "Deep Hedging. Независимое воспроизведение валидации от 12 декабря 2026 "
        "года. По 50 общих сценариев для каждой стратегии и комиссии.",
        VALIDATION,
    )


def tests():
    title(
        "Проверка трёх гипотез на новых данных",
        "После фиксации модели сравним стратегии на 50 новых наборах внешних шоков",
    )
    panel(M, 493, "Гипотезы о переходе с BS на нейросеть")
    for i, note in enumerate(
        [
            ["При комиссии 10 б.п. средняя реализованная", "волатильность рынка снизится."],
            ["При той же комиссии средний дневной объём", "торгов акциями уменьшится."],
            [
                "При росте комиссии средний наклон разности",
                "волатильностей DL и BS будет отрицательным.",
            ],
        ]
    ):
        y = 232 + 86 * i
        text(M, y, "H" + str(i + 1), 22, TEAL, "bold")
        para(M + 51, y, note, size=19, limit=444)
    panel(588, 320, "Порядок проверки")
    para(
        588,
        231,
        [
            "Для каждого сценария сравним",
            "четыре стратегии при комиссиях",
            "0, 5, 10, 20 и 40 б.п.",
        ],
        size=18,
        spacing=24,
        limit=320,
    )
    para(
        588,
        329,
        [
            "Проверим две парные разности",
            "и средний наклон по пяти ставкам.",
            "Применим односторонние t-тесты",
            "и поправку Холма при уровне",
            "значимости 5%.",
        ],
        size=18,
        spacing=24,
        limit=320,
    )
    done(
        7,
        "Протокол v1.0, §§ 5–6. Для каждого эффекта построим два 95%-х доверительных "
        "интервала — по Стьюденту и по бутстрепу целых сценариев.",
        PROTOCOL,
    )


def conclusion():
    title(
        "Ошибка хеджирования и волатильность рынка",
        "Промежуточный вывод для агентного рынка при комиссии 10 базисных пунктов",
    )
    panel(M, 397, "Что видно на валидации")
    para(
        M,
        236,
        [
            "У нейросети ошибка хеджирования",
            "меньше, чем у Black–Scholes и Leland.",
            "Лучший результат по этой метрике",
            "показала стратегия с зоной бездействия.",
        ],
        size=19,
        limit=397,
    )
    para(
        M,
        384,
        [
            "При переходе с BS на нейросеть",
            "участники рынка торговали меньше,",
            "но цены колебались сильнее.",
        ],
        size=19,
        limit=397,
    )
    panel(506, 402, "Что предстоит проверить")
    para(
        506,
        236,
        [
            "Независимый повтор охватил все 1 000",
            "запусков валидации. Для итогового теста",
            "нужно проверить исходный архив",
            "и зафиксировать веса модели.",
        ],
        size=19,
        limit=402,
    )
    para(
        506,
        384,
        [
            "На закрытой выборке мы проверим,",
            "сохраняются ли эффекты, и рассчитаем",
            "для них доверительные интервалы.",
        ],
        size=19,
        limit=402,
    )
    done(
        8,
        "Deep Hedging. Независимый повтор интерактивной валидации от 12 декабря "
        "2026 года и протокол v1.0. Итоговый тест ещё не проводили.",
        VALIDATION,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("font_directory", type=Path)
    parser.add_argument("pdf", type=Path, nargs="?", default=Path(__file__).with_name("slides.pdf"))
    args = parser.parse_args()
    for alias, filename in (("body", "Arial"), ("bold", "Arial Bold"), ("italic", "Arial Italic")):
        pdfmetrics.registerFont(TTFont(alias, str(args.font_directory / (filename + ".ttf"))))
    canvas = Canvas(str(args.pdf), pagesize=(W, H), pageCompression=1, invariant=1)
    canvas.setTitle("Нейросетевое хеджирование и устойчивость рынка. Валидация")
    canvas.setAuthor("")
    canvas.setCreator("ReportLab")
    canvas.setSubject("Промежуточные результаты на 12 декабря 2026 года")
    for page in [cover, market, calibration, training, execution, transfer, tests, conclusion]:
        page()
    canvas.save()
