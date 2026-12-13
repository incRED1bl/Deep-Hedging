"""Render the final eight-slide deck from public #19 tables and the rehearsal methods."""

import csv
from argparse import ArgumentParser
from pathlib import Path

import slides as deck
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from slides import INK, MINT, MUTED, TEAL, WHITE, M, done, line, panel, para, text, title

SOURCE = "blob/17bd87f3057992662aa6cc367c09e9ebf2889230/docs/report/final-results/"
ROOT = Path(__file__).resolve().parents[1] / "report" / "final-results"


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(v, n=2, plus=False):
    return format(v, ("+" if plus else "") + f".{n}f").replace(".", ",").replace("-", "−")


def cover():
    deck.canvas.setFillColor(HexColor(INK))
    deck.canvas.rect(0, 0, deck.W, deck.H, fill=1, stroke=0)
    text(M, 70, "НИУ ВШЭ     /     ФИНАНСОВАЯ МАТЕМАТИКА", 16, MINT, "bold")
    text(M, 194, "Как нейросетевое хеджирование", 48, WHITE, "bold")
    text(M, 255, "влияет на устойчивость рынка?", 48, WHITE, "bold")
    text(M, 316, "50 сценариев × 4 стратегии × 5 ставок комиссии", 25, "#D8E9E9")
    text(M, 372, "Итоговый тест     /     1 000 запусков", 18, MINT, "bold")
    text(M, 450, "Фёдор Громаков, Даниил Парфенов, Тимур Токтамысов, Лев Коробков", 18, WHITE)
    text(M, 491, "13 декабря 2026 года", 16, "#D8E9E9", "italic")
    deck.canvas.showPage()


def transfer(grid):
    title(
        "Оборот упал, волатильность выросла",
        "Итоговый тест при комиссии 10 б.п. с каждой стороны сделки, 50 пар рынков",
    )
    panel(M, 477, "Ошибка хеджирования (RMSE), % номинала")
    for i, (key, label) in enumerate(
        [
            ("bs", "Black–Scholes"),
            ("leland", "Leland"),
            ("band", "Зона бездействия"),
            ("dl", "Нейросеть"),
        ]
    ):
        rmse = 100 * grid[key, 10]["hedging_error_rmse"]
        y = 232 + 54 * i
        color = TEAL if key == "dl" else "#50748A"
        font = "bold" if key == "dl" else "body"
        text(M, y, label, 17, color, font, limit=160)
        length = rmse / 15 * 261
        deck.canvas.setFillColor(HexColor(color))
        deck.canvas.rect(218, deck.H - y - 4, length, 21, stroke=0, fill=1)
        text(226 + length, y, fmt(rmse) + "%", 17, INK, font)
    text(M, 456, "В расчёт RMSE входят только завершённые контракты.", 16, MUTED)
    panel(577, 331, "Нейросеть относительно BS")
    dl, bs = grid["dl", 10], grid["bs", 10]
    v = "annualized_realized_volatility"
    u = "executed_shares_per_day"
    text(577, 250, fmt(100 * (dl[u] / bs[u] - 1)) + "%", 40, TEAL, "bold")
    para(
        577,
        285,
        ["Оборот рынка в акциях за день", f"{fmt(bs[u], 3)}  →  {fmt(dl[u], 3)}"],
        size=18,
        spacing=24,
        limit=331,
    )
    text(577, 373, fmt(100 * (dl[v] - bs[v]), plus=True) + " п.п.", 40, INK, "bold")
    para(
        577,
        408,
        ["Годовая волатильность", f"{fmt(100 * bs[v])}%  →  {fmt(100 * dl[v])}%"],
        size=18,
        spacing=24,
        limit=331,
    )
    done(
        6,
        "Итоговая матрица. Средние по 50 независимым сценариям для каждой стратегии.",
        SOURCE + "means.csv",
    )


def tests(results):
    title(
        "Подтвердилась только H2",
        "Односторонние тесты на снижение, 50 сценариев, поправка Холма при α = 0,05",
    )
    for x, label in [
        (M, "Гипотеза"),
        (375, "Эффект"),
        (535, "95% ДИ"),
        (737, "t"),
        (887, "p Холма"),
    ]:
        text(x, 176, label, 17, MUTED, "bold", align="left" if x == M else "center")
    line(M, 192, 908, 192, INK)
    for i, (row, label, unit) in enumerate(
        zip(
            results,
            ["H1   Волатильность", "H2   Оборот", "H3   Наклон разрыва"],
            ["п.п.", "акций/день", "п.п. на 10 б.п."],
            strict=True,
        )
    ):
        y = 234 + 76 * i
        color = TEAL if row["rejected"] == "true" else INK

        def value(key, r=row):
            return float(r[key]) * (1 if r["hypothesis_id"] == "H2" else 100)

        t = fmt(float(row["statistic"]), 2)
        p = float(row["p_adjusted"])
        adj = "≈1" if p == 1 else ("<0,001" if p < 0.001 else fmt(p, 3))
        text(M, y, label, 19, color, "bold")
        text(M, y + 23, unit, 15, MUTED)
        ci = "[" + fmt(value("t_ci_lower"), 3) + ",  " + fmt(value("t_ci_upper"), 3) + "]"
        for x, s in [(375, fmt(value("estimate"), 3, True)), (535, ci), (737, t), (887, adj)]:
            text(x, y, s, 18, color, "bold" if x != 535 else "body", align="center")
        line(M, y + 36, 908, y + 36)
    text(
        M,
        463,
        "Во всех 50 парах оборот ниже. В 49 парах из 50 волатильность выше.",
        20,
        TEAL,
        "bold",
    )
    done(
        7,
        "DL минус BS при 10 б.п. для H1 и H2. Для H3 усредняем наклоны по пяти ставкам. "
        "Интервалы Стьюдента двусторонние, df = 49.",
        SOURCE + "results.csv",
    )


def conclusion(grid):
    title(
        "Комиссия не меняет знак разрыва",
        "Нейросеть даёт более высокую волатильность, чем Black–Scholes, при всех ставках",
    )
    panel(M, 410, "Разность волатильности, п.п.")
    for i, c in enumerate([0, 5, 10, 20, 40]):
        v = "annualized_realized_volatility"
        gap = 100 * (grid["dl", c][v] - grid["bs", c][v])
        y = 232 + i * 49
        text(120, y, f"{c} б.п.", 17, MUTED, align="right")
        deck.canvas.setFillColor(HexColor(TEAL if c == 10 else "#50748A"))
        deck.canvas.rect(140, deck.H - y - 4, 120 * gap, 20, stroke=0, fill=1)
        text(150 + 120 * gap, y, fmt(gap, 3, True), 17, INK, "bold")
    panel(506, 402, "Что ограничивает вывод")
    para(
        506,
        231,
        [
            "Сеть обучалась снижать риск продавца.",
            "Она не учитывала, как общий поток",
            "заявок изменит цену на аукционе.",
        ],
        size=18,
        limit=402,
    )
    para(
        506,
        342,
        [
            "В модели 40 продавцов меняют правило",
            "одновременно. Волатильность завышена.",
            "Следующий шаг — менять долю хеджеров",
            "и доступный встречный объём.",
        ],
        size=18,
        limit=402,
    )
    done(
        8,
        "Разность DL минус BS, 50 пар на ставку. Описательная чувствительность. "
        "Наклон по сетке статистически незначим.",
        SOURCE + "index.md",
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("font_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for alias, name in (("body", "Arial"), ("bold", "Arial Bold"), ("italic", "Arial Italic")):
        pdfmetrics.registerFont(TTFont(alias, str(args.font_directory / (name + ".ttf"))))
    grid = {
        (r["policy"], int(r["cost_bps"])): {k: float(v) for k, v in r.items() if k != "policy"}
        for r in rows("means.csv")
    }
    deck.canvas = Canvas(str(args.output), pagesize=(deck.W, deck.H), invariant=1, lang="ru-RU")
    deck.canvas.setCreator("ReportLab")
    deck.canvas.setTitle("Нейросетевое хеджирование и устойчивость рынка. Итоговый тест")
    deck.canvas.setAuthor("Фёдор Громаков, Даниил Парфенов, Тимур Токтамысов, Лев Коробков")
    cover()
    deck.market()
    deck.calibration()
    deck.training()
    deck.execution("Пример из валидации. Хеджер № 160, нейросеть, комиссия 10 базисных пунктов")
    transfer(grid)
    tests(rows("results.csv"))
    conclusion(grid)
    deck.canvas.save()


if __name__ == "__main__":
    main()
