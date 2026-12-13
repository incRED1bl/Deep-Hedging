"""Render the final report with the two public figures from the held-out analysis."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import resvg_py
import study as st
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image

REPORT = Path(__file__).resolve().parents[1] / "report"
RESULTS = "f724018a0a2e6e8d435d997fe141ba801ad422da"


def figure(path, fonts):
    contents = resvg_py.svg_to_bytes(
        svg_path=str(path),
        width=2400,
        skip_system_fonts=True,
        font_dirs=[str(fonts)],
        sans_serif_family="Arial",
        font_family="Arial",
    )
    image = Image(BytesIO(contents))
    image.drawWidth = st.WIDTH
    image.drawHeight = st.WIDTH * image.imageHeight / image.imageWidth
    return image


def cover(c, raw):
    title, authors, _ = raw.split("\n\n")
    c.setTitle(title.removeprefix("# "))
    c.setAuthor(authors)
    c.setCreator("ReportLab")
    c.setSubject("Итоговый тест на 50 независимых рынках")

    def label(x, y, msg, size=11, font="A", color=st.INK):
        if c.stringWidth(msg, font, size) > st.W - x - 36:
            raise ValueError(f"Text exceeds cover width: {msg}")
        c.setFillColor(HexColor(color))
        c.setFont(font, size)
        c.drawString(x, y, msg)

    label(48, 778, "НИУ ВШЭ     /     Факультет компьютерных наук", 11, "AB", st.TEAL)
    label(48, 750, "Финансовая математика     •     Экзаменационный проект")
    for i, line in enumerate(
        ["Нейросетевое хеджирование", "опционов и устойчивость", "агентного рынка"]
    ):
        label(48, 615 - i * 40, line, 32, "AB")
    label(48, 475, "Сравнение четырёх стратегий при транзакционных издержках", 15)
    c.setStrokeColor(HexColor(st.TEAL))
    c.setLineWidth(1.2)
    c.line(48, 443, st.W - 48, 443)
    label(48, 412, "ИТОГОВЫЙ ОТЧЁТ", 11, "AB", st.TEAL)
    label(48, 384, "50 рыночных сценариев × 4 стратегии × 5 ставок комиссии", 12)
    label(48, 361, "1 000 запусков после фиксации модели", 11, "A", st.MUTED)
    label(48, 243, "АВТОРЫ", 10, "AB", st.TEAL)
    for j, name in enumerate(authors.split(", ")):
        label(48, 215 - 23 * j, name, 13)
    label(48, 70, "Москва   /   13 декабря 2026 года", 11, "AB")
    label(369, 70, "Репозиторий проекта", 11, "AB", st.TEAL)
    c.linkURL("https://github.com/incRED1bl/Deep-Hedging", (365, 62, 545, 85), thickness=0)
    c.showPage()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("report.pdf"))
    args = parser.parse_args()
    st.register_fonts(args.fonts)
    st.BASE = f"{st.REPO}{RESULTS}/docs/report/"
    text = (REPORT / "final-study.md").read_text(encoding="utf-8")
    pages = text.strip().split("\n\n---\n\n")
    c = Canvas(str(args.output), pagesize=st.A4, lang="ru-RU", invariant=1)
    cover(c, pages[0])
    figures = {
        "final-results/" + name: figure(REPORT / "final-results" / name, args.fonts)
        for name in ("diagnostics.svg", "sensitivity.svg")
    }
    for i, raw in enumerate(pages[1:], 2):
        st.render_page(
            c,
            raw,
            i,
            len(pages),
            text,
            header="Итоговый отчёт",
            footer="Финансовая математика    /    13 декабря 2026",
            figures=figures,
        )
    c.save()


if __name__ == "__main__":
    main()
