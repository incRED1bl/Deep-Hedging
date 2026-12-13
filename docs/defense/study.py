"""Render docs/report/study.md as an A4 article. Requires ReportLab and Arial.

Usage: python study.py STUDY_MD --fonts FONT_DIRECTORY [--output PDF]
"""

import os
import re
from argparse import ArgumentParser
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Flowable, Paragraph, Table, TableStyle

REPO = "https://github.com/incRED1bl/Deep-Hedging/blob/"
REVISION = "da6bc61f4af3564d419902b17fdea2663b31e88a"
BASE = f"{REPO}{REVISION}/docs/report/"
INK, TEXT, TEAL = "#112E42", "#1B3341", "#006D65"
MUTED, GRID, TINT = "#526976", "#BED0D4", "#EAF3F2"
W, H = A4
MARGIN, TOP, BOTTOM = 48, 62, 59
WIDTH = W - 2 * MARGIN
NBSP = "\u00a0"
LINK = re.compile(r"\[([^\]]+)\]\(((?:[^()\s]|\([^()]*\))+)\)")
BREAKS = (
    "## 2.",
    "В таблице 1",
    "Обозначим через z",
    "## 6.",
    "### Влияние комиссии",
    "## 8.",
)


def register_fonts(directory):
    styles = {"A": "", "AB": " Bold", "AI": " Italic", "ABI": " Bold Italic"}
    for name, suffix in styles.items():
        pdfmetrics.registerFont(TTFont(name, str(directory / f"Arial{suffix}.ttf")))
    pdfmetrics.registerFontFamily("A", normal="A", bold="AB", italic="AI", boldItalic="ABI")


def inline(text):
    """Translate the article's inline Markdown, including DOI suffixes with parentheses."""
    text = escape(text, quote=False)
    text = LINK.sub(
        lambda m: f'<a color="{TEAL}" href="{urljoin(BASE, m[2])}">{m[1]}</a>',
        text,
    )
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(
        r"\[(B\d+(?:, B\d+)*)\]",
        lambda m: (
            "["
            + ("," + NBSP).join(
                f'<a href="#{ref}" color="{TEAL}">{ref}</a>' for ref in m[1].split(", ")
            )
            + "]"
        ),
        text,
    )
    text = re.sub(r"(?<=\S) (?=\[<a href=)", NBSP, text)
    text = re.sub(
        r"\b([ВвКкСсУуИиОоАа]|во|на|по|не|за|из|от|до|со|при|для|или) ", r"\1" + NBSP, text
    )
    text = re.sub(r"(?<=\d) (?=\d{3}\b|б\.п\.|п\.п\.|%)", NBSP, text)
    text = text.replace("S&amp;P 500", "S&amp;P" + NBSP + "500")
    text = text.replace("реальный рынок.", "реальный" + NBSP + "рынок.")
    text = text.replace(" заявку хеджеров.", NBSP + "заявку хеджеров.")
    for formula in ("d = (ln(S/K) + σ²T/2) / (σ√T)", "Δt = 1/252", "σ² + cσ√(8/(πΔt))"):
        text = text.replace(formula, formula.replace(" ", NBSP))
    if any(symbol in text for symbol in ("σ", "L(c)", "−z")):
        text = re.sub(r"(?<![A-Za-z])([SLKTdcσzΦπΔt]+)(?![A-Za-z])", r"<i>\1</i>", text)
    text = text.replace("²", '<super size="7" rise="4">2</super>')
    text = re.sub(r"`([^`]+)`", lambda m: m[1].replace(" ", NBSP), text)
    return text


def para(text, size=10.6, leading=14.45, font="A", color=TEXT, **kwargs):
    style = ParagraphStyle(
        "article",
        fontName=font,
        fontSize=size,
        leading=leading,
        textColor=HexColor(color),
        splitLongWords=False,
        **kwargs,
    )
    return Paragraph(text, style)


def table(block):
    head, align, *rows = [line.strip("|").split("|") for line in block.splitlines()]
    widths = {
        2: (0.22, 0.78) if head[0].strip() == "Гипотеза" else (0.64, 0.36),
        3: (0.60, 0.20, 0.20),
        4: (0.22, 0.26, 0.26, 0.26),
        5: (0.19, 0.18, 0.18, 0.27, 0.18),
        6: (0.23, 0.12, 0.12, 0.13, 0.20, 0.20),
    }[len(head)]
    widths = {
        ("Параметр", 2): (0.26, 0.74),
        ("Гипотеза", 6): (0.19, 0.14, 0.13, 0.16, 0.16, 0.22),
        ("Правило", 5): (0.14, 0.14, 0.23, 0.26, 0.23),
        ("Эффект", 4): (0.20, 0.22, 0.29, 0.29),
    }.get((head[0].strip(), len(head)), widths)
    columns = [width * WIDTH for width in widths]
    cells = []
    for i, row in enumerate([head, *rows]):
        assert len(row) == len(columns)
        cells.append(
            [
                para(
                    inline(cell.strip()),
                    9.7,
                    12.5,
                    "AB" if not i else "A",
                    INK,
                    alignment=2 if align[j].strip().endswith(":") else 0,
                )
                for j, cell in enumerate(row)
            ]
        )
    style = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), HexColor(TINT)),
            ("LINEABOVE", (0, 0), (-1, 0), 0.8, HexColor(TEAL)),
            ("LINEBELOW", (0, 0), (-1, -1), 0.35, HexColor(GRID)),
            ("LINEBELOW", (0, -1), (-1, -1), 0.7, HexColor(TEAL)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ]
    )
    return Table(cells, columns, style=style)


class Comparison(Flowable):
    """Plot the values displayed in Table 3 on two independent, zero-based scales."""

    def __init__(self, source):
        super().__init__()
        self.width = WIDTH
        self.height = 190
        block = next(b for b in source.split("\n\n") if b.startswith("| Комиссия, б.п. | ΔV"))
        self.rows = []
        for line in block.splitlines()[2:]:
            rate, vol, volume, _ = [s.strip() for s in line.strip("|").split("|")]
            self.rows.append((rate, volume, vol))
        if [row[0] for row in self.rows] != ["0", "5", "10", "20", "40"]:
            raise ValueError("Check the commission levels in Table 3")

    def draw(self):
        c = self.canv
        mid, span = WIDTH / 2, WIDTH / 2 - 48
        c.setFillColor(HexColor(TINT))
        c.rect(0, 82, WIDTH, 22, fill=1, stroke=0)
        c.setFillColor(HexColor(INK))
        c.setFont("AB", 10)
        c.drawCentredString(mid, 176, "Комиссия,")
        c.drawCentredString(mid, 163, "б.п.")
        for i, (rate, _, _) in enumerate(self.rows):
            c.setFont("AB" if rate == "10" else "A", 10.1)
            c.drawCentredString(mid, 133.6 - 22 * i, rate)

        for side, title, color, limit, step in (
            (-1, "Изменение оборота, %", TEAL, 20, 5),
            (1, "Изменение волатильности, п.п.", INK, 2.5, 0.5),
        ):
            x0 = mid + side * 36
            c.setFont("AB", 10.5)
            c.setFillColor(HexColor(color))
            c.drawCentredString(x0 + side * span / 2, 170, title)
            c.setFont("A", 8.6)
            c.setFillColor(HexColor(MUTED))
            for n in range(round(limit / step) + 1):
                x = x0 + side * span * n * step / limit
                c.setStrokeColor(HexColor(GRID if n else MUTED))
                c.setLineWidth(0.35 if n else 0.9)
                c.line(x, 38, x, 148)
                tick = f"{side * n * step:g}".replace("-", "−").replace(".", ",")
                c.drawCentredString(x, 26, tick)

            for i, (rate, volume, vol) in enumerate(self.rows):
                label = volume if side < 0 else vol
                value = float(label.rstrip("%").replace("−", "-").replace(",", "."))
                if not 0 <= side * value <= limit:
                    raise ValueError(f"Check axis for {label}")
                y = 137 - 22 * i
                end = x0 + value / limit * span
                c.setFillColor(HexColor(color))
                c.rect(min(x0, end), y - 5, abs(x0 - end), 10, stroke=0, fill=1)
                font = "AB" if rate == "10" else "A"
                length = pdfmetrics.stringWidth(label, font, 9.5)
                x = end - 4 - length if side < 0 else end + 4
                if not 0 <= x <= WIDTH - length:
                    raise ValueError(f"Figure label does not fit: {label}")
                c.setFillColor(HexColor(TINT if rate == "10" else "#FFFFFF"))
                c.rect(x - 1, y - 6, length + 2, 12, stroke=0, fill=1)
                c.setFillColor(HexColor(color))
                c.setFont(font, 9.5)
                c.drawString(x, y - 3.25, label)

        c.setFont("AB", 10.25)
        c.setFillColor(HexColor(INK))
        c.drawString(
            0,
            4,
            "Рисунок 1. Переход от BS к DL при пяти ставках комиссии на 50 сценариях валидации.",
        )


def blocks(markdown):
    """Keep table captions, paragraphs and individual bibliography entries intact."""
    for raw in re.split(r"\n\n+", markdown.strip()):
        if raw.startswith("|"):
            yield table(raw), 7, None
            continue
        text = " ".join(raw.split())
        if text.startswith("# "):
            title = text[2:].replace(" и устойчивость", "<br/>и устойчивость")
            yield para(title, 26, 30, "AB", INK), 0, None
        elif text.startswith("## "):
            yield para(text[3:], 16, 20, "AB", INK), 15, ("heading", text[3:])
        elif text.startswith("### "):
            yield para(inline(text[4:]), 12, 15, "AB", TEAL), 10, ("sub", text[4:])
        elif text.startswith("**Предварительный"):
            yield para(inline(text), 10.5, 14.5, "A", TEAL, leftIndent=12), 14, ("status", "")
        elif text.startswith("Мы изучаем"):
            yield para(inline(text), 11.4, 15.8, "A", INK), 12, None
        elif text.startswith("**Таблица"):
            caption, note = text[2:].split("**", 1)
            yield para(f"<b>{inline(caption)}</b>", 10.25, 13, "A", INK), 10, None
            if note:
                yield para(inline(note.strip()), 9.7, 12.5, "AI", MUTED), 3, None
        elif raw.startswith("- "):
            for item in re.split(r"(?m)^- ", raw)[1:]:
                item = " ".join(item.split())
                if match := re.match(r"\[(B\d+)\] (.*)", item):
                    uri = LINK.search(match[2])[2]
                    yield (
                        para(inline(match[2]), 10.3, 13.9, leftIndent=33),
                        7,
                        ("ref", match[1], uri),
                    )
                else:
                    yield para(inline(item), leftIndent=14), 6, ("bullet", "")
        else:
            body = inline(text)
            if text.startswith("Во всех пяти строках таблицы 3"):
                ref = f'<a color="{TEAL}" href="#figure1">рис.{NBSP}1</a>'
                body = body.replace("выше.", f"выше{NBSP}({ref}).", 1)
            yield para(body), 7, None


def render_page(
    canvas,
    raw,
    page,
    total,
    source,
    *,
    header="Предварительный отчёт",
    footer="Валидация",
    figures=None,
):
    content = []
    for block in re.split(r"\n\n+", raw.strip()):
        if figures is not None and block.startswith("!["):
            name = LINK.fullmatch(block[1:])[2]
            content.append((figures[name], 10, ("figure", name)))
        else:
            content.extend(blocks(block))
    if raw.startswith("### Влияние комиссии"):
        content.insert(0, (Comparison(source), 0, ("figure", "figure1")))
    heights = [flow.wrap(WIDTH, H)[1] for flow, _, _ in content]
    gap = sum(before for _, before, _ in content[1:])
    scale = min(1.42, (H - TOP - BOTTOM - sum(heights)) / gap)
    print(f"Page {page}: {sum(heights):.0f}pt of text, gap scale {scale:.2f}")
    if scale < 0.52:
        raise ValueError(f"Too much content on page {page}")
    canvas.setFillColor(HexColor(TEAL))
    canvas.setFont("AB", 9)
    canvas.drawString(MARGIN, H - 37, "Deep Hedging and Market Stability")
    canvas.setFillColor(HexColor(MUTED))
    canvas.setFont("A", 9)
    canvas.drawRightString(W - MARGIN, H - 37, header)
    canvas.setStrokeColor(HexColor(GRID))
    canvas.setLineWidth(0.55)
    for y in (H - 46, 41):
        canvas.line(MARGIN, y, W - MARGIN, y)
    canvas.drawString(MARGIN, 25, footer)
    canvas.drawRightString(W - MARGIN, 25, f"{page}   /   {total}")
    y = H - TOP
    for i, ((flow, before, tag), height) in enumerate(zip(content, heights, strict=True)):
        if i:
            y -= before * scale
        if tag:
            kind, label, *extra = tag
            canvas.setFillColor(HexColor(TEAL))
            if kind in {"heading", "sub", "ref"}:
                canvas.bookmarkPage(label, fit="FitH", top=y + 10)
                if kind != "ref":
                    canvas.addOutlineEntry(label, label, level=int(kind == "sub"))
                else:
                    canvas.setFont("AB", 9.5)
                    canvas.drawString(MARGIN, y - 10, f"[{label}]")
                    canvas.linkURL(extra[0], (MARGIN, y - 13, MARGIN + 27, y), thickness=0)
            elif kind == "bullet":
                canvas.circle(MARGIN + 4, y - 7, 1.65, stroke=0, fill=1)
            elif kind == "figure":
                canvas.bookmarkPage(label, fit="FitH", top=y + 10)
            elif kind == "status":
                canvas.rect(MARGIN, y - height, 2, height, stroke=0, fill=1)
        y -= height
        flow.drawOn(canvas, MARGIN, y)
    canvas.showPage()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--fonts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".pdf"))
    args = parser.parse_args()
    register_fonts(args.fonts)
    text = args.source.read_text(encoding="utf-8")
    pages = re.split(r"\n\n(?=" + "|".join(map(re.escape, BREAKS)) + ")", text)
    if len(pages) != len(BREAKS) + 1:
        parser.error("Expected the section layout of study.md from " + REVISION)
    data = BytesIO()
    # Preserve the validation edition timestamp across clones with different file mtimes.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1797110520")
    canvas = Canvas(data, pagesize=A4, lang="ru-RU")
    canvas.setTitle(text.splitlines()[0].removeprefix("# "))
    canvas.setAuthor("")
    canvas.setCreator("ReportLab")
    canvas.setSubject("Предварительный отчёт по результатам валидации")
    for i, raw in enumerate(pages, start=1):
        render_page(canvas, raw, i, len(pages), text)
    canvas.save()
    args.output.write_bytes(data.getvalue())


if __name__ == "__main__":
    main()
