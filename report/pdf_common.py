"""Shared layout helpers for the two PDFs (reportlab)."""
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
for name, props in {"Body": {}, "Body-Bold": {"weight": "bold"}, "Body-Italic": {"style": "italic"}}.items():
    pdfmetrics.registerFont(TTFont(name, font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Serif", **props))))
pdfmetrics.registerFont(TTFont("Mono", font_manager.findfont("DejaVu Sans Mono")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                              boldItalic="Body-Bold")
INK, RULE = colors.HexColor("#1f1f1f"), colors.HexColor("#b9c4d2")
WIDTH = A4[0] - 4 * cm

BASE = ParagraphStyle("base", fontName="Body", fontSize=9, leading=12.6, textColor=INK, spaceAfter=5)
TITLE = ParagraphStyle("title", parent=BASE, fontName="Body-Bold", fontSize=15, leading=19, spaceAfter=3)
H1 = ParagraphStyle("h1", parent=BASE, fontName="Body-Bold", fontSize=11, leading=14, spaceBefore=7,
                    spaceAfter=4, keepWithNext=1)
CAPTION = ParagraphStyle("caption", parent=BASE, fontSize=7.8, leading=10, alignment=TA_CENTER, spaceAfter=7)
CELL = ParagraphStyle("cell", parent=BASE, fontSize=7.8, leading=10, spaceAfter=0)
CODE = ParagraphStyle("code", fontName="Mono", fontSize=7, leading=8.8, textColor=INK,
                      backColor=colors.HexColor("#f4f6f9"), borderPadding=5, spaceBefore=5, spaceAfter=10)


def p(text, style=BASE):
    return Paragraph(text, style)


def h(text):
    return Paragraph(text, H1)


def bullets(items):
    style = ParagraphStyle("li", parent=BASE, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
    return [Paragraph(i, style, bulletText="•") for i in items] + [Spacer(1, 3)]


def code(text):
    return Preformatted(text, CODE)


def table(rows, widths=None, caption=None):
    data = [[Paragraph(f"<b>{c}</b>" if i == 0 else str(c), CELL) for c in row]
            for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * WIDTH for w in widths] if widths else None, repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf2f8")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return KeepTogether([t, Spacer(1, 3), p(caption, CAPTION)] if caption else [t, Spacer(1, 7)])


def figure(name, caption, width=1.0):
    w, hgt = PILImage.open(FIG / name).size
    return KeepTogether([Image(str(FIG / name), WIDTH * width, WIDTH * width * hgt / w),
                         Spacer(1, 2), p(caption, CAPTION)])


def equation(tex, size=10):
    """Render a formula with matplotlib mathtext and centre it."""
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${tex}$", fontsize=size, math_fontfamily="dejavuserif", color="#1f1f1f")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    buf.seek(0)
    w, hgt = PILImage.open(buf).size
    buf.seek(0)
    img = Image(buf, w * 72 / 300, hgt * 72 / 300)
    img.hAlign = "CENTER"
    return KeepTogether([img, Spacer(1, 5)])


def header(title, subtitle, name, sid):
    blank = "_" * 26
    return [p(title, TITLE), p(subtitle),
            p(f"<b>Name:</b> {name or blank} &nbsp;&nbsp;&nbsp; <b>Student ID:</b> {sid or blank}"),
            Spacer(1, 4)]


def build(path, story, footer):
    def draw(canvas, doc):
        canvas.setFont("Body", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(2 * cm, 1.1 * cm, footer)
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.7 * cm, bottomMargin=1.9 * cm, title=footer)
    doc.build(story, onFirstPage=draw, onLaterPages=draw)
    print(path.name, doc.page, "pages")
