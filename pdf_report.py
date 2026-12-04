"""Build the DentAI report PDF (ReportLab, works fully offline)."""
import io
import re
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

BRAND = colors.HexColor("#1769e0")
INK = colors.HexColor("#10233f")
MUTED = colors.HexColor("#62728a")
LINE = colors.HexColor("#dce5f0")
SOFT = colors.HexColor("#f5f8fc")

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN

_base = getSampleStyleSheet()
TITLE = ParagraphStyle("t", parent=_base["Title"], fontName="Helvetica-Bold", fontSize=20,
                       textColor=INK, alignment=0, spaceAfter=2)
META = ParagraphStyle("m", parent=_base["Normal"], fontSize=9.5, textColor=MUTED, leading=13)
H1 = ParagraphStyle("h1", parent=_base["Heading2"], fontName="Helvetica-Bold", fontSize=14,
                    textColor=INK, spaceBefore=12, spaceAfter=5, keepWithNext=1)
H2 = ParagraphStyle("h2", parent=_base["Heading3"], fontName="Helvetica-Bold", fontSize=11.5,
                    textColor=BRAND, spaceBefore=8, spaceAfter=4, keepWithNext=1)
BODY = ParagraphStyle("b", parent=_base["Normal"], fontSize=10, leading=14, textColor=INK,
                      spaceAfter=5)
BULLET = ParagraphStyle("bl", parent=BODY, leftIndent=12, bulletIndent=2)
CELL = ParagraphStyle("c", parent=_base["Normal"], fontSize=8.5, leading=11, textColor=INK)
CELL_HEAD = ParagraphStyle("ch", parent=CELL, fontName="Helvetica-Bold")
CAPTION = ParagraphStyle("cap", parent=_base["Normal"], fontSize=9, textColor=MUTED,
                         spaceBefore=3, spaceAfter=8)
NOTE = ParagraphStyle("n", parent=BODY, fontSize=9, textColor=colors.HexColor("#8a5a00"),
                      backColor=colors.HexColor("#fff6e0"), borderPadding=6, leading=12)


def _clean(text):
    """Remove characters the built-in PDF fonts cannot draw (emoji), then escape for XML."""
    text = re.sub(r"[\u26a0\ufe0f\u200d]", "", text or "")
    text = re.sub(r"[\U00010000-\U0010ffff]", "", text)
    return escape(text)


def _inline(text):
    """Escape and turn **bold** into <b>bold</b>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", _clean(text))


def _image(path, caption):
    """Scaled copy of an image (smaller PDF) plus a caption, kept together on one page."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((1800, 1800))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        w, h = im.size
    buf.seek(0)
    width = CONTENT_W
    height = width * h / w
    max_h = 95 * mm
    if height > max_h:
        height = max_h
        width = height * w / h
    return KeepTogether([RLImage(buf, width=width, height=height), Paragraph(caption, CAPTION)])


def _table(rows, col_widths):
    data = []
    for i, row in enumerate(rows):
        style = CELL_HEAD if i == 0 else CELL
        data.append([Paragraph(_inline(c), style) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT),
        ("GRID", (0, 0), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _markdown_to_flowables(md):
    """The report is simple markdown: ## / ### headings, paragraphs, '- ' bullets, | tables, ---."""
    out, table_rows = [], []

    def flush_table():
        if not table_rows:
            return
        n = max(len(r) for r in table_rows)
        rows = [r + [""] * (n - len(r)) for r in table_rows]
        if n == 4:      # Tooth | Finding | Confidence | Suggested Action
            widths = [CONTENT_W * f for f in (0.12, 0.26, 0.14, 0.48)]
        else:
            widths = [CONTENT_W / n] * n
        out.append(_table(rows, widths))
        out.append(Spacer(1, 6))
        table_rows.clear()

    for raw in (md or "").splitlines():
        line = raw.strip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):   # |---|---| separator
                continue
            table_rows.append(cells)
            continue
        flush_table()
        if not line:
            continue
        if line.startswith("### "):
            out.append(Paragraph(_inline(line[4:]), H2))
        elif line.startswith("## "):
            out.append(Paragraph(_inline(line[3:]), H1))
        elif line == "---":
            out.append(Spacer(1, 4))
        elif line.startswith("- "):
            out.append(Paragraph(_inline(line[2:]), BULLET, bulletText="\u2022"))
        else:
            out.append(Paragraph(_inline(line), BODY))
    flush_table()
    return out


def _tooth_key(f):
    t = f["tooth_number"] or ""
    return (0, int(t)) if t.isdigit() else (1, 0)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.line(MARGIN, 14 * mm, PAGE_W - MARGIN, 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, 9.5 * mm,
                      "DentAI - AI-assisted result. Must be reviewed by a licensed dentist "
                      "before any clinical decision.")
    canvas.drawRightString(PAGE_W - MARGIN, 9.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(pdf_path, data, doctor_name):
    """data = db.get_analysis(...) result. Writes the PDF to pdf_path."""
    image, findings, report = data["image"], data["findings"], data["report"]
    when = image["uploaded_at"].strftime("%Y-%m-%d %H:%M")

    story = [
        Paragraph("DentAI Report", TITLE),
        Paragraph(
            f"<b>Patient:</b> {_clean(image['patient_name'])} (ID {image['patient_id']}) "
            f"&nbsp;&nbsp; <b>Doctor:</b> {_clean(doctor_name)}<br/>"
            f"<b>Analysis:</b> #{image['image_id']} &nbsp;&nbsp; <b>Date:</b> {when}", META),
        Spacer(1, 8),
        Paragraph("AI-assisted result. This report was generated automatically and may contain "
                  "errors. It must be reviewed by a licensed dentist before any clinical "
                  "decision is made.", NOTE),
        Spacer(1, 10),
        _image(image["original_path"], "Original panoramic X-ray"),
    ]
    if image["annotated_path"]:
        story.append(_image(image["annotated_path"], "Annotated X-ray (AI detections)"))

    story += _markdown_to_flowables(report["report_text"])

    if findings:
        story.append(Paragraph("Detected findings", H1))
        rows = [["Tooth", "Finding", "Confidence"]]
        for f in sorted(findings, key=_tooth_key):
            tooth = "Region" if f["tooth_number"] == "region-level" else (f["tooth_number"] or "-")
            rows.append([tooth, f["finding"], f"{f['confidence_score']:.1f}%"])
        story.append(_table(rows, [CONTENT_W * 0.2, CONTENT_W * 0.5, CONTENT_W * 0.3]))

    doc = SimpleDocTemplate(pdf_path, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=16 * mm, bottomMargin=20 * mm,
                            title=f"DentAI report #{image['image_id']}", author="DentAI")
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
