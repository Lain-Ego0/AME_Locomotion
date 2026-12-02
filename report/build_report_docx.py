"""Build the Word version of the report from the Markdown source.

The Markdown file (report/实验报告.md) is the single source of truth; this script
renders a formatted DOCX with Chinese typography, tables, figures and code blocks.

Usage:
    python report/build_report_docx.py
"""

import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD_PATH = os.path.join(REPO, "report", "实验报告.md")
OUT_PATH = os.path.join(REPO, "report", "AME_Locomotion_实验报告.docx")

LATIN_FONT = "Times New Roman"
CJK_FONT = "Noto Serif CJK SC"
CODE_FONT = "Consolas"
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)


# --------------------------------------------------------------------------- #
# low level helpers
# --------------------------------------------------------------------------- #
def set_run_font(run, size=None, bold=None, color=None, latin=LATIN_FONT, cjk=CJK_FONT, mono=False):
    if mono:
        latin = cjk = CODE_FONT
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cjk)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def shade(paragraph_or_cell, hex_fill):
    el = paragraph_or_cell._element
    pPr = el.get_or_add_pPr() if hasattr(el, "get_or_add_pPr") else el.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    pPr.append(shd)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)
    set_run_font(run, size=9)


INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def add_inline(paragraph, text, size=10.5, color=None):
    """Render inline **bold**, `code` and [text](link) spans."""
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            run = paragraph.add_run(text[pos : m.start()])
            set_run_font(run, size=size, color=color)
        token = m.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, size=size, bold=True, color=color)
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, size=size - 0.5, mono=True, color=RGBColor(0xA3, 0x15, 0x15))
        else:
            label = re.match(r"\[([^\]]+)\]", token).group(1)
            run = paragraph.add_run(label)
            set_run_font(run, size=size, color=color)
        pos = m.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_run_font(run, size=size, color=color)


def add_body(doc, text, style=None):
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.25
    add_inline(p, text)
    return p


def add_heading(doc, text, level):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level <= 2 else 10)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    size = {1: 15, 2: 13, 3: 11.5}.get(level, 11)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=True, color=ACCENT)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    add_inline(p, text)
    return p


def add_table(doc, rows):
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=len(rows), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for j, cell_text in enumerate(header):
        cell = table.cell(0, j)
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline(p, cell_text, size=9)
        for run in p.runs:
            run.bold = True
        shade(cell, "DCE6F1")
    for i, row in enumerate(body, start=1):
        for j, cell_text in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
            add_inline(p, cell_text, size=8.8)
    return table


def add_code(doc, lines):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.0
    shade(p, "F2F2F2")
    run = p.add_run("\n".join(lines))
    set_run_font(run, size=8.2, mono=True)


def add_image(doc, path, caption=None):
    full = os.path.join(REPO, "report", path)
    if not os.path.exists(full):
        print(f"[WARN] missing image: {full}")
        return
    from PIL import Image

    with Image.open(full) as im:
        w, h = im.size
    width = 6.3 if w / h > 2.2 else 5.6
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(full, width=Inches(width))
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(10)
        run = cp.add_run(caption)
        set_run_font(run, size=8.5, color=RGBColor(0x59, 0x59, 0x59))


# --------------------------------------------------------------------------- #
# markdown parser
# --------------------------------------------------------------------------- #
def parse_blocks(lines):
    """Yield (kind, payload) blocks from the markdown source."""
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].rstrip("\n")
        stripped = line.strip()

        if stripped.startswith("```"):
            block = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                block.append(lines[i].rstrip("\n"))
                i += 1
            i += 1
            yield ("code", block)
            continue

        if stripped.startswith("<!--"):
            i += 1
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            yield ("heading", (len(m.group(1)), m.group(2)))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            rows = []
            header = [c.strip() for c in stripped.strip("|").split("|")]
            rows.append(header)
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            yield ("table", rows)
            continue

        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m:
            yield ("image", (m.group(2), m.group(1)))
            i += 1
            continue

        if stripped.startswith("> "):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            yield ("quote", " ".join(buf))
            continue

        if re.match(r"^[-*]\s+", stripped):
            buf = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                buf.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            yield ("bullets", buf)
            continue

        if re.match(r"^\d+\.\s+", stripped):
            buf = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                buf.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            yield ("numbers", buf)
            continue

        if stripped in ("---", "***"):
            yield ("hr", None)
            i += 1
            continue

        if stripped == "":
            i += 1
            continue

        # paragraph: gather until blank line / special block
        buf = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if nxt == "" or nxt.startswith(("#", "|", "```", ">", "!", "---")) or re.match(r"^[-*]\s+", nxt) or re.match(
                r"^\d+\.\s+", nxt
            ):
                break
            buf.append(nxt)
            i += 1
        yield ("para", " ".join(buf))


def main() -> None:
    with open(MD_PATH, encoding="utf-8") as f:
        lines = f.readlines()

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    for attr in ("left_margin", "right_margin"):
        setattr(section, attr, Cm(2.2))
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = LATIN_FONT
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), CJK_FONT)

    add_page_number_footer(section)

    # ---- title block (first heading is the report title) ----
    title_done = False
    fig_no = 0
    for kind, payload in parse_blocks(lines):
        if kind == "heading" and payload[0] == 1 and not title_done:
            level, text = payload
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(40)
            p.paragraph_format.space_after = Pt(14)
            run = p.add_run(text)
            set_run_font(run, size=24, bold=True, color=ACCENT)
            title_done = True
            continue
        if kind == "heading":
            add_heading(doc, payload[1], payload[0])
        elif kind == "para":
            add_body(doc, payload)
        elif kind == "bullets":
            for b in payload:
                add_bullet(doc, b)
        elif kind == "numbers":
            for k, b in enumerate(payload, start=1):
                p = doc.add_paragraph(style="List Number")
                p.paragraph_format.space_after = Pt(3)
                add_inline(p, b)
        elif kind == "table":
            add_table(doc, payload)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif kind == "image":
            fig_no += 1
            add_image(doc, payload[0], caption=f"图 {fig_no}  {payload[1]}" if payload[1] else None)
        elif kind == "code":
            add_code(doc, payload)
        elif kind == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.space_after = Pt(8)
            add_inline(p, payload, size=9.5, color=RGBColor(0x44, 0x44, 0x44))
        elif kind == "hr":
            pass

    doc.save(OUT_PATH)
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
