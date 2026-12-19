"""Build the BERT MLM paper from maqola.md and the four supplied figures."""
import re
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
paper = (ROOT / "maqola.md").read_text(encoding="utf-8-sig")
out = ROOT / "Maqola" / "Maqola_TATU.docx"
out.parent.mkdir(exist_ok=True)
d = Document()
d.core_properties.title = paper.splitlines()[2][2:]
d.core_properties.author = ""
d.core_properties.subject = "O‘zbek tilida kontekstual leksik almashtirish"
s = d.sections[0]
s.page_width, s.page_height = Cm(21), Cm(29.7)
s.top_margin = s.bottom_margin = Cm(2.1)
s.left_margin = s.right_margin = Cm(2.9)
s.header_distance = s.footer_distance = Cm(1.0)
blue, teal = "000000", "000000"
normal = d.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(13)
normal.paragraph_format.space_after = Pt(2)
normal.paragraph_format.line_spacing = 1.0


def put(p, text, size, color=blue, bold=False, font="Times New Roman"):
    run = p.add_run(text)
    run.font.name = font
    run.bold = bold
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)


def tag(obj, name, **attrs):
    item = OxmlElement("w:" + name)
    for k, v in attrs.items():
        item.set(qn("w:" + k), v)
    obj.append(item)


def rich(p, text, size=13):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    for j, seg in enumerate(text.split("**")):
        start = 0
        for match in re.finditer(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", seg):
            run = p.add_run(seg[start:match.start()])
            run.font.size, run.bold = Pt(size), bool(j%2)
            link = OxmlElement("w:hyperlink")
            link.set(qn("r:id"), p.part.relate_to(match.group(2), RT.HYPERLINK, is_external=True))
            r = p.add_run(match.group(1))
            r.font.size = Pt(size)
            r.font.color.rgb = RGBColor.from_string(teal)
            r.underline = True
            link.append(r._r)
            p._p.append(link)
            start = match.end()
        run = p.add_run(seg[start:])
        run.font.size, run.bold = Pt(size), bool(j%2)


def render_table(rows):
    tab = d.add_table(rows=0, cols=len(rows[0]))
    tab.autofit = False
    widths = {
        1: [3.3, 6.5, 6.7], 2: [3.2, 3, 2, 3, 2.8, 2.5],
        3: [7.0, 2.1, 3.7, 3.7], 4: [3.6, 2, 2.2, 3.1, 2.5, 3.1],
        5: [8.1, 4.2, 4.2], 6: [6, 2.3, 3.0, 2.4, 2.8],
        7: [6, 2.0, 2.0, 2.0, 4.5], 8: [5, 3.4, 5.3, 2.8]
    }[len(d.tables)]
    tab.style = "Table Grid"
    widths = [w * 15.1 / sum(widths) for w in widths]
    for col, w in zip(tab.columns, widths):
        col.width = Cm(w)
    for i, values in enumerate(rows):
        row = tab.add_row()
        assert len(values) == len(widths)
        props = row._tr.get_or_add_trPr()
        tag(props, "cantSplit")
        if not i:
            tag(props, "tblHeader")
        for j, (c, val) in enumerate(zip(row.cells, values)):
            c.width = Cm(widths[j])
            p = c.paragraphs[0]
            p.paragraph_format.keep_with_next = i == 0
            p.alignment = 0 if not j or len(d.tables) == 1 else 1
            p.paragraph_format.line_spacing = 1
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
            put(p, val, 10, "000000", not i)
    d.add_paragraph().paragraph_format.line_spacing = Pt(2)


head = s.header.paragraphs[0]
head.alignment = 1
put(head, "O‘ZBEK TILIDAGI MATNLARDA SO‘ZLARNI BERT MLM ASOSIDA ALMASHTIRISH", 9, blue, True)
for line, side in [(head, "bottom"), (s.footer.paragraphs[0], "top")]:
    border = OxmlElement("w:pBdr")
    tag(border, side, val="single", sz="5", space="3", color="555555")
    line._p.get_or_add_pPr().append(border)
foot = s.footer.paragraphs[0]
foot.alignment = 2
tag(foot._p, "fldSimple", instr="PAGE")
pending = False
grid = []
for raw in paper.splitlines() + [""]:
    line = raw.strip()
    if line.startswith("|"):
        if not line.startswith("|---"):
            grid.append([v.strip() for v in line.strip("|").split("|")])
        continue
    if grid:
        render_table(grid)
        grid = []
    if not line:
        continue
    if line == "<!-- page -->":
        pending = True
        continue
    p = d.add_paragraph()
    fmt = p.paragraph_format
    if pending:
        fmt.page_break_before = line.startswith("## Foydalanilgan")
        pending = False
    if line.startswith("UDK"):
        put(p, line, 13, blue, True)
    elif line.startswith("#"):
        level = len(line) - len(line.lstrip("#"))
        p.style = "Heading " + str(level)
        fmt.space_before = Pt(4)
        fmt.space_after = Pt(7)
        fmt.line_spacing = 1.04
        p.alignment = 1 if level < 3 else 0
        fmt.first_line_indent = Cm(1.2 if level == 3 else 0)
        put(p, line[level+1:], 13.5, blue, True)
        p.runs[-1].italic = level == 3
        if line.startswith("## FOYDALANILGAN"): fmt.page_break_before = True
        if line.startswith("# "): fmt.keep_with_next = True
    elif line.startswith("!["):
        desc, path = line[2:-1].split("](")
        p.alignment = 1
        fmt.keep_with_next = True
        fmt.line_spacing = 1
        cm = [10.7, 11.4, 11.7, 15.0][len(d.inline_shapes)]
        pic = p.add_run().add_picture(str(ROOT / path), width=Cm(cm))
        pic._inline.docPr.set("descr", desc)
        p = d.add_paragraph()
        p.alignment = 1
        put(p, desc, 11, teal, False)
    elif line.startswith("> "):
        fmt.left_indent = Cm(.4)
        fmt.space_after = Pt(4)
        if re.search(r"\(\d\)$", line):
            p.alignment = 1
            put(p, line[2:], 11, blue, False, "Cambria Math")
        else:
            put(p, line[2:], 11, teal, False, "Times New Roman")
    elif re.match(r"^\[\d+\]", line):
        fmt.left_indent = Cm(.6)
        fmt.first_line_indent = Cm(-.6)
        fmt.line_spacing = 1
        rich(p, line, 11.5)
    elif line.startswith("**") and line.endswith("**"):
        fmt.keep_with_next = True
        p.alignment = 1
        put(p, line[2:-2], 12, teal, True)
    else:
        p.alignment = 3
        fmt.widow_control = True
        fmt.first_line_indent = Cm(1.2)
        rich(p, line)
        if line.startswith("**"):
            for r in p.runs:
                if r.bold: r.italic = True
            fmt.space_after = Pt(10)

d.save(out)
check = Document(out)
assert len(check.tables) == 8 and len(check.inline_shapes) == 4
print(out.name, len(check.tables), len(check.inline_shapes), len(check.paragraphs))
