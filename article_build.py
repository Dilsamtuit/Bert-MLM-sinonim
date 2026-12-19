"""Build the BERT MLM paper from maqola.md and the four supplied figures."""
import re
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
paper = (ROOT / "maqola.md").read_text(encoding="utf-8-sig")
out = ROOT / "Maqola_IMRAD.docx"
d = Document()
d.core_properties.title = paper.splitlines()[0][2:]
d.core_properties.author = ""
d.core_properties.subject = "O‘zbek tilida kontekstual leksik almashtirish"
s = d.sections[0]
s.page_width, s.page_height = Cm(21), Cm(29.7)
s.top_margin = s.bottom_margin = Cm(2.0)
s.left_margin = s.right_margin = Cm(2.25)
s.header_distance = s.footer_distance = Cm(1.0)
blue, teal = "143A55", "126B69"
normal = d.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(11.5)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.09


def put(p, text, size, color=blue, bold=False, font="Calibri"):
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


def rich(p, text, size=11.5):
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
            tag(c._tc.get_or_add_tcPr(), "shd", fill=blue if not i else ("E4F2F1" if i % 2 else "F3F6FA"))
            p = c.paragraphs[0]
            p.paragraph_format.keep_with_next = i < len(rows)-1
            p.alignment = 0 if not j or len(d.tables) == 1 else 1
            p.paragraph_format.line_spacing = 1
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
            put(p, val, 10, "FFFFFF" if not i else "152E42", not i)
    d.add_paragraph().paragraph_format.line_spacing = Pt(2)


put(s.header.paragraphs[0], "O‘ZBEK TILI     /     LEKSIK ALMASHTIRISH                                          BERT MLM", 9, teal, True)
foot = s.footer.paragraphs[0]
foot.alignment = 2
put(foot, "Kontekstga mos sinonim tanlash      •      ", 9, teal)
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
    if line.startswith("#"):
        level = len(line) - len(line.lstrip("#"))
        p.style = "Heading " + str(level)
        fmt.space_before = Pt(4)
        fmt.space_after = Pt(7)
        fmt.line_spacing = 1.04
        put(p, line[level+1:], [0, 20, 15, 13][level], teal if level == 3 else blue, True)
    elif line.startswith("!["):
        desc, path = line[2:-1].split("](")
        p.alignment = 1
        fmt.keep_with_next = True
        fmt.line_spacing = 1
        cm = [10.7, 11.4, 11.7, 16.2][len(d.inline_shapes)]
        pic = p.add_run().add_picture(str(ROOT / path), width=Cm(cm))
        pic._inline.docPr.set("descr", desc)
        p = d.add_paragraph()
        p.alignment = 1
        put(p, desc, 10, teal, True)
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
        rich(p, line, 10.5)
    elif line.startswith("**") and line.endswith("**"):
        fmt.keep_with_next = True
        put(p, line[2:-2], 10.5, teal, True)
    else:
        p.alignment = 3
        fmt.widow_control = True
        rich(p, line)

d.save(out)
check = Document(out)
assert len(check.tables) == 8 and len(check.inline_shapes) == 4
print(out.name, len(check.tables), len(check.inline_shapes), len(check.paragraphs))
