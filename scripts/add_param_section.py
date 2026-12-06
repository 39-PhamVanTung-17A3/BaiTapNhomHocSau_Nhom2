# -*- coding: utf-8 -*-
"""Them muc 4.6.6 "Cach tinh so tham so" (bang cho cac mo hinh chua co bang tinh) va danh so lai Bang 4.8-4.10.
Sua de truc tiep file: python scripts/add_param_section.py "<file.docx>" """
import re, sys
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

sys.stdout.reconfigure(encoding="utf-8")
F = sys.argv[1]
doc = Document(F)
body = doc.element.body
FONT = "Times New Roman"
assert not any(p.text.startswith("4.6.6.") for p in doc.paragraphs), "file da co muc 4.6.6"


def set_font(r, size=None, bold=None, italic=None):
    r.font.name = FONT
    if size: r.font.size = Pt(size)
    if bold is not None: r.bold = bold
    if italic is not None: r.italic = italic
    rpr = r._r.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)


def runs(p, text, size=None, italic=None):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part:
            continue
        b = part.startswith("**") and part.endswith("**") and len(part) > 4
        i = not b and part.startswith("*") and part.endswith("*") and len(part) > 2
        r = p.add_run(part[2:-2] if b else part[1:-1] if i else part)
        set_font(r, size, bold=True if b else None, italic=True if i else italic)
    return p


def replace_span(p, start, end, new):
    pos, first = 0, True
    for r in p.runs:
        t = r.text; a, b = pos, pos + len(t); pos = b
        if b <= start or a >= end:
            continue
        s, e = max(start, a) - a, min(end, b) - a
        r.text = t[:s] + (new if first else "") + t[e:]
        first = False
    assert not first


# ---------------------------------------------------------------- 1. danh so lai Bang 4.8-4.10 -> 4.9-4.11
MAP = {8: 9, 9: 10, 10: 11}
pat = re.compile(r"Bảng 4\.(\d+)")
sub = lambda m: f"Bảng 4.{MAP.get(int(m[1]), int(m[1]))}"
paras = list(doc.paragraphs) + [p for t in doc.tables for r in t.rows for c in r.cells for p in c.paragraphs]
for p in paras:
    if p.style.name.lower().startswith("toc"):
        continue
    for m in reversed(list(pat.finditer(p.text))):
        new = sub(m)
        if new != m[0]:
            replace_span(p, m.start(), m.end(), new)
for it in body.iter(qn("w:instrText")):
    if it.text and pat.search(it.text):
        it.text = pat.sub(sub, it.text)

# ---------------------------------------------------------------- 2. tham chieu o muc 4.1
p41 = next(p for p in doc.paragraphs if "Bảng 4.1 liệt kê các mô hình và số tham số với T = 500." in p.text)
k = p41.text.index("Bảng 4.1 liệt kê các mô hình và số tham số với T = 500.") + len("Bảng 4.1 liệt kê các mô hình và số tham số với T = 500.")
replace_span(p41, k - 1, k, ". Cách tính chi tiết được trình bày ở mục 4.6.")


# ---------------------------------------------------------------- 3. muc 4.6.6
def new_p(text):
    p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Cm(1); return runs(p, text)


def caption(label, text):
    p = doc.add_paragraph(style="Caption")
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"{label}. "); r.bold = True
    p.add_run(text)
    def run(child):
        r = OxmlElement("w:r"); r.append(child); p._p.append(r)
    def char(kind):
        c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), kind); run(c)
    char("begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = f' TC "{label}. {text}" \\f b \\l 1 '; run(i)
    char("end")


def shade(cell, fill):
    s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(s)


GROUPS = [
    ("CNN-CI", [
        ("Conv1d thứ nhất (1 kênh vào, dùng chung cho 28 kênh)", "1 × 71 × 5 + 71", "426"),
        ("BatchNorm thứ nhất", "2 × 71", "142"),
        ("Conv1d thứ hai", "71 × 71 × 5 + 71", "25.276"),
        ("BatchNorm thứ hai", "2 × 71", "142"),
        ("Lớp phân loại (ghép 28 × 71 = 1.988 đặc trưng)", "1.988 × 2 + 2", "3.978"),
    ], "29.964"),
    ("TCN", [
        ("Khối 1: hai Conv1d k = 3", "(28 × 64 × 3 + 64) + (64 × 64 × 3 + 64)", "17.792"),
        ("Khối 1: hai BatchNorm, Conv1d 1 × 1 ở nhánh nối tắt", "2 × 2 × 64 + (28 × 64 + 64)", "2.112"),
        ("Khối 2, 3, 4 (mỗi khối)", "2 × (64 × 64 × 3 + 64) + 2 × 2 × 64", "24.960"),
        ("Lớp phân loại", "64 × 2 + 2", "130"),
    ], "94.914"),
    ("BiLSTM (hidden 64)", [
        ("Tầng 1, mỗi chiều (đầu vào 28)", "4 × 64 × 28 + 4 × 64 × 64 + 2 × 4 × 64", "24.064"),
        ("Tầng 2, mỗi chiều (đầu vào 128)", "4 × 64 × 128 + 4 × 64 × 64 + 2 × 4 × 64", "49.664"),
        ("Lớp phân loại", "128 × 2 + 2", "258"),
    ], "147.714"),
    ("BiLSTM-CI (hidden 66)", [
        ("Tầng 1, mỗi chiều (đầu vào 1)", "4 × 66 × 1 + 4 × 66 × 66 + 2 × 4 × 66", "18.216"),
        ("Tầng 2, mỗi chiều (đầu vào 132)", "4 × 66 × 132 + 4 × 66 × 66 + 2 × 4 × 66", "52.800"),
        ("Lớp phân loại (ghép 28 × 132 = 3.696 đặc trưng)", "3.696 × 2 + 2", "7.394"),
    ], "149.426"),
    ("Transformer bỏ attention", [
        ("Nhúng patch", "28 × 64 × 10 + 64", "17.984"),
        ("LayerNorm", "2 × 64", "128"),
        ("MLP hai lớp", "(64 × 128 + 128) + (128 × 64 + 64)", "16.576"),
        ("Lớp ra", "64 × 2 + 2", "130"),
    ], "34.818"),
    ("Channel-Transformer (T = 500)", [
        ("Chiếu mỗi kênh thành một token", "500 × 64 + 64", "32.064"),
        ("Embedding danh tính kênh", "28 × 64", "1.792"),
        ("Hai tầng encoder (như Bảng 4.7)", "2 × (16.640 + 33.088 + 256)", "99.968"),
        ("Lớp ra (LayerNorm và tuyến tính)", "128 + 64 × 2 + 2", "258"),
    ], "134.082"),
]
# tu kiem tra: tong cac thanh phan (BiLSTM nhan 2 chieu, TCN khoi 2-4 nhan 3)
num = lambda s: int(s.replace(".", ""))
for name, rows, total in GROUPS:
    mult = [2, 2, 1] if "BiLSTM" in name else ([1, 1, 3, 1] if name == "TCN" else [1] * len(rows))
    assert sum(m * num(r[2]) for m, r in zip(mult, rows)) == num(total), name


TOTAL_HOW = {"29.964": "426 + 142 + 25.276 + 142 + 3.978", "94.914": "17.792 + 2.112 + 3 × 24.960 + 130",
             "147.714": "2 × 24.064 + 2 × 49.664 + 258", "149.426": "2 × 18.216 + 2 × 52.800 + 7.394",
             "34.818": "17.984 + 128 + 16.576 + 130", "134.082": "32.064 + 1.792 + 99.968 + 258"}


def build_table():
    caption("Bảng 4.8", "Cách tính số tham số của các mô hình còn lại (T = 500)")
    t = doc.add_table(rows=1, cols=3); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    W = [5.4, 8.2, 2.4]
    for i, h in enumerate(["Thành phần", "Cách tính", "Tham số"]):
        c = t.rows[0].cells[i]; c.text = ""; runs(c.paragraphs[0], f"**{h}**", 12); shade(c, "D9E2F3")
    for name, rows, total in GROUPS:
        g = t.add_row().cells
        merged = g[0].merge(g[2]); merged.text = ""; runs(merged.paragraphs[0], f"**{name}**", 12); shade(merged, "F2F2F2")
        for comp, how, n in rows:
            c = t.add_row().cells
            for j, v in enumerate((comp, how, n)):
                c[j].text = ""; runs(c[j].paragraphs[0], v, 12)
        c = t.add_row().cells
        for j, v in enumerate((f"**Tổng**", TOTAL_HOW[total], f"**{total}**")):
            c[j].text = ""; runs(c[j].paragraphs[0], v, 12)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        cells = row.cells
        for j, c in enumerate(cells):
            c.width = Cm(W[min(j, 2)]); c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for q in c.paragraphs:
                q.paragraph_format.first_line_indent = Cm(0); q.paragraph_format.space_after = Pt(0)
                q.paragraph_format.line_spacing = 1.1
                q.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
    for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), W):
        g.set(qn("w:w"), str(int(Cm(w).twips)))
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


n0 = len(body) - 1
doc.add_heading("4.6.6. Cách tính số tham số", 3)
new_p("Số tham số ở Bảng 4.1 là tổng số trọng số và độ lệch (bias) mà mô hình phải học, được đếm bằng hàm count_params "
      "trong src/utils.py. Bảng 4.6 và Bảng 4.7 đã trình bày FCN và Transformer; bảng dưới đây tính cho các mô hình còn lại "
      "theo các quy ước sau. Lớp Conv1d có (số kênh vào × số bộ lọc × kích thước kernel + số bộ lọc) tham số. BatchNorm và "
      "LayerNorm có 2 tham số cho mỗi kênh. Lớp tuyến tính có (số đầu vào × số đầu ra + số đầu ra) tham số. Mỗi chiều của một "
      "tầng LSTM có 4 cổng; theo cách cài đặt của PyTorch, mỗi cổng có một ma trận cho đầu vào, một ma trận cho trạng thái "
      "ẩn và hai vector bias.")
build_table()
new_p("Bảng cho thấy hai điểm. Thứ nhất, lớp đầu của biến thể kênh độc lập nhỏ hơn nhiều so với biến thể trộn kênh vì chỉ "
      "nhận 1 kênh (426 so với 9.024 tham số ở cặp CNN). Phần chênh lệch được bù bằng cách tăng số bộ lọc lên 71 (CNN-CI) "
      "hoặc kích thước ẩn lên 66 (BiLSTM-CI), và bằng lớp phân loại lớn hơn do ghép đặc trưng của 28 kênh. Nhờ vậy tổng số "
      "tham số của mỗi cặp chỉ chênh dưới 1,2%. Thứ hai, số tham số của hai mô hình Transformer phụ thuộc độ dài chuỗi: mã "
      "hóa vị trí của Transformer có một vector 64 chiều cho mỗi token, còn phép chiếu của Channel-Transformer có kích thước "
      "T × 64. Vì vậy Bảng 4.1 ghi rõ T = 500, và ở Thí nghiệm D số tham số của Transformer thay đổi từ 118.530 (L = 50) đến "
      "124.610 (L = 1000).")
new = list(body)[n0:-1]
h47 = next(p for p in doc.paragraphs if p.style.name == "Heading 2" and p.text.startswith("4.7."))
anchor = h47._p
prev = anchor.getprevious()                      # neu 4.7 bat dau trang moi bang ngat trang, chen truoc ngat trang
if prev is not None and any(b.get(qn("w:type")) == "page" for b in prev.iter(qn("w:br"))) and not "".join(prev.itertext()).strip():
    anchor = prev
for e in new:
    anchor.addprevious(e)
doc.save(F)
print("ok")
