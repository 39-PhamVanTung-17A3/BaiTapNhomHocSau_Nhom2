# -*- coding: utf-8 -*-
"""Tao bao cao v4 tu v3: sua loi, cap nhat nhieu loan (checkpoint GPU), them Thi nghiem E (baseline khong hoc sau)
va muc 6.4. Khong train lai. Can chay truoc:
    python scripts/classical_baseline.py
    python scripts/run_perturbations.py ... --extra --out results/perturb_1000hz_v4   (5 mo hinh)
    python scripts/perturb_v4_summary.py
Chay: python scripts/make_report_v4.py   ->  BaoCao_BTL_Chu_de_5_Nhom02_MoRong_v4.docx
Sau do mo Word cap nhat muc luc (scripts/update_fields_word.ps1)."""
import copy, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "BaoCao_BTL_Chu_de_5_Nhom02_MoRong_v3.docx"
DST = ROOT / "BaoCao_BTL_Chu_de_5_Nhom02_MoRong_v4.docx"
VI = ROOT / "results/report_figures/vi"
FONT = "Times New Roman"

doc = Document(SRC)
body = doc.element.body


# =============================================================== tien ich
def vn(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def pp(x, nd=1, sign=True):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−").replace(".", ",")


def pv(p):
    if p < 0.001:
        return "< 0,001"
    return vn(p, 3) if p < 0.1 else vn(p, 2)


def all_paragraphs():
    for p in doc.paragraphs:
        yield p
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                yield from c.paragraphs


def find(prefix, style=None, contains=None):
    for p in doc.paragraphs:
        s = p.text.strip()
        if s.startswith(prefix) and not p.style.name.lower().startswith("toc") \
                and (style is None or p.style.name == style) and (contains is None or contains in s):
            return p
    raise KeyError(prefix)


def find_table(first_cell):
    for t in doc.tables:
        if t.rows[0].cells[0].text.strip().startswith(first_cell):
            return t
    raise KeyError(first_cell)


def table_after_caption(cap_prefix):
    cap = find(cap_prefix, "Caption")
    e = cap._p.getnext()
    while e.tag != qn("w:tbl"):
        e = e.getnext()
    return next(t for t in doc.tables if t._tbl is e)


def replace_span(p, start, end, new):
    """Thay p.text[start:end] bang new, giu dinh dang cua run chua vi tri start."""
    pos, first = 0, True
    for r in p.runs:
        t = r.text; a, b = pos, pos + len(t); pos = b
        if b <= start or a >= end and not (first and a == start == end):
            continue
        s, e = max(start, a) - a, min(end, b) - a
        r.text = t[:s] + (new if first else "") + t[e:]
        first = False
    assert not first, (p.text[:60], start, end)


def replace_text(p, old, new, count=1):
    for _ in range(count):
        k = p.text.find(old)
        assert k >= 0, f"khong thay '{old}' trong: {p.text[:80]}"
        replace_span(p, k, k + len(old), new)


def set_font(run, size=None, bold=None, italic=None):
    run.font.name = FONT
    if size: run.font.size = Pt(size)
    if bold is not None: run.bold = bold
    if italic is not None: run.italic = italic
    rpr = run._r.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)


def runs(p, text, size=None, italic=None):
    """**dam**, *nghieng*"""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part:
            continue
        b = part.startswith("**") and part.endswith("**") and len(part) > 4
        i = not b and part.startswith("*") and part.endswith("*") and len(part) > 2
        r = p.add_run(part[2:-2] if b else part[1:-1] if i else part)
        set_font(r, size, bold=True if b else None, italic=True if i else italic)
    return p


def set_par(p, text, size=None):
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    runs(p, text, size)


def clone_par(src, text, size=None):
    """Tao doan moi cung style/dinh dang doan voi src (chua chen vao dau)."""
    e = copy.deepcopy(src._p)
    for child in list(e):
        if child.tag != qn("w:pPr"):
            e.remove(child)
    p = Paragraph(e, src._parent)
    runs(p, text, size or (src.runs[0].font.size.pt if src.runs and src.runs[0].font.size else None))
    return p


def after(anchor, *items):
    """Chen cac phan tu (Paragraph/Table/element) ngay sau anchor theo thu tu."""
    a = anchor._p if hasattr(anchor, "_p") else anchor._tbl if hasattr(anchor, "_tbl") else anchor
    for it in items:
        e = it._p if hasattr(it, "_p") else it._tbl if hasattr(it, "_tbl") else it
        a.addnext(e); a = e
    return a


def build(fn):
    """Chay fn (dung doc.add_*) roi lay ra cac phan tu vua tao o cuoi body."""
    n = len(body) - 1
    fn()
    return list(body)[n:-1]


def new_p(text, style=None, indent=True, size=None, align=None, after_pt=None):
    p = doc.add_paragraph(style=style)
    if indent and style is None:
        p.paragraph_format.first_line_indent = Cm(1)
    if align is not None:
        p.alignment = align
    if after_pt is not None:
        p.paragraph_format.space_after = Pt(after_pt)
    return runs(p, text, size)


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    return runs(p, text)


def field(p, instr):
    def run(child):
        r = OxmlElement("w:r"); r.append(child); p._p.append(r)
    def char(kind):
        c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), kind); run(c)
    char("begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = instr; run(i)
    char("end")


def caption(label, text):
    p = doc.add_paragraph(style="Caption")
    if label.startswith("Bảng"):
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"{label}. "); r.bold = True
    p.add_run(text)
    field(p, f' TC "{label}. {text}" \\f {"b" if label.startswith("Bảng") else "h"} \\l 1 ')
    return p


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    tcpr.append(s)


def table(header, rows, widths, label=None, title=None, note=None, size=12):
    if label:
        caption(label, title)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; runs(c.paragraphs[0], f"**{h}**", size); shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; runs(cells[i].paragraphs[0], str(v), size)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for i, c in enumerate(row.cells):
            c.width = Cm(widths[i]); c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for q in c.paragraphs:
                q.paragraph_format.first_line_indent = Cm(0); q.paragraph_format.space_after = Pt(0)
                q.paragraph_format.line_spacing = 1.1
                q.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    if note:
        q = doc.add_paragraph(); q.paragraph_format.space_before = Pt(3); runs(q, note, 11, italic=True)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(file, width, label, text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.first_line_indent = Cm(0)
    p.add_run().add_picture(str(VI / file), width=Cm(width))
    caption(label, text)


def box(text):
    t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]; c.width = Cm(16); shade(c, "FFF2CC")
    q = c.paragraphs[0]; q.paragraph_format.first_line_indent = Cm(0); q.paragraph_format.space_after = Pt(0)
    runs(q, text, 12)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def clone_row(t, idx, texts):
    """Chen hang moi (sao chep dinh dang hang idx) ngay sau hang idx."""
    src = t.rows[idx]._tr; e = copy.deepcopy(src); src.addnext(e)
    from docx.table import _Row
    row = _Row(e, t)
    for c, v in zip(row.cells, texts):
        p = c.paragraphs[0]
        for extra in c.paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
        set_par(p, v, p.runs[0].font.size.pt if p.runs and p.runs[0].font.size else None) if p.runs else runs(p, v)
    return row


def set_cell(t, r, c, text):
    p = t.rows[r].cells[c].paragraphs[0]
    size = p.runs[0].font.size.pt if p.runs and p.runs[0].font.size else None
    bold = bool(p.runs and p.runs[0].bold)
    set_par(p, f"**{text}**" if bold else text, size)


# =============================================================== so lieu
BL = json.load(open(ROOT / "results/classical_baseline/summary.json", encoding="utf-8"))
CMP = pd.read_csv(ROOT / "results/classical_baseline/baseline_vs_deep.csv")
GRID = pd.read_csv(ROOT / "results/classical_baseline/grid.csv")
PT = pd.read_csv(ROOT / "results/perturb_1000hz_v4/summary_all.csv")
acc = lambda m, c: PT[(PT.model == m) & (PT.cond == c)].acc.item()
dlt = lambda m, c: PT[(PT.model == m) & (PT.cond == c)].delta_pp.item()
pvl = lambda m, c: PT[(PT.model == m) & (PT.cond == c)].p.item()
star = lambda m, c: "*" if pvl(m, c) < 0.05 else ""

Q = ROOT / "results_gpu_verified/Q2_length_sweep"
Ls = [50, 100, 200, 500, 1000]
qacc = lambda m, L: np.array([json.load(open(Q / f"{m}_L{L}/seed{s}.json", encoding="utf-8-sig"))["test_acc"] for s in range(10)])
holm_lt = multipletests([stats.ttest_rel(qacc("lstm", L), qacc("tcn", L)).pvalue for L in Ls], method="holm")[1]
holm_ta = multipletests([stats.ttest_rel(qacc("transformer", L), qacc("transformer_no_attention", L)).pvalue for L in Ls],
                        method="holm")[1]
print("Holm BiLSTM-TCN:", np.round(holm_lt, 4), " Holm Transf-noatt:", np.round(holm_ta, 4))

# =============================================================== 0. danh so lai chuong 5 (truoc khi chen noi dung moi)
TMAP = {4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 15, 12: 16, 13: 17, 14: 18, 15: 19}
FMAP = {9: 11}
pat = re.compile(r"(Bảng|Hình) 5\.(\d+)|\b5\.6\.(\d)|^5\.6\. (?=Số liệu)")


def remap(m):
    if m.group(1):
        n = int(m.group(2)); n2 = (TMAP if m.group(1) == "Bảng" else FMAP).get(n, n)
        return f"{m.group(1)} 5.{n2}"
    if m.group(3):
        return f"5.7.{m.group(3)}"
    return "5.7. "


for p in all_paragraphs():
    if p.style.name.lower().startswith("toc"):
        continue
    t = p.text
    for m in reversed(list(pat.finditer(t))):
        new = remap(m)
        if new != m.group(0):
            replace_span(p, m.start(), m.end(), new)
for it in body.iter(qn("w:instrText")):      # nhan TC co the bi tach thanh nhieu instrText
    if it.text and re.search(r"(Bảng|Hình) 5\.\d", it.text):
        it.text = pat.sub(remap, it.text)

# =============================================================== 1. bia
cover = doc.tables[0]
clone_row(cover, len(cover.rows) - 1, ["Phạm Văn Tùng", "", ""])
stray = Paragraph(cover._tbl.getnext(), doc._body)
assert stray.text.strip() == "Phạm Văn Tùng"
date_p = Paragraph(stray._p.getnext(), doc._body)
stray._p.getparent().remove(stray._p)
date_p.paragraph_format.space_before = Pt(48)      # giu khoang trong truoc dong dia diem nhu ban cu

# =============================================================== 2. tom tat
replace_text(find("Dữ liệu BCI Competition II, Data set IV (1000 Hz): 316"),
             "quét độ dài chuỗi và phân tích lỗi.", "quét độ dài chuỗi, phân tích lỗi và so sánh với một baseline không dùng học sâu.")
b4 = find("Transformer có attention không vượt bản bỏ attention", "List Bullet")
after(b4, clone_par(b4, f"Baseline tuyến tính trên điện thế trung bình từng kênh (không dùng học sâu) đạt {vn(BL['B']['test_acc'], 2)}, "
                        f"cao hơn mọi mô hình học sâu; trên bản .ts nó đạt {vn(BL['B_ts']['test_acc'], 2)} trong khi các mô hình học sâu chỉ khoảng 0,51."))
q2 = find("Q2 (attention khi chuỗi dài)")
after(q2, clone_par(q2, "**Mô hình học sâu có thật sự tốt?** Chưa: với 252 mẫu huấn luyện, không mô hình học sâu nào vượt baseline "
                        "tuyến tính; các kết luận Q1, Q2 là so sánh tương đối giữa các kiến trúc trong điều kiện ít dữ liệu."))

# =============================================================== 3. chuong 1
replace_text(find("Để trả lời hai câu hỏi, nhóm xây dựng"), "bốn nhóm thí nghiệm", "năm nhóm thí nghiệm")
bD = find("Thí nghiệm D – Q2: quét", "List Bullet")
after(bD, clone_par(bD, "**Thí nghiệm E – Baseline không dùng học sâu:** so sánh với mô hình tuyến tính trên điện thế trung bình "
                        "từng kênh và với kết quả đã công bố, để đánh giá mô hình học sâu có thật sự tốt hay không."))
t12 = find_table("Bước")
clone_row(t12, len(t12.rows) - 1, ["9", "Xây dựng baseline không dùng học sâu, đối chiếu kết quả công bố",
                                   "Đánh giá mức độ tốt thực sự của các mô hình học sâu"])

# =============================================================== 4. tu viet tat
ab = find_table("BiLSTM")
names = [r.cells[0].text.strip() for r in ab.rows]
clone_row(ab, names.index("CNN"), ["CV", "Cross-validation – kiểm định chéo"])
clone_row(ab, names.index("CNN"), ["CSP", "Common Spatial Patterns – bộ lọc không gian chung"])
names = [r.cells[0].text.strip() for r in ab.rows]
clone_row(ab, names.index("FCN"), ["LDA", "Linear Discriminant Analysis – phân tích biệt thức tuyến tính"])

# =============================================================== 5. muc 3.3
p33 = find("Cần lưu ý rằng nhóm chưa xác minh được hai bản")
after(p33, clone_par(p33, f"Kiểm tra bổ sung ở mục 5.6 cho thấy bản .ts không thiếu thông tin: một mô hình tuyến tính trên điện thế "
                          f"trung bình của từng kênh đạt {vn(BL['B_ts']['test_acc'], 2)} trên tập test của bản .ts (siêu tham số chọn bằng "
                          "kiểm định chéo trên tập train). Vì vậy kết quả gần ngẫu nhiên của các mô hình học sâu trên bản .ts phản ánh "
                          "hạn chế của mô hình và quy trình huấn luyện, không phải do dữ liệu không có tín hiệu."))

# =============================================================== 6. chuong 4
t45 = find_table("Thí nghiệm")
rowsD = [r.cells[0].text.strip() for r in t45.rows]
clone_row(t45, rowsD.index("D – Độ dài chuỗi"), ["E – Baseline", "Mô hình học sâu có thật sự tốt không?",
                                                 "Mô hình tuyến tính thay cho mô hình học sâu", "Học sâu tốt nếu vượt được baseline đơn giản"])
h44 = find("4.4. Phương pháp thống kê", "Heading 2")
els = build(lambda: (
    doc.add_heading("4.3.6. Thí nghiệm E – Baseline không dùng học sâu", 3),
    new_p("Đặc trưng là điện thế trung bình của từng kênh trong các đoạn 50 ms thuộc W ms cuối cửa sổ (W từ 100 đến 500 ms). "
          "Bộ phân loại là shrinkage LDA hoặc hồi quy logistic có chuẩn hóa L2. Siêu tham số được chọn theo hai cách, đều không "
          "dùng tập test: (A) học trên 252 mẫu train và chọn trên 64 mẫu validation như mô hình học sâu; (B) kiểm định chéo "
          "5-fold lặp 10 lần trên 316 mẫu train rồi học lại trên cả 316 mẫu. Đối chứng thêm bằng CSP với LDA. Kết quả được so "
          "với từng mô hình học sâu (trung bình 10 seed và trung bình xác suất của 10 seed) bằng kiểm định McNemar.")))
for e in els:
    h44._p.addprevious(e)

p45 = find("Phần lớn số liệu trên bản 1000 Hz (Thí nghiệm A và D)")
replace_text(p45, "Một số lượt nhiễu loạn (FCN, CNN-CI, Transformer) dùng checkpoint của các lượt chạy trước đó trong thư mục results.",
             "Các phép nhiễu loạn được chạy lại (chỉ suy luận, trên CPU) với đúng checkpoint của các lượt baseline trong "
             "results_gpu_verified; riêng BiLSTM-CI dùng checkpoint trong results/Q2_1000hz. Baseline không dùng học sâu "
             "dùng scikit-learn [15].")

# =============================================================== 7. Thi nghiem B: bang 5.3, chu thich, hinh 5.2
M5 = ["FCN", "CNN-CI", "BiLSTM", "BiLSTM-CI", "Transformer"]
C5 = ["shuffle_time", "shuffle_time_blocks10", "reverse_time", "shuffle_channels", "drop_channels7"]
t53 = table_after_caption("Bảng 5.3.")
for i, m in enumerate(M5, start=1):
    set_cell(t53, i, 1, vn(acc(m, "baseline")))
    for j, c in enumerate(C5, start=2):
        set_cell(t53, i, j, vn(acc(m, c)) + star(m, c))
set_par(find("* p < 0,05 so với cột Gốc"),
        "* p < 0,05 so với cột Gốc (kiểm định t ghép cặp theo seed, chưa hiệu chỉnh). Mọi mô hình dùng đúng checkpoint của "
        "Bảng 5.2 nên cột Gốc trùng với bảng baseline.", 11)

t513 = table_after_caption("Bảng 5.17.")
for i, m in enumerate(M5, start=1):
    for j, c in enumerate(C5, start=1):
        set_cell(t513, i, j, f"{pp(dlt(m, c))} (p {'< 0,001' if pvl(m, c) < 0.001 else '= ' + vn(pvl(m, c), 3)})")

cap52 = find("Hình 5.2.", "Caption")
pic = cap52._p.getprevious()
while not list(pic.iter(qn("w:drawing"))):
    pic = pic.getprevious()
pp_ = Paragraph(pic, doc._body)
for r in list(pp_.runs):
    r._r.getparent().remove(r._r)
pp_.add_run().add_picture(str(VI / "perturbation_heatmap_v4.png"), width=Cm(15.5))

exec(open(ROOT / "scripts/report_v4_perturb_text.py", encoding="utf-8").read())

# =============================================================== 8. Thi nghiem C: bang 5.5 (dau hieu)
t54 = table_after_caption("Bảng 5.5.")
set_cell(t54, 0, 3, "Hiệu trộn − độc lập (pp)")
set_cell(t54, 1, 3, "+9,1"); set_cell(t54, 2, 3, "+9,6")
replace_text(find("Theo seed: kiểm định t ghép cặp, 10 seed."), "CNN [−12,7; −6,7], BiLSTM [−14,9; −4,9]",
             "CNN [+6,7; +12,7], BiLSTM [+4,9; +14,9]")

# =============================================================== 9. Thi nghiem D: Holm
t57 = table_after_caption("Bảng 5.8.")
labels = [r.cells[0].text.strip() for r in t57.rows]
ri = labels.index("p (chưa hiệu chỉnh)")
set_cell(t57, ri, 0, "p (Holm)")
for j, h in enumerate(holm_lt, start=1):
    set_cell(t57, ri, j, pv(h))
rt = labels.index("p (Holm)")
for j, h in enumerate(holm_ta, start=1):
    set_cell(t57, rt, j, pv(h))
replace_text(find("BiLSTM tốt nhất ở L ≤ 500", "List Bullet"), "có ý nghĩa thống kê (+4,6 đến +7,2 pp).",
             f"có ý nghĩa thống kê (+4,6 đến +7,2 pp; p Holm ≤ {pv(max(holm_lt[:4]))}).")
cap57 = find("Bảng 5.8.", "Caption")
replace_text(cap57, "Kiểm định t ghép cặp theo seed cho Thí nghiệm D", "Kiểm định t ghép cặp theo seed cho Thí nghiệm D (p hiệu chỉnh Holm trên 5 độ dài)")
for it in cap57._p.iter(qn("w:instrText")):
    it.text = it.text.replace("cho Thí nghiệm D", "cho Thí nghiệm D (p hiệu chỉnh Holm trên 5 độ dài)")

# =============================================================== 10. Muc 5.6 moi: Thi nghiem E
cmp = CMP.set_index("model")
dl_names = ["FCN", "CNN-CI", "TCN", "BiLSTM", "BiLSTM-CI", "Transformer", "Bỏ attention", "Channel-Transformer"]
best_seed = cmp.loc[dl_names, "acc_max"].max()
ens3 = cmp.loc["Ensemble FCN+BiLSTM+TCN"]
A, Bb, CSP, Bts = BL["A"], BL["B"], BL["CSP"], BL["B_ts"]
lo, hi = Bb["wilson95"]
gsel = GRID[(GRID.clf == "sLDA") | (GRID.C >= 0.1)]
grp = BL["baseline_B_acc_by_group"]


def C_txt(c):
    return vn(c, 1) if c >= 1 else vn(c, 3)


cmp_rows = []
for n in dl_names + ["Ensemble FCN+BiLSTM+TCN"]:
    r = cmp.loc[n]
    is_ens = n.startswith("Ensemble")
    cmp_rows.append(["Tổ hợp FCN + BiLSTM + TCN" if is_ens else n,
                     "–" if is_ens else f"{vn(r.acc_mean)} ± {vn(r.acc_sd)}",
                     "–" if is_ens else vn(r.acc_max, 2),
                     vn(r.ensemble_acc, 2), int(r.only_baseline_right), int(r.only_dl_right), pv(r.mcnemar_p)])

old56 = find("5.7. Số liệu chi tiết bổ sung", "Heading 2")
els = build(lambda: (
    doc.add_heading("5.6. Thí nghiệm E – Mô hình học sâu có thật sự tốt?", 2),
    new_p("Mục đích: các thí nghiệm A–D so sánh các mô hình học sâu với nhau. Để biết mức accuracy 0,62–0,71 là tốt hay kém, "
          "cần một mốc bên ngoài: một mô hình đơn giản không dùng học sâu, và kết quả người khác đã đạt được trên cùng dữ liệu. "
          "Nếu mô hình học sâu không vượt được một mô hình tuyến tính đơn giản, các kết luận về kiến trúc cần được hiểu trong "
          "giới hạn đó."),
    doc.add_heading("5.6.1. Cách xây dựng baseline", 3),
    new_p("Cơ sở sinh lý (mục 2.5) gợi ý tín hiệu phân loại là một thay đổi chậm của điện thế ở cuối cửa sổ. Vì vậy đặc trưng "
          "được chọn rất đơn giản: lấy W ms cuối của mỗi mẫu, chia thành các đoạn 50 ms và tính điện thế trung bình của từng "
          "kênh trong từng đoạn. Với W = 500 ms, mỗi mẫu có 28 × 10 = 280 đặc trưng. Lấy trung bình trong 50 ms tương đương một "
          "bộ lọc thông thấp mạnh: giữ thành phần chậm, bỏ dao động nhanh, nhưng vẫn giữ vị trí thời gian của từng đoạn."),
    bullet("**Bộ phân loại:** shrinkage LDA (không có siêu tham số) và hồi quy logistic chuẩn hóa L2 với hệ số C từ 10⁻³ đến "
           "10² [15]. Mỗi đặc trưng được chuẩn hóa z-score theo thống kê của dữ liệu huấn luyện."),
    bullet("**Cách chọn A (giống mô hình học sâu):** học trên đúng 252 mẫu train, chọn W, bộ phân loại và C theo accuracy trên "
           "64 mẫu validation."),
    bullet("**Cách chọn B:** kiểm định chéo 5-fold phân tầng lặp 10 lần trên 316 mẫu train, chọn cấu hình tốt nhất rồi học lại "
           "trên cả 316 mẫu."),
    bullet("**Đối chứng dùng dao động:** CSP [14] trên tín hiệu lọc 8–30 Hz (3 cặp bộ lọc) và LDA. Phương pháp này dùng năng "
           "lượng dao động thay vì điện thế chậm."),
    new_p("Ở cả hai cách, tập test không được dùng để chọn bất kỳ điều gì. Mô hình học sâu không được huấn luyện lại: nhóm dùng "
          "dự đoán đã lưu của 10 seed, và thêm hai cách tổng hợp có lợi cho học sâu: trung bình xác suất của 10 seed cho từng mô "
          "hình, và trung bình xác suất của ba mô hình tốt nhất (FCN, BiLSTM, TCN)."),
    doc.add_heading("5.6.2. Kết quả", 3),
    table(["Phương pháp", "Cấu hình được chọn", "Accuracy khi chọn", "Accuracy test"], [
        ["Tuyến tính, cách chọn A (252/64)", f"Hồi quy logistic, W = {A['window_ms']} ms, C = {C_txt(A['C'])}",
         f"{vn(A['val_acc'])} (val)", vn(A["test_acc"], 2)],
        ["Tuyến tính, cách chọn B (CV, 316 mẫu)", f"Hồi quy logistic, W = {Bb['window_ms']} ms, C = {C_txt(Bb['C'])}",
         f"{vn(Bb['cv_acc'])} (CV)", f"{vn(Bb['test_acc'], 2)} [{vn(lo, 2)}; {vn(hi, 2)}]"],
        ["CSP 8–30 Hz + LDA", "3 cặp bộ lọc, không chọn siêu tham số", f"{vn(CSP['val_acc'])} (val)", vn(CSP["test_acc"], 2)],
        ["Tuyến tính trên bản .ts, cách chọn B", f"Hồi quy logistic, W = {Bts['window_ms']} ms, C = {C_txt(Bts['C'])}",
         f"{vn(Bts['cv_acc'])} (CV)", vn(Bts["test_acc"], 2)],
        ["Học sâu tốt nhất: BiLSTM (bản 1000 Hz)", "10 seed, cùng quy trình chương 4", "0,762 (val)", "0,711 ± 0,048"],
    ], [4.6, 5.0, 3.0, 3.4], "Bảng 5.12", "Baseline không dùng học sâu trên tập test",
        note="Ngoặc vuông: khoảng tin cậy Wilson 95% với 100 mẫu test. Accuracy validation của cách A lạc quan vì cấu hình được "
             "chọn chính trên 64 mẫu đó. Với CSP, mô hình chấm test được học trên 316 mẫu."),
    new_p(f"Mô hình tuyến tính đạt {vn(A['test_acc'], 2)}–{vn(Bb['test_acc'], 2)} tùy cách chọn, cao hơn trung bình của mọi mô "
          f"hình học sâu (cao nhất 0,711). Kết quả không phụ thuộc nhiều vào cấu hình: trong {len(GRID)} cấu hình đã thử, mọi cấu "
          f"hình dùng shrinkage LDA hoặc có C ≥ 0,1 đều đạt {vn(gsel.test_acc_B.min(), 2)}–{vn(gsel.test_acc_B.max(), 2)} trên "
          "test; chỉ các cấu hình điều chuẩn quá mạnh (C ≤ 0,01) rơi về khoảng 0,5. Con số này chỉ dùng để kiểm tra độ bền, "
          f"không dùng để chọn mô hình. CSP trên năng lượng dao động 8–30 Hz cũng đạt {vn(CSP['test_acc'], 2)}, nghĩa là dữ liệu "
          "còn thông tin ở dạng dao động mà các mô hình học sâu có thể chưa khai thác."),
    figure("baseline_vs_deep.png", 15.5, "Hình 5.9",
           "Accuracy test của các mô hình học sâu so với baseline tuyến tính (đường đỏ: cách chọn B; vùng tô: khoảng tin cậy 95%)"),
    table(["Mô hình", "Trung bình 10 seed", "Seed tốt nhất", "Trung bình xác suất 10 seed", "Chỉ baseline đúng",
           "Chỉ học sâu đúng", "p McNemar"], cmp_rows, [3.0, 2.9, 1.5, 2.3, 2.0, 2.0, 2.3], "Bảng 5.13",
          f"So sánh từng mô hình học sâu với baseline tuyến tính (cách chọn B, {vn(Bb['test_acc'], 2)}) trên 100 mẫu test",
          note="McNemar chính xác so sánh dự đoán của baseline với dự đoán lấy từ trung bình xác suất 10 seed của mô hình học sâu.",
          size=11),
    new_p(f"Không lượt chạy nào trong 80 lượt (8 mô hình × 10 seed) đạt {vn(Bb['test_acc'], 2)}; seed tốt nhất là của BiLSTM với "
          f"{vn(best_seed, 2)}. Khi gộp 10 seed bằng trung bình xác suất, BiLSTM đạt {vn(cmp.loc['BiLSTM', 'ensemble_acc'], 2)} và tổ "
          f"hợp FCN + BiLSTM + TCN đạt {vn(ens3.ensemble_acc, 2)}. Ở mức mẫu test, FCN, TCN, BiLSTM và tổ hợp ba mô hình chưa khác "
          f"baseline có ý nghĩa thống kê (McNemar p ≥ {vn(min(cmp.loc[['FCN', 'TCN', 'BiLSTM'], 'mcnemar_p'].min(), ens3.mcnemar_p), 2)}); "
          f"Transformer có p = {vn(cmp.loc['Transformer', 'mcnemar_p'], 2)}; CNN-CI, BiLSTM-CI, Transformer bỏ attention và "
          "Channel-Transformer kém baseline có ý nghĩa (p < 0,05)."),
    new_p(f"So sánh công bằng nhất là cách chọn A, vì baseline dùng đúng 252 mẫu train và 64 mẫu validation như mô hình học sâu. "
          f"Khi đó baseline đạt {vn(A['test_acc'], 2)}, vẫn cao hơn trung bình của mọi mô hình học sâu và chỉ ngang seed tốt nhất "
          f"của BiLSTM. Chênh lệch giữa hai cách chọn ({vn(A['test_acc'], 2)} so với {vn(Bb['test_acc'], 2)}) cũng cho thấy với 100 "
          "mẫu test, vài mẫu đã đủ làm accuracy thay đổi vài điểm phần trăm."),
    doc.add_heading("5.6.3. Baseline dựa vào thông tin nào?", 3),
    figure("baseline_pattern.png", 15.5, "Hình 5.10",
           "Mẫu đóng góp (pattern) của shrinkage LDA trên 200 ms cuối, theo kênh và đoạn 50 ms; giá trị dương nghiêng về tay phải"),
    new_p("Để đọc mô hình tuyến tính, nhóm chuyển trọng số thành mẫu đóng góp (pattern) theo Haufe và cộng sự [16], vì trọng số "
          "thô trên các kênh tương quan mạnh khó diễn giải. Hình 5.10 cho thấy hai điều. Thứ nhất, đóng góp tăng dần về cuối "
          "cửa sổ và mạnh nhất ở 50 ms cuối, tức gần thời điểm gõ phím. Thứ hai, các kênh quan trọng nhất là C4, CP4, CP6, C2 "
          "và C6 thuộc vùng vận động – cảm giác bán cầu phải. Khi người tham gia sắp dùng tay phải, điện thế ở các kênh này cao "
          "hơn (ít âm hơn) so với khi dùng tay trái, tức điện thế chuẩn bị ở bán cầu phải yếu đi khi tay phải cử động. Điều này "
          "phù hợp với cơ sở sinh lý ở mục 2.5 và trái với Channel-Transformer, vốn chú ý vào F3, F4 nhưng không học được "
          "(mục 5.3.3)."),
    new_p(f"Baseline cũng gặp khó với đúng những mẫu mà mô hình học sâu hay sai: đúng {grp['easy'] * 100:.0f}% trên 57 mẫu dễ, "
          f"{grp['mixed'] * 100:.0f}% trên 27 mẫu trung gian nhưng chỉ {grp['hard'] * 100:.0f}% trên 16 mẫu khó (mục 5.5.2). Như "
          "vậy nhiều mẫu khó có thể khó do bản thân tín hiệu (chênh lệch C3 − C4 ngược lớp, mục 5.5.3), không chỉ do điểm yếu "
          "của một kiến trúc."),
    doc.add_heading("5.6.4. Đối chiếu với kết quả đã công bố", 3),
    table(["Nguồn", "Dữ liệu", "Phương pháp", "Accuracy test"], [
        ["BCI Competition II, hạng 1 [5], [13]", "Bản thi đấu", "Phân tách không gian con chung + Fisher, mạng perceptron", "0,84"],
        ["BCI Competition II, hạng 2 [13]", "Bản thi đấu", "188 đặc trưng chọn thủ công, hồi quy logistic Bayes", "0,81"],
        ["BCI Competition II, đồng hạng 4 [13]", "Bản thi đấu", "50 ms cuối, lọc thông thấp 5 Hz, SVM", "0,75"],
        ["BCI Competition II, cả 15 đội [13]", "Bản thi đấu", "Nhiều phương pháp", "0,51–0,84"],
        ["UEA archive [9]", "Bản .ts", "1-NN với khoảng cách Euclid hoặc DTW", "0,52–0,55"],
        ["Nhóm 02: baseline tuyến tính", "1000 Hz / .ts", "Điện thế trung bình theo đoạn 50 ms, hồi quy logistic",
         f"{vn(Bb['test_acc'], 2)} / {vn(Bts['test_acc'], 2)}"],
        ["Nhóm 02: học sâu tốt nhất", "1000 Hz / .ts", "BiLSTM / Channel-Transformer (trung bình 10 seed)", "0,711 / 0,528"],
    ], [4.6, 2.6, 6.0, 2.8], "Bảng 5.14", "Một số kết quả đã công bố trên cùng dữ liệu",
        note="Các đội thi năm 2003 được dùng toàn bộ 316 mẫu train và tự do tinh chỉnh; số liệu dùng để định vị độ khó của bài "
             "toán, không phải so sánh trong cùng điều kiện."),
    new_p("Kết quả của nhóm nằm trong khoảng của các đội thi. Mô hình học sâu tốt nhất (0,711) tương đương nhóm giữa bảng xếp "
          f"hạng, còn baseline tuyến tính ({vn(Bb['test_acc'], 2)}) gần hai đội dẫn đầu. Đội đồng hạng 4 chỉ dùng 50 ms cuối của "
          "tín hiệu đã lọc thông thấp 5 Hz mà vẫn đạt 0,75, củng cố nhận định rằng thông tin chính nằm ở điện thế chậm cuối cửa "
          "sổ. Với bản .ts, các phương pháp cơ sở của UEA chỉ đạt 0,52–0,55, gần với mô hình học sâu của nhóm; nhưng mô hình "
          f"tuyến tính đạt {vn(Bts['test_acc'], 2)} trên cùng bản này, nên bản .ts vẫn chứa tín hiệu có thể khai thác."),
    box(f"**Tóm lại Thí nghiệm E:** baseline tuyến tính trên điện thế trung bình từng kênh đạt {vn(A['test_acc'], 2)}–"
        f"{vn(Bb['test_acc'], 2)}, cao hơn trung bình của mọi mô hình học sâu (tối đa 0,711); với cách chọn B, không lượt chạy riêng "
        f"lẻ nào đạt mức này. Gộp nhiều seed thu hẹp khoảng cách ({vn(cmp.loc['BiLSTM', 'ensemble_acc'], 2)}–{vn(ens3.ensemble_acc, 2)}) "
        f"đến mức chưa phân biệt được trên 100 mẫu test. Trên bản .ts, baseline đạt {vn(Bts['test_acc'], 2)}, còn học sâu "
        "khoảng 0,51."),
))
for e in els:
    old56._p.addprevious(e)

# =============================================================== 11. Chuong 6
t61 = find_table("Nhận định")
clone_row(t61, len(t61.rows) - 1, [
    "Baseline tuyến tính tốt hơn mô hình học sâu",
    f"{vn(A['test_acc'], 2)}–{vn(Bb['test_acc'], 2)} so với tối đa 0,711 (trung bình) và {vn(ens3.ensemble_acc, 2)} (tổ hợp); "
    f"McNemar p ≥ {vn(min(cmp.loc[['FCN', 'TCN', 'BiLSTM'], 'mcnemar_p'].min(), ens3.mcnemar_p), 2)} với các mô hình tốt nhất",
    "Rõ so với từng lượt chạy; chưa chắc ở mức mẫu khi so với tổ hợp nhiều seed"])
clone_row(t61, len(t61.rows) - 1, [
    "Bản .ts vẫn chứa tín hiệu", f"Baseline tuyến tính {vn(Bts['test_acc'], 2)} (CV {vn(Bts['cv_acc'], 2)}) so với học sâu 0,49–0,53",
    "Khá: chọn cấu hình bằng CV, không nhìn test"])
r61 = [r.cells[0].text.strip() for r in t61.rows].index("BiLSTM chính xác hơn TCN khi L ≤ 500")
set_cell(t61, r61, 1, f"+4,6 đến +7,2 pp; p (Holm) ≤ {pv(max(holm_lt[:4]))}")

replace_text(find("Nguồn dữ liệu: kết luận dựa trên bản 1000 Hz", "List Bullet"),
             "Trên bản .ts, mọi mô hình gần ngẫu nhiên.",
             f"Trên bản .ts, mọi mô hình học sâu gần ngẫu nhiên dù baseline tuyến tính đạt {vn(Bts['test_acc'], 2)}.")
last63 = find("Attention của Channel-Transformer được trích từ một mô hình", "List Bullet")
after(last63, clone_par(last63, "Baseline không dùng học sâu được thiết kế dựa trên hiểu biết sinh lý về bài toán; mô hình học sâu "
                                "không được cung cấp tri thức này, nên so sánh phản ánh cả giá trị của tri thức đó."))

ch7 = find("CHƯƠNG 7.", "Heading 1")._p
anchor = ch7.getprevious()
while anchor is not None and not any(b.get(qn("w:type")) == "page" for b in anchor.iter(qn("w:br"))) \
        and not "".join(anchor.itertext()).strip():
    anchor = anchor.getprevious()
if anchor is None or "".join(anchor.itertext()).strip():
    anchor = ch7
mc = min(cmp.loc[["FCN", "TCN", "BiLSTM"], "mcnemar_p"].min(), ens3.mcnemar_p)
els = build(lambda: (
    doc.add_heading("6.4. Mô hình học sâu có thật sự tốt?", 2),
    new_p(f"**Trả lời:** chưa, trong điều kiện của đề tài. Với 252 mẫu huấn luyện và cùng một quy trình không tinh chỉnh, không mô "
          f"hình học sâu nào vượt baseline tuyến tính dùng điện thế trung bình từng kênh (mục 5.6). Mô hình học sâu tốt nhất "
          f"(BiLSTM, 0,711) kém baseline khoảng {round((A['test_acc'] - 0.711) * 100)}–{round((Bb['test_acc'] - 0.711) * 100)} pp tùy "
          "cách chọn baseline; chỉ khi gộp nhiều seed, khoảng cách mới thu hẹp đến mức không phân biệt được trên 100 mẫu test. "
          f"Trên bản .ts, khoảng cách là khoảng {round((Bts['test_acc'] - 0.51) * 100)} pp."),
    new_p("Các thí nghiệm trước giúp giải thích kết quả này:"),
    bullet("Tín hiệu có ích là điện thế chậm ở cuối cửa sổ, tập trung ở vùng vận động (mục 5.5.3, 5.6.3). Baseline được đưa sẵn "
           "hai giả định đúng: lấy trung bình để lọc nhiễu và giữ vị trí thời gian của từng đoạn. Mô hình học sâu phải tự học "
           "điều này từ 252 mẫu với 30–150 nghìn tham số."),
    bullet("FCN và Transformer lấy trung bình theo toàn bộ trục thời gian (global average pooling, mean pooling) nên gần như "
           "không phân biệt đặc trưng ở đầu hay cuối cửa sổ. Điều này khớp với việc chúng không đổi khi xáo thời gian (mục 5.2.1) "
           "và kém BiLSTM, mô hình giữ được thứ tự và đọc tới cuối chuỗi."),
    bullet("BiLSTM tốt hơn khi chuỗi được hạ mẫu xuống 100–200 bước (0,734, Bảng 5.7), tức khi đầu vào đã được lọc thông thấp, "
           "phù hợp với nhận định thông tin nằm chủ yếu ở thành phần chậm."),
    bullet("Dữ liệu ít và nhiễu: chênh lệch validation – test 5–11 pp (Bảng 5.15) và dao động giữa các seed 3–6 pp cho thấy "
           "mô hình học sâu dễ quá khớp với 252 mẫu."),
    new_p("**Ý nghĩa đối với Q1 và Q2.** Các so sánh giữa kiến trúc vẫn có giá trị vì mọi mô hình học sâu dùng chung dữ liệu và "
          "quy trình, nhưng đó là so sánh tương đối giữa những mô hình chưa đạt mức của một phương pháp đơn giản. Các kết luận "
          "như \"CNN đủ tốt\" hay \"attention không cần thiết\" nên hiểu là: khi dữ liệu ít, thành phần phức tạp hơn không mang "
          "lại lợi ích, và yếu tố quyết định là đưa đúng giả định về tín hiệu vào mô hình. Mô hình học sâu có thể vượt baseline "
          "nếu được thiết kế riêng cho EEG (ví dụ EEGNet [17]), được lọc thông thấp hoặc tập trung vào đoạn cuối cửa sổ, hoặc "
          "được huấn luyện trên dữ liệu của nhiều người (mục 7.2)."),
    new_p(f"Kết luận này có hai giới hạn. Baseline được chọn dựa trên hiểu biết sinh lý về bài toán, một dạng tri thức mà mô hình "
          f"học sâu không được cung cấp. Và 100 mẫu test chưa đủ để phân biệt chắc chắn baseline với tổ hợp các mô hình học sâu "
          f"tốt nhất (McNemar p = {vn(ens3.mcnemar_p, 2)})."),
))
for e in els:
    anchor.addprevious(e)

# =============================================================== 12. Chuong 7
replace_text(find("Nhóm đã xây dựng một pipeline huấn luyện dùng chung"), "bốn nhóm thí nghiệm", "năm nhóm thí nghiệm")
k5 = find("Các mẫu bị đa số mô hình dự đoán sai có chênh lệch C3 − C4", "List Bullet")
after(k5, clone_par(k5, f"Không mô hình học sâu nào vượt baseline tuyến tính dùng điện thế trung bình từng kênh ({vn(Bb['test_acc'], 2)} "
                        f"trên bản 1000 Hz, {vn(Bts['test_acc'], 2)} trên bản .ts). Các kết luận Q1, Q2 vì vậy là so sánh tương đối giữa "
                        "các kiến trúc trong điều kiện ít dữ liệu."))
d5 = find("Thử kết hợp mô hình khác họ (CNN và BiLSTM)", "List Bullet")
after(d5, clone_par(d5, "Đưa tri thức về tín hiệu vào mô hình học sâu: lọc thông thấp hoặc hạ mẫu đầu vào, chú trọng đoạn cuối cửa "
                        "sổ, thử kiến trúc dành cho EEG như EEGNet [17], tăng cường dữ liệu; mục tiêu tối thiểu là vượt baseline "
                        "tuyến tính."))

# =============================================================== 13. Tai lieu tham khao
r12 = find("[12]")
refs = [
    "[13]\tBCI Competition II – Final Results, data set IV (self-paced key typing). https://bbci.de/competition/ii/results/",
    "[14]\tH. Ramoser, J. Müller-Gerking, and G. Pfurtscheller, “Optimal spatial filtering of single trial EEG during "
    "imagined hand movement,” IEEE Transactions on Rehabilitation Engineering, vol. 8, no. 4, pp. 441–446, 2000.",
    "[15]\tF. Pedregosa et al., “Scikit-learn: Machine learning in Python,” Journal of Machine Learning Research, vol. 12, "
    "pp. 2825–2830, 2011.",
    "[16]\tS. Haufe et al., “On the interpretation of weight vectors of linear models in multivariate neuroimaging,” "
    "NeuroImage, vol. 87, pp. 96–110, 2014.",
    "[17]\tV. J. Lawhern et al., “EEGNet: A compact convolutional neural network for EEG-based brain–computer interfaces,” "
    "Journal of Neural Engineering, vol. 15, no. 5, 056013, 2018.",
]
after(r12, *[clone_par(r12, t) for t in refs])

# =============================================================== 14. Phu luc
pl1 = table_after_caption("Bảng PL.1.")
rws = [r.cells[0].text.strip() for r in pl1.rows]
i_err = rws.index("scripts/error_analysis.py")
clone_row(pl1, i_err, ["scripts/classical_baseline.py", "Baseline không dùng học sâu, so sánh với mô hình học sâu (mục 5.6)"])
clone_row(pl1, i_err, ["scripts/perturb_v4_summary.py", "Tổng hợp nhiễu loạn trên checkpoint GPU; p (Holm) của Thí nghiệm D"])
pl2 = table_after_caption("Bảng PL.2.")
rws = [r.cells[0].text.strip() for r in pl2.rows]
set_cell(pl2, rws.index("Nhiễu loạn"), 1, "results/perturb_1000hz_v4")
clone_row(pl2, rws.index("Phân tích lỗi"), ["Baseline không dùng học sâu", "results/classical_baseline"])
cmd = find("python scripts/error_analysis.py")
after(cmd, clone_par(cmd, "python scripts/classical_baseline.py"),
      clone_par(cmd, "python scripts/run_perturbations.py --config configs/1000hz_fcn_gpu_verified.json --model fcn_example "
                     "--tag fcn_1000hz_gpu_verified --extra --out results/perturb_1000hz_v4"),
      clone_par(cmd, "python scripts/perturb_v4_summary.py"))

doc.save(DST)
print("saved", DST)
