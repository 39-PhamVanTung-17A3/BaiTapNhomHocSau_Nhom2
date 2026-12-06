# -*- coding: utf-8 -*-
"""Them phan "Lua chon sieu tham so" vao muc 4.2 (Bang 4.5 moi), danh so lai Bang 4.5-4.11 -> 4.6-4.12.
Chay: python scripts/add_hparam_section.py "<vao.docx>" "<ra.docx>"  (khong sua file vao)"""
import re, sys
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

sys.stdout.reconfigure(encoding="utf-8")
SRC, DST = sys.argv[1], sys.argv[2]
assert SRC != DST
doc = Document(SRC)
body = doc.element.body
FONT = "Times New Roman"
assert not any(p.text.strip().startswith("Lựa chọn siêu tham số.") for p in doc.paragraphs), "da co phan nay"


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


# ------------------------------------------------ 1. danh so lai Bang 4.5..4.11 -> 4.6..4.12
pat = re.compile(r"Bảng 4\.(\d+)")
sub = lambda m: f"Bảng 4.{int(m[1]) + 1 if int(m[1]) >= 5 else int(m[1])}"
paras = list(doc.paragraphs) + [p for t in doc.tables for r in t.rows for c in r.cells for p in c.paragraphs]
for p in paras:
    if p.style.name.lower().startswith("toc"):
        continue
    for m in reversed(list(pat.finditer(p.text))):
        new = sub(m)
        if new != m[0]:
            replace_span(p, m.start(), m.end(), new)
# ma truong TC (nhan danh muc bang) co the bi Word tach thanh nhieu instrText: ghep lai roi thay
for p in doc.paragraphs:
    its = list(p._p.iter(qn("w:instrText")))
    full = "".join(i.text or "" for i in its)
    if " TC " in full and pat.search(full):
        its[0].text = pat.sub(sub, full)
        for i in its[1:]:
            i.text = ""


# ------------------------------------------------ 2. noi dung moi
def shade(cell, fill):
    s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(s)


def new_p(text, indent=True):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Cm(1)
    return runs(p, text)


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


GROUPS = [
    ("Huấn luyện (dùng chung cho mọi mô hình)", [
        ("Bộ tối ưu, learning rate", "AdamW, 10⁻³", "Giá trị mặc định của Adam/AdamW trong PyTorch [11], thường dùng làm điểm xuất phát"),
        ("Weight decay", "0,01", "Giá trị mặc định của AdamW trong PyTorch; weight decay tách khỏi bước cập nhật gradient theo [10]"),
        ("Lịch learning rate", "Cosine, T_max = 100", "Giảm dần learning rate về cuối mà không thêm siêu tham số nào ngoài số epoch"),
        ("Số epoch tối đa, patience", "100, 20",
         "Đủ dài: không lượt nào trong Thí nghiệm A và D chạy tới 100 epoch (nhiều nhất 81); epoch tốt nhất muộn nhất là 61"),
        ("Batch size", "16 (1000 Hz), 32 (.ts)",
         "Với 252 mẫu, batch 16 cho 16 bước cập nhật mỗi epoch; ở batch 16, biến thể kênh độc lập đã dùng khoảng 3,3 GB bộ nhớ GPU"),
        ("Gradient clipping", "Chuẩn L2 ≤ 1,0", "Ngưỡng thường dùng để tránh bùng nổ gradient, nhất là với mạng hồi quy"),
        ("Dropout", "0,3 (FCN, CNN-CI, BiLSTM, BiLSTM-CI); 0,2 (TCN, các Transformer)", "Mức điều chuẩn vừa phải khi dữ liệu ít"),
        ("Chọn checkpoint", "Val accuracy cao nhất, hòa thì val loss thấp hơn",
         "Accuracy là thước đo chính của bài; với 64 mẫu validation hay có điểm hòa nên cần val loss để phân xử"),
    ]),
    ("Kiến trúc", [
        ("FCN", "2 lớp Conv1d, 64 bộ lọc, k = 5", "Rút gọn từ FCN gốc [4] (3 lớp, 128–256–128 bộ lọc) để giảm số tham số khi chỉ có 252 mẫu"),
        ("CNN-CI", "71 bộ lọc", "Chọn để số tham số khớp FCN (29.964 so với 29.954)"),
        ("TCN", "4 khối, k = 3, dilation 1/2/4/8, 64 kênh", "Dilation tăng gấp đôi theo [3]; 4 khối cho trường tiếp nhận 61 bước"),
        ("BiLSTM", "2 tầng, hidden 64", "Cùng độ rộng 64 với các mô hình khác; 2 tầng là cấu hình thường gặp"),
        ("BiLSTM-CI", "hidden 66", "Chọn để số tham số khớp BiLSTM (149.426 so với 147.714)"),
        ("Transformer, Channel-Transformer", "d_model 64, 4 head, 2 tầng, FFN 4 × d_model",
         "Tỉ lệ FFN gấp 4 lần theo [2]; kích thước nhỏ cho phù hợp lượng dữ liệu"),
        ("Kích thước patch", "10 bước", "Theo cách chia patch của PatchTST [7]; giữ số token không quá 100 ở mọi độ dài (Bảng 4.12)"),
        ("Transformer bỏ attention", "MLP hệ số mở rộng 2", "Giữ nguyên phép nhúng patch của Transformer, chỉ bỏ self-attention"),
    ]),
]


def build_table():
    caption("Bảng 4.5", "Các siêu tham số và cơ sở lựa chọn")
    W = [3.8, 4.4, 7.8]
    t = doc.add_table(rows=1, cols=3); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for i, h in enumerate(["Siêu tham số", "Giá trị", "Cơ sở lựa chọn"]):
        c = t.rows[0].cells[i]; c.text = ""; runs(c.paragraphs[0], f"**{h}**", 12); shade(c, "D9E2F3")
    for name, rows in GROUPS:
        g = t.add_row().cells
        m = g[0].merge(g[2]); m.text = ""; runs(m.paragraphs[0], f"**{name}**", 12); shade(m, "F2F2F2")
        for row in rows:
            c = t.add_row().cells
            for j, v in enumerate(row):
                c[j].text = ""; runs(c[j].paragraphs[0], v, 12)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        tcs = row._tr.findall(qn("w:tc"))
        for j, c in enumerate(row.cells):
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for q in c.paragraphs:
                q.paragraph_format.first_line_indent = Cm(0); q.paragraph_format.space_after = Pt(0)
                q.paragraph_format.line_spacing = 1.1
                q.alignment = WD_ALIGN_PARAGRAPH.CENTER if (j == 1 or len(tcs) == 1) else WD_ALIGN_PARAGRAPH.LEFT
        if len(tcs) == 3:
            for tc, w in zip(tcs, W):
                tcw = tc.get_or_add_tcPr().get_or_add_tcW(); tcw.set(qn("w:w"), str(int(Cm(w).twips))); tcw.set(qn("w:type"), "dxa")
    for gcol, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), W):
        gcol.set(qn("w:w"), str(int(Cm(w).twips)))
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


old = next(p for p in doc.paragraphs if p.text.strip().startswith("Các giá trị cụ thể (learning rate 10⁻³"))
n0 = len(body) - 1
new_p("**Lựa chọn siêu tham số.** Nhóm không tìm kiếm siêu tham số cho các mô hình học sâu. Các giá trị được lấy từ mặc "
      "định phổ biến của thư viện và của các bài báo gốc, hoặc được chọn để phục vụ thiết kế so sánh (cân bằng số tham số "
      "giữa hai biến thể của một cặp). Bảng 4.5 tóm tắt từng giá trị và cơ sở lựa chọn.")
build_table()
new_p("Nhóm không tinh chỉnh vì ba lý do. Thứ nhất, mục tiêu là so sánh kiến trúc: nếu mỗi mô hình được tinh chỉnh với số "
      "lần thử khác nhau, chênh lệch có thể phản ánh công sức tinh chỉnh thay vì bản thân kiến trúc; dùng chung một cấu "
      "hình bảo đảm ngân sách tinh chỉnh bằng nhau (bằng 0). Thứ hai, tập validation chỉ có 64 mẫu, mỗi mẫu tương ứng khoảng "
      "1,6 pp accuracy, trong khi độ lệch chuẩn giữa các seed đã là 3–6 pp (Bảng 5.2); chọn giữa nhiều cấu hình trên tập này "
      "dễ chọn trúng một cấu hình may mắn và làm kết quả lạc quan. Thứ ba, chi phí: mỗi cấu hình đã cần 10 seed, nên một "
      "lưới siêu tham số nhỏ cũng nhân số lượt chạy lên nhiều lần.")
new_p("Hệ quả là cấu hình đang dùng có thể chưa tối ưu cho từng kiến trúc (mục 6.3), và nhóm không khẳng định đây là lựa "
      "chọn tốt nhất. Để bù lại, mục 5.6 dùng một baseline tuyến tính có chọn siêu tham số bằng kiểm định chéo làm mốc so "
      "sánh bên ngoài. Tinh chỉnh bằng kiểm định chéo nhiều fold với cùng ngân sách cho mọi mô hình là một hướng phát "
      "triển (mục 7.2).")
new = list(body)[n0:-1]
for e in new:
    old._p.addprevious(e)
old._p.getparent().remove(old._p)

doc.save(DST)

# ------------------------------------------------ 3. kiem tra
d2 = Document(DST)
caps = [p.text.split(".")[0] + "." + p.text.split(".")[1] for p in d2.paragraphs
        if p.style.name == "Caption" and p.text.strip().startswith("Bảng 4.")]
print("Caption chuong 4:", caps)
tcs = ["".join(i.text or "" for i in p._p.iter(qn("w:instrText"))) for p in d2.paragraphs
       if p.style.name == "Caption" and p.text.strip().startswith("Bảng 4.")]
print("TC:", [re.search(r"Bảng 4\.\d+", t)[0] for t in tcs])
print("saved", DST)
