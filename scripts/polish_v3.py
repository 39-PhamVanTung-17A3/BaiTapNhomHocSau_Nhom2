# -*- coding: utf-8 -*-
"""Bo sung: tom tat, danh muc hinh/bang, hinh moi, khung 'Tom lai', cong thuc Word, thay hinh.
Chay: python scripts/polish_v3.py <vao.docx> <ra.docx>"""
import ast, copy, re, sys
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
FONT = "Times New Roman"
VI = "results/report_figures/vi/"


def pick(path, names):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], []), path, "exec"), globals())


pick("scripts/build_report_docx.py", {"set_font", "runs", "P", "B", "H", "shade", "table", "figure"})
pick("scripts/add_flow_v3.py", {"caption", "replace_span"})

doc = Document(sys.argv[1])
body = doc.element.body
assert not any(p.text.strip() == "TÓM TẮT" for p in doc.paragraphs), "file nay da duoc bo sung roi"


def find(prefix, style=None):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix) and not p.style.name.lower().startswith("toc") \
                and (style is None or p.style.name == style):
            return p
    raise KeyError(prefix)


def insert_before(anchor, fn):
    n = len(body) - 1
    fn()
    for e in list(body)[n:-1]:
        anchor.addprevious(e)


def page_anchor(heading):
    h = find(heading, "Heading 1")._p
    prev = h.getprevious()
    while prev is not None and prev.tag == qn("w:p"):
        if any(b.get(qn("w:type")) == "page" for b in prev.iter(qn("w:br"))):
            return prev
        if "".join(t.text or "" for t in prev.iter(qn("w:t"))).strip():
            break
        prev = prev.getprevious()
    return h


def title(text, new_page=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.page_break_before = new_page
    set_font(p.add_run(text), 16, bold=True)
    return p


def newfig(file, width, text):
    figure(VI + file, width, text)


# ============================== 1. THAY HINH CU (truoc khi chen hinh moi)
def replace_picture(caption_key, file, width):
    cap = next(p for p in doc.paragraphs if p.style.name == "Caption" and caption_key in p.text)
    e = cap._p.getprevious()
    while e is not None and not list(e.iter(qn("w:drawing"))):
        e = e.getprevious()
    p = Paragraph(e, doc._body)
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    p.add_run().add_picture(str(ROOT / (VI + file)), width=Cm(width))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True


for key, file, w in (("Dạng sóng của mẫu huấn luyện", "waveform.png", 15), ("Độ lệch chuẩn theo từng kênh", "channel_std.png", 15.5),
                     ("Attention trung bình", "attention_layer1.png", 15), ("Ma trận nhầm lẫn", "confusion.png", 16),
                     ("Tương quan tỉ lệ lỗi", "error_corr.png", 12.5), ("Dạng sóng trung bình", "c3c4.png", 16),
                     ("Macro-F1 theo độ dài", "macro_f1.png", 13.5)):
    replace_picture(key, file, w)

# ============================== 2. HINH MOI
insert_before(find("3.3.", "Heading 2")._p, lambda: (
    P("Hình dưới đây cho biết vị trí tương đối của 28 kênh trên da đầu. Kênh số lẻ nằm bên trái, số chẵn bên phải, chữ z "
      "là đường giữa; C3 và C4 được tô đậm vì nằm gần vùng vận động của hai bán cầu."),
    newfig("electrodes.png", 9.5, "Sơ đồ minh họa vị trí 28 điện cực (nhìn từ trên xuống, không theo tỉ lệ)")))

p = find("FCN: 28 × 500")
for r in list(p.runs):
    r._r.getparent().remove(r._r)
runs(p, "**FCN** trộn cả 28 kênh ngay ở lớp tích chập đầu tiên, rồi lấy trung bình theo thời gian thành vector 64 chiều để "
        "phân loại. Hai lớp k = 5 cho trường tiếp nhận 9 bước (9 ms ở 1000 Hz). Sơ đồ sau đặt FCN cạnh biến thể kênh độc lập.")
insert_before(p._p.getnext(), lambda: newfig("arch_cnn.png", 14.5, "Kiến trúc FCN (trộn kênh) và CNN-CI (kênh độc lập)"))
insert_before(find("4.6.4.", "Heading 3")._p, lambda: newfig("arch_lstm.png", 14.5, "Kiến trúc BiLSTM (trộn kênh) và BiLSTM-CI (kênh độc lập)"))
insert_before(find("4.6.5.", "Heading 3")._p, lambda: newfig("arch_transformer.png", 14.5, "Kiến trúc Transformer và mô hình đối chứng bỏ attention"))

insert_before(find("5.2.", "Heading 2")._p, lambda: newfig("bar_models.png", 15, "Accuracy test của 8 mô hình trên bản 1000 Hz, 500 bước (mean ± SD, 10 seed)"))


# ============================== 3. KHUNG TOM LAI
def box(text):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]; c.width = Cm(16); shade(c, "FFF2CC")
    q = c.paragraphs[0]; q.paragraph_format.first_line_indent = Cm(0); q.paragraph_format.space_after = Pt(0)
    runs(q, text, 12)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


for nxt, text in (
    ("5.2.", "**Tóm lại Thí nghiệm A:** trên bản 1000 Hz, BiLSTM cao nhất (0,711), FCN theo sát (0,674) với chi phí thấp hơn "
             "nhiều; chênh lệch giữa hai mô hình chưa có ý nghĩa thống kê (p = 0,077). Trên bản .ts, mọi cấu hình gần mức đoán ngẫu nhiên."),
    ("5.3.", "**Tóm lại Thí nghiệm B:** họ BiLSTM dựa vào thứ tự thời gian; FCN, CNN-CI và Transformer không giảm đáng kể khi "
             "xáo hoặc đảo thời gian. Thí nghiệm trường tiếp nhận và độ sâu trên bản .ts chưa cho phép kết luận."),
    ("5.4.", "**Tóm lại Thí nghiệm C:** trộn kênh hơn kênh độc lập 9–10 pp, ổn định qua seed nhưng chưa có ý nghĩa theo mẫu "
             "test; xáo kênh đưa các mô hình về gần mức ngẫu nhiên. Attention của Channel-Transformer không diễn giải được vì "
             "mô hình gần như không học được."),
    ("5.5.", "**Tóm lại Thí nghiệm D:** attention không cải thiện accuracy ở độ dài nào. BiLSTM tốt nhất khi L ≤ 500, giảm ở "
             "L = 1000 (dữ liệu nội suy) và tốn bộ nhớ nhất.")):
    insert_before(find(nxt, "Heading 2")._p, lambda: box(text))


# ============================== 4. TOM TAT (dat truoc muc luc)
def summary():
    title("TÓM TẮT")
    def head(t):
        q = P(f"**{t}**", indent=False, size=12, after=2)
    def line(t):
        q = B(""); runs(q, t, 12); q.paragraph_format.space_after = Pt(1); q.paragraph_format.line_spacing = 1.15
    def text(t):
        q = P(t, size=12, after=4); q.paragraph_format.line_spacing = 1.15
    head("Bài toán")
    text("Phân loại một đoạn điện não 28 kênh, dài 500 ms, ghi trước khi người tham gia gõ phím: sắp dùng tay trái hay tay "
         "phải. Đoán ngẫu nhiên đạt khoảng 0,5.")
    head("Cách làm")
    text("Dữ liệu BCI Competition II, Data set IV (1000 Hz): 316 mẫu huấn luyện (chia 252/64 cho train và validation), 100 "
         "mẫu test. Huấn luyện 8 mô hình thuộc ba họ CNN, hồi quy và Transformer, mỗi cấu hình 10 seed; thực hiện thí nghiệm "
         "baseline, nhiễu loạn thời gian, phụ thuộc giữa các kênh, quét độ dài chuỗi và phân tích lỗi.")
    head("Kết quả chính")
    line("BiLSTM đạt accuracy cao nhất (0,711), tiếp theo là FCN (0,674); chênh lệch chưa có ý nghĩa thống kê (p = 0,077).")
    line("Trộn kênh hơn xử lý kênh độc lập 9–10 pp ở cả CNN và BiLSTM (ổn định qua seed, chưa chắc ở mức mẫu test).")
    line("Xáo thứ tự thời gian hầu như không ảnh hưởng tới CNN và Transformer; họ BiLSTM có dùng thứ tự thời gian.")
    line("Transformer có attention không vượt bản bỏ attention ở bất kỳ độ dài nào từ 50 đến 1000 bước.")
    head("Trả lời câu hỏi nghiên cứu")
    text("**Q1 (CNN hay hồi quy):** BiLSTM nhỉnh hơn về accuracy khi L ≤ 500 nhưng lợi thế so với FCN chưa chắc chắn; CNN rẻ "
         "hơn nhiều và ổn định hơn ở L = 1000.")
    text("**Q2 (attention khi chuỗi dài):** trong phạm vi thí nghiệm này, attention không cần thiết.")
    head("Giới hạn chính")
    text("Một người tham gia, 100 mẫu test; không tinh chỉnh siêu tham số; các độ dài khác nhau đều biểu diễn cùng cửa sổ "
         "500 ms và L = 1000 là nội suy.")
    page = doc.add_paragraph(); page.add_run().add_break(WD_BREAK.PAGE)


insert_before(find("MỤC LỤC")._p, summary)


# ============================== 5. DANH LAI SO + muc TC cho danh muc
chap, count, mapping, captions = None, {}, {}, []
for el in body.iterchildren():
    if el.tag != qn("w:p"):
        continue
    p = Paragraph(el, doc._body)
    if p.style.name == "Heading 1":
        m = re.match(r"CHƯƠNG (\d+)", p.text.strip())
        chap = m.group(1) if m else ("PL" if p.text.strip().startswith("PHỤ LỤC") else chap)
    if p.style.name != "Caption":
        continue
    m = re.match(r"\s*(Bảng|Hình)\s+(@|(?:\d+|PL)\.\d+)\.", "".join(r.text for r in p.runs))
    assert m, p.text
    kind, old = m[1], m[2]
    count[(chap, kind)] = count.get((chap, kind), 0) + 1
    new = f"{chap}.{count[(chap, kind)]}"
    if old != "@":
        mapping[(kind, old)] = new
    replace_span(p, m.start(2), m.end(2), new)
    captions.append((kind, p))
for el in body.iter(qn("w:p")):
    p = Paragraph(el, doc._body)
    if p.style.name == "Caption" or p.style.name.lower().startswith("toc"):
        continue
    text = "".join(r.text for r in p.runs)
    for m in reversed(list(re.finditer(r"(Bảng|Hình) (\d+\.\d+)", text))):
        new = mapping.get((m[1], m[2]), m[2])
        if new != m[2]:
            replace_span(p, m.start(2), m.end(2), new)


def field(p, instr, placeholder=None):
    def run(child):
        r = OxmlElement("w:r"); r.append(child); p._p.append(r)
    def char(kind):
        c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), kind); run(c)
    char("begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = instr; run(i)
    if placeholder is not None:
        char("separate")
        t = OxmlElement("w:t"); t.text = placeholder; run(t)
    char("end")


for kind, p in captions:
    label = p.text.strip().replace('"', "'")
    field(p, f' TC "{label}" \\f {"h" if kind == "Hình" else "b"} \\l 1 ')


def lists():
    for name, key, new_page in (("DANH MỤC HÌNH", "h", True), ("DANH MỤC BẢNG", "b", True)):
        title(name, new_page)
        q = doc.add_paragraph(); q.paragraph_format.first_line_indent = Cm(0)
        field(q, f' TOC \\f {key} \\h \\z ', "Nhấn chuột phải chọn Update Field.")


insert_before(page_anchor("CHƯƠNG 1."), lists)

# ============================== 6. CONG THUC WORD (OMML)
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def m_el(tag, *children, **attrs):
    e = OxmlElement(f"m:{tag}")
    for k, v in attrs.items():
        e.set(qn(f"m:{k}"), v)
    for c in children:
        for x in (c if isinstance(c, list) else [c]):
            e.append(x)
    return e


def R(text, plain=False):
    r = m_el("r")
    if plain:
        r.append(m_el("rPr", m_el("sty", val="p")))
    wr = OxmlElement("w:rPr"); f = OxmlElement("w:rFonts")
    f.set(qn("w:ascii"), "Cambria Math"); f.set(qn("w:hAnsi"), "Cambria Math"); wr.append(f); r.append(wr)
    t = m_el("t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t)
    return r


def arg(tag, items):
    return m_el(tag, [copy.deepcopy(i) for i in (items if isinstance(items, list) else [items])])


def sub(base, s): return m_el("sSub", arg("e", base), arg("sub", s))
def sup(base, s): return m_el("sSup", arg("e", base), arg("sup", s))
def frac(n, d): return m_el("f", arg("num", n), arg("den", d))
def sqrt(x): return m_el("rad", m_el("radPr", m_el("degHide", val="1")), m_el("deg"), arg("e", x))
def bar(x): return m_el("acc", m_el("accPr", m_el("chr", val="̄")), arg("e", x))
def paren(x): return m_el("d", arg("e", x))


xc = lambda t: [sub(R("x"), R("c")), paren(R(t))]
mu, sg = sub(R("μ"), R("c")), sub(R("σ"), R("c"))
sd = sub(R("s"), R("d"))
FORMULAS = [
    ("Attention(Q, K, V) = softmax(QKᵀ/√d_k)·V",
     [R("Attention", True), paren([R("Q,K,V")]), R("="), R("softmax", True),
      paren([frac([R("Q"), sup(R("K"), R("T", True))], [sqrt(sub(R("d"), R("k")))])]), R("V")]),
    ("RF = 1 + 2(k − 1)·Σ d_i",
     [R("RF", True), R("=1+2"), paren(R("k−1")),
      m_el("nary", m_el("naryPr", m_el("chr", val="∑"), m_el("limLoc", val="undOvr"), m_el("supHide", val="1")),
           arg("sub", R("i")), m_el("sup"), arg("e", sub(R("d"), R("i"))))]),
    ("h_t = f(x_t, h_(t−1))", [sub(R("h"), R("t")), R("=f"), paren([sub(R("x"), R("t")), R(","), sub(R("h"), R("t−1"))])]),
    ("t = 9,1 / (5,28 / √10)", [R("t="), frac(R("9,1"), [frac(R("5,28"), sqrt(R("10")))])]),
    ("t = d̄ / (s_d / √n)", [R("t="), frac(bar(R("d")), [frac(sd, sqrt(R("n")))])]),
    ("√(0,67 × 0,33 / 100)", [sqrt([frac(R("0,67×0,33"), R("100"))])]),
    ("x' = (x − μ_c) / σ_c", [R("x′="), frac([R("x−"), mu], [sg])]),
    ("X ∈ ℝ^(C×T)", [R("X∈"), sup(R("ℝ", True), R("C×T"))]),
    ("x_c′(t)", [sub(R("x"), R("c′")), paren(R("t"))]),
    ("x_c(t′)", xc("t′")), ("x_c(t)", xc("t")),
    ("dilation d_i", None), ("μ_c", [mu]), ("σ_c", [sg]), ("s_d", [sd]), ("d̄", [bar(R("d"))]), ("c_t", [sub(R("c"), R("t"))]),
]


def put_math(p, start, end, items):
    """Thay ky tu [start, end) cua doan van bang mot cong thuc."""
    def split(at):
        pos = 0
        for r in p.runs:
            n = len(r.text)
            if pos < at < pos + n:
                clone = copy.deepcopy(r._r); r._r.addnext(clone)
                from docx.text.run import Run
                Run(clone, p).text = r.text[at - pos:]; r.text = r.text[:at - pos]
                return
            pos += n
    split(start); split(end)
    pos, covered = 0, []
    for r in p.runs:
        n = len(r.text)
        if n and pos >= start and pos + n <= end:
            covered.append(r._r)
        pos += n
    om = m_el("oMath", [copy.deepcopy(i) for i in items])
    covered[0].addprevious(om)
    for r in covered:
        r.getparent().remove(r)


done = {}
paras = [p for p in doc.paragraphs if p.style.name != "Caption" and not p.style.name.lower().startswith("toc")]
for key, items in FORMULAS:
    for p in paras:
        while True:
            text = "".join(r.text for r in p.runs)
            # khong thay ben trong tu khac (vd. s_d trong labels_data_set_iv.txt)
            m = re.search(r"(?<![A-Za-z])" + re.escape(key) + r"(?![A-Za-z])", text)
            if not m:
                break
            i = m.start()
            if items is None:                                   # chi doi phan d_i
                put_math(p, i + len("dilation "), i + len(key), [sub(R("d"), R("i"))])
            else:
                put_math(p, i, i + len(key), items)
            done[key] = done.get(key, 0) + 1
print("cong thuc:", done)
print("khong tim thay:", [k for k, _ in FORMULAS if k not in done])
doc.save(sys.argv[2])
print("saved", sys.argv[2])
