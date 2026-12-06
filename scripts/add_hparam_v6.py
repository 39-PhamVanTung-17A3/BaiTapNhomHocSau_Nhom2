# -*- coding: utf-8 -*-
"""Viet lai phan sieu tham so theo cau truc: ly thuyet (muc 2.7 moi) + muc 4.2 chia 5 tieu muc
(cau hinh chung, tac dung, co so tung gia tri, lich LR thuc te kem Hinh 4.2 moi, nguyen tac doi chieu cong bang).
Danh so lai: muc 2.7 -> 2.8; Hinh 4.2-4.4 -> 4.3-4.5. Them tai lieu [18]-[20].
Chay: python scripts/add_hparam_v6.py "<vao.docx>" "<ra.docx>"   (khong sua file vao)
Can chay truoc: python scripts/make_lr_schedule_figure.py"""
import copy, json, re, sys
from xml.sax.saxutils import escape
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.shared import Cm, Pt

sys.stdout.reconfigure(encoding="utf-8")
SRC, DST = sys.argv[1], sys.argv[2]
assert SRC != DST
FIG = "results/report_figures/vi/lr_schedule.png"
ST = json.load(open("results/report_figures/lr_schedule_stats.json", encoding="utf-8"))
assert ST["n_runs"] == 240 and ST["best_median"] == 20 and ST["stop_median"] == 40
assert ST["stop_min"] == 21 and ST["stop_max"] == 81 and ST["best_max"] == 61 and ST["channel_transformer_best_max"] == 7
assert round(ST["frac_best_le_30"] * 100) == 77

doc = Document(SRC)
body = doc.element.body
FONT = "Times New Roman"
P = lambda: list(doc.paragraphs)
assert not any(p.text.startswith("2.7. Tối ưu hóa") for p in P()), "da co phan nay"


def find(start, exact=False):
    hits = [p for p in P() if not p.style.name.lower().startswith("toc")
            and (p.text.strip() == start if exact else p.text.strip().startswith(start))]
    assert len(hits) == 1, (start, len(hits))
    return hits[0]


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


def runs(p, text, size=None):
    """**dam**, *nghieng*, _{chi so duoi}, ^{chi so tren}"""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})", text):
        if not part:
            continue
        if part.startswith("**") and len(part) > 4:
            set_font(p.add_run(part[2:-2]), size, bold=True)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            set_font(p.add_run(part[1:-1]), size, italic=True)
        elif part[:2] in ("_{", "^{"):
            r = p.add_run(part[2:-1]); set_font(r, size)
            if part[0] == "_": r.font.subscript = True
            else: r.font.superscript = True
        else:
            set_font(p.add_run(part), size)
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


def replace_text(p, old, new):
    i = p.text.find(old); assert i >= 0, (old, p.text[:60])
    replace_span(p, i, i + len(old), new)


# ------------------------------------------------ 1. danh so lai Hinh 4.2-4.4 -> 4.3-4.5 (truoc khi chen hinh moi)
pat = re.compile(r"Hình 4\.(\d+)")
sub = lambda m: f"Hình 4.{int(m[1]) + 1 if int(m[1]) >= 2 else int(m[1])}"
paras = P() + [p for t in doc.tables for r in t.rows for c in r.cells for p in c.paragraphs]
for p in paras:
    if p.style.name.lower().startswith("toc"):
        continue
    for m in reversed(list(pat.finditer(p.text))):
        if sub(m) != m[0]:
            replace_span(p, m.start(), m.end(), sub(m))
for p in P():
    its = list(p._p.iter(qn("w:instrText")))
    full = "".join(i.text or "" for i in its)
    if " TC " in full and pat.search(full):
        its[0].text = pat.sub(sub, full)
        for i in its[1:]:
            i.text = ""

# ------------------------------------------------ 2. cong cu tao noi dung
H2 = find("2.6. Các khái niệm huấn luyện và đánh giá", exact=True)
H3 = find("2.2.1. Tích chập một chiều và FCN", exact=True)


def heading(proto, text):
    e = copy.deepcopy(proto._p)
    rs = e.findall(qn("w:r"))
    for r in rs[1:]:
        e.remove(r)
    for t in rs[0].findall(qn("w:t"))[1:]:
        rs[0].remove(t)
    t = rs[0].find(qn("w:t")); t.text = text; t.set(qn("xml:space"), "preserve")
    body.insert(len(body) - 1, e)


def new_p(text, indent=True):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Cm(1)
    return runs(p, text)


def caption(label, text, kind):
    p = doc.add_paragraph(style="Caption")
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(8)
    r = p.add_run(f"{label}. "); r.bold = True
    p.add_run(text)
    def run(child):
        r = OxmlElement("w:r"); r.append(child); p._p.append(r)
    def char(k):
        c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), k); run(c)
    char("begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve")
    i.text = f' TC "{label}. {text}" \\f {kind} \\l 1 '; run(i)
    char("end")


def figure(path, width_cm=14.5):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.first_line_indent = Cm(0)
    p.add_run().add_picture(path, width=Cm(width_cm))


# ---- OMML (cong thuc Word)
RPR = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
def mr(t, plain=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return f'<m:r>{sty}{RPR}<m:t xml:space="preserve">{escape(t)}</m:t></m:r>'
def msub(b, s): return f"<m:sSub><m:e>{b}</m:e><m:sub>{s}</m:sub></m:sSub>"
def msubsup(b, s, u): return f"<m:sSubSup><m:e>{b}</m:e><m:sub>{s}</m:sub><m:sup>{u}</m:sup></m:sSubSup>"
def mfrac(n, d): return f"<m:f><m:num>{n}</m:num><m:den>{d}</m:den></m:f>"
def mrad(e): return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{e}</m:e></m:rad>'
def mparen(e): return f"<m:d><m:e>{e}</m:e></m:d>"
def mhat(e): return f'<m:acc><m:accPr><m:chr m:val="&#770;"/></m:accPr><m:e>{e}</m:e></m:acc>'
def mfunc(name, arg): return f"<m:func><m:fName>{mr(name, True)}</m:fName><m:e>{arg}</m:e></m:func>"
SP = mr(" ", True)


def equation(omml, number):
    # bang 3 o khong vien: [trong | cong thuc dang hien thi | so thu tu can phai]
    W = [1.5, 13.0, 1.5]
    t = doc.add_table(rows=1, cols=3); t.autofit = False
    tblPr = t._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)
    for gcol, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), W):
        gcol.set(qn("w:w"), str(int(Cm(w).twips)))
    for c, w in zip(t.rows[0].cells, W):
        tcw = c._tc.get_or_add_tcPr().get_or_add_tcW(); tcw.set(qn("w:w"), str(int(Cm(w).twips))); tcw.set(qn("w:type"), "dxa")
        c.vertical_alignment = 1  # center
        q = c.paragraphs[0].paragraph_format
        q.first_line_indent = Cm(0); q.space_before = Pt(2); q.space_after = Pt(2)
    mid, right = t.rows[0].cells[1].paragraphs[0], t.rows[0].cells[2].paragraphs[0]
    mid.alignment = WD_ALIGN_PARAGRAPH.CENTER
    mid._p.append(parse_xml(f"<m:oMathPara {nsdecls('m', 'w')}><m:oMath>{omml}</m:oMath></m:oMathPara>"))
    right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_font(right.add_run(f"({number})"))


def insert_before(anchor, build):
    n0 = len(body) - 1
    build()
    for e in list(body)[n0:-1]:
        anchor._p.addprevious(e)


def remove(p):
    p._p.getparent().remove(p._p)


# ------------------------------------------------ 3. Chuong 2: muc 2.7 moi, 2.7 cu -> 2.8
m_t, v_t, g_t = msub(mr("m"), mr("t")), msub(mr("v"), mr("t")), msub(mr("g"), mr("t"))
b1, b2 = msub(mr("β"), mr("1")), msub(mr("β"), mr("2"))
EQ1 = (m_t + mr("=") + b1 + msub(mr("m"), mr("t−1")) + mr("+") + mparen(mr("1−") + b1) + g_t + mr(",", True) + SP
       + v_t + mr("=") + b2 + msub(mr("v"), mr("t−1")) + mr("+") + mparen(mr("1−") + b2) + msubsup(mr("g"), mr("t"), mr("2")))
EQ2 = (msub(mr("θ"), mr("t")) + mr("=") + msub(mr("θ"), mr("t−1")) + mr("−") + msub(mr("η"), mr("t"))
       + mparen(mfrac(msub(mhat(mr("m")), mr("t")), mrad(msub(mhat(mr("v")), mr("t"))) + mr("+ε"))
                + mr("+λ") + msub(mr("θ"), mr("t−1"))))
EQ3 = (mr("η") + mparen(mr("e")) + mr("=") + msub(mr("η"), mr("0")) + mr("·")
       + mfrac(mr("1+") + mfunc("cos", mparen(mfrac(mr("πe"), mr("T")))), mr("2")) + mr(",", True) + SP
       + mr("e=0, 1, …, T"))

old27 = find("2.7. Cách đọc các đại lượng thống kê", exact=True)


def build_ch2():
    heading(H2, "2.7. Tối ưu hóa với AdamW và lịch learning rate")
    heading(H3, "2.7.1. AdamW, weight decay và gradient clipping")
    new_p("Huấn luyện là quá trình cập nhật trọng số θ để giảm hàm mất mát trên từng mini-batch. Gọi *g*_{t} là gradient "
          "của hàm mất mát theo θ ở bước *t*. Adam [19] không dùng trực tiếp *g*_{t} mà giữ hai trung bình trượt: *m*_{t} "
          "ước lượng hướng trung bình của gradient, *v*_{t} ước lượng độ lớn bình phương của gradient:")
    equation(EQ1, "2.1")
    new_p("β_{1} = 0,9 và β_{2} = 0,999 là hệ số làm trơn (giá trị mặc định của PyTorch). Sau khi hiệu chỉnh độ lệch ở các "
          "bước đầu, *m̂*_{t} = *m*_{t}/(1 − β_{1}^{t}) và *v̂*_{t} = *v*_{t}/(1 − β_{2}^{t}), AdamW [10] cập nhật trọng số theo:")
    equation(EQ2, "2.2")
    new_p("Trong đó η_{t} là learning rate ở bước *t*, ε = 10^{−8} tránh chia cho 0 và λ là hệ số weight decay. Phép chia "
          "cho căn của *v̂*_{t} làm mỗi trọng số có độ dài bước riêng: trọng số có gradient lớn và dao động mạnh được cập "
          "nhật thận trọng hơn. Adam gốc cộng λθ vào gradient, nên số hạng này cũng bị chia cho căn của *v̂*_{t} và mức "
          "điều chuẩn khác nhau giữa các trọng số. AdamW tách riêng số hạng weight decay, trừ trực tiếp η_{t}λθ khỏi trọng "
          "số, nên mức kéo trọng số về 0 không phụ thuộc độ lớn gradient. Như vậy learning rate quyết định độ dài bước, "
          "còn weight decay quyết định mức điều chuẩn; đây là hai siêu tham số chính của bộ tối ưu.")
    new_p("Với mạng hồi quy, gradient có thể tăng đột ngột khi lan truyền ngược qua nhiều bước thời gian (bùng nổ "
          "gradient) [20]. Gradient clipping giới hạn chuẩn L2 của toàn bộ vector gradient trước khi cập nhật: nếu "
          "‖*g*‖ lớn hơn ngưỡng *c* thì *g* được nhân với *c*/‖*g*‖. Hướng cập nhật giữ nguyên, chỉ độ dài bị chặn.")
    heading(H3, "2.7.2. Cosine annealing và dừng sớm")
    new_p("Learning rate lớn giúp mô hình tiến nhanh ở đầu quá trình học, nhưng khi đã gần điểm tối ưu, bước quá lớn làm "
          "trọng số dao động quanh điểm đó. Cosine annealing [18] giảm learning rate theo nửa chu kỳ cosine:")
    equation(EQ3, "2.3")
    new_p("Trong đó *e* là số epoch đã hoàn thành, η_{0} là learning rate ban đầu và *T* là độ dài chu kỳ (tham số "
          "T_max trong PyTorch). Learning rate giảm chậm ở đầu, nhanh ở giữa, lại chậm ở cuối và về 0 khi *e* = *T*. "
          "Nhóm dùng một chu kỳ duy nhất, không khởi động lại (warm restart) và không có giai đoạn warmup.")
    new_p("Dừng sớm theo dõi kết quả trên tập validation sau mỗi epoch và dừng khi kết quả không cải thiện trong *p* epoch "
          "liên tiếp (patience). Trọng số dùng để đánh giá là trọng số ở epoch tốt nhất, không phải ở epoch cuối. Vì vậy "
          "số epoch tối đa chỉ là giới hạn trên; số epoch thực tế do dữ liệu và mô hình quyết định. Khi dùng cùng cosine "
          "annealing, nếu dừng sớm xảy ra trước khi *e* đạt *T* thì learning rate chưa giảm hết. Mục 4.2.4 kiểm tra điều "
          "này trên các lượt chạy thật.")
    heading(H3, "2.7.3. Ngân sách huấn luyện")
    new_p("Một epoch là một lượt duyệt hết tập train, mỗi bước cập nhật dùng một mini-batch. Với *N* mẫu train và batch "
          "size *B*, một epoch có ⌈*N*/*B*⌉ bước. Trên bản 1000 Hz, *N* = 252 và *B* = 16 cho 16 bước mỗi epoch (15 batch "
          "đủ 16 mẫu và một batch 12 mẫu), tức tối đa 1.600 bước trong 100 epoch. Trên bản .ts, *B* = 32 cho 8 bước mỗi "
          "epoch.")
    new_p("Giữ cùng batch size và cùng số epoch tối đa giúp các mô hình có cùng số cơ hội cập nhật trọng số. Tuy nhiên chi "
          "phí của một bước khác nhau giữa các kiến trúc: một bước của BiLSTM trên 500 bước thời gian tốn hơn nhiều so với "
          "một bước của FCN. Vì vậy ngân sách tính theo epoch không đồng nghĩa với ngân sách theo thời gian. Ngoài ra, một "
          "cấu hình dùng chung chưa chắc là cấu hình tốt nhất cho từng kiến trúc; kết luận của báo cáo là kết luận dưới "
          "ngân sách và cấu hình chung này (mục 4.2.5).")


insert_before(old27, build_ch2)
replace_text(old27, "2.7. ", "2.8. ")

# ------------------------------------------------ 4. Muc 4.2
h42 = find("4.2. Quy trình huấn luyện", exact=True)
h42.runs[-1].text += " và lựa chọn siêu tham số"

cap43 = find("Bảng 4.3. Cấu hình huấn luyện dùng chung")
insert_before(cap43, lambda: (
    heading(H3, "4.2.1. Cấu hình huấn luyện dùng chung"),
    new_p("Mọi mô hình học sâu được huấn luyện bằng cùng một hàm (run_one trong src/train.py) với các giá trị trong "
          "Bảng 4.3. Các giá trị này lấy từ DEFAULTS trong src/train.py và các tệp cấu hình configs/1000hz_*.json. Ý nghĩa "
          "của từng siêu tham số được trình bày ở mục 2.7.")))

old291 = find("Để so sánh công bằng, nhóm cho tất cả mô hình")
insert_before(old291, lambda: new_p(
    "Bảng 4.3 chỉ liệt kê giá trị. Cơ sở chọn từng giá trị được trình bày ở mục 4.2.3. Lý do dùng chung một cấu hình thay "
    "vì chỉnh riêng cho từng mô hình, cùng hệ quả của lựa chọn này, được trình bày ở mục 4.2.5."))
remove(old291)

old292 = find("Lý do của quy trình huấn luyện.", exact=True)
insert_before(old292, lambda: (
    heading(H3, "4.2.2. Tác dụng của các lựa chọn trong quy trình"),
    new_p("Bảng 4.4 giải thích tác dụng của từng lựa chọn trong quy trình ở Bảng 4.3.")))
remove(old292)

p295 = find("Lựa chọn siêu tham số. Nhóm không tìm kiếm")
insert_before(p295, lambda: heading(H3, "4.2.3. Cơ sở lựa chọn từng siêu tham số"))
replace_text(p295, "Lựa chọn siêu tham số. ", "")
for r in p295.runs:
    r.bold = None

# trich dan moi trong Bang 4.5
t45 = next(t for t in doc.tables if t.rows[0].cells[0].text == "Siêu tham số" and len(t.rows[0].cells) == 3)
cell = lambda name: next(r.cells[2] for r in t45.rows if r.cells[0].text == name)
replace_text(cell("Bộ tối ưu, learning rate").paragraphs[0], "Adam/AdamW trong PyTorch [11]", "Adam [19] và AdamW trong PyTorch [11]")
replace_text(cell("Lịch learning rate").paragraphs[0], "ngoài số epoch", "ngoài số epoch [18]")
replace_text(cell("Gradient clipping").paragraphs[0], "với mạng hồi quy", "với mạng hồi quy [20]")
# hang nhom "Kien truc" khong bi tach khoi hang ngay sau no khi sang trang
for r in t45.rows:
    if r.cells[0].text == "Kiến trúc":
        r.cells[0].paragraphs[0].paragraph_format.keep_with_next = True

p298 = find("Nhóm không tinh chỉnh vì ba lý do.")
pct = round(ST["frac_best_le_30"] * 100)


def build_424():
    heading(H3, "4.2.4. Lịch learning rate trong các lượt chạy thực tế")
    new_p("Hình 4.2 vẽ lại lịch learning rate theo đúng công thức (2.3) mà CosineAnnealingLR sử dụng trong mã nguồn "
          "(η_{0} = 10^{−3}, *T* = 100, learning rate về 0 ở cuối chu kỳ). Phần dưới của hình là epoch tốt nhất và epoch dừng của "
          "240 lượt chạy không trùng lặp trên bản 1000 Hz: 4 mô hình × 5 độ dài của Thí nghiệm D (gồm cả L = 500 dùng ở "
          "Thí nghiệm A) và FCN, CNN-CI, BiLSTM-CI, Channel-Transformer của Thí nghiệm A, mỗi cấu hình 10 seed.")
    new_p(f"Dừng sớm diễn ra sớm hơn nhiều so với độ dài chu kỳ. Epoch dừng có trung vị {ST['stop_median']:.0f} "
          f"(từ {ST['stop_min']} đến {ST['stop_max']}), epoch tốt nhất có trung vị {ST['best_median']:.0f} (từ "
          f"{ST['best_min']} đến {ST['best_max']}; {pct}% số lượt không quá epoch 30). Ở epoch 20, learning rate vẫn còn "
          f"0,91 × 10^{{−3}}, tức 91% giá trị ban đầu; ở epoch 40 còn 0,67 × 10^{{−3}}. Như vậy ở phần lớn lượt chạy, "
          "checkpoint được chọn khi learning rate gần như chưa giảm, và cosine annealing chỉ có tác dụng rõ ở số ít lượt "
          "chạy dài. Nguyên nhân là *T* = 100 được đặt theo số epoch tối đa chứ không theo số epoch thực tế. Một chu kỳ "
          "ngắn hơn (ví dụ *T* = 40) sẽ làm learning rate giảm trong khoảng mô hình còn học, nhưng nhóm chưa thử cấu hình này.")
    figure(FIG)
    caption("Hình 4.2", "Lịch learning rate theo công thức (2.3) và phân bố epoch tốt nhất, epoch dừng của 240 lượt chạy "
            "trên bản 1000 Hz", "h")
    new_p(f"Channel-Transformer là trường hợp đáng chú ý: ở cả 10 seed, epoch tốt nhất không quá "
          f"{ST['channel_transformer_best_max']}. Validation accuracy đạt đỉnh rất sớm rồi không cải thiện trong 20 epoch "
          "tiếp theo. Có thể mô hình quá khớp rất nhanh, hoặc learning rate 10^{−3} dùng chung chưa phù hợp với mô hình này; "
          "nhóm chưa kiểm tra nguyên nhân. Đây là một ví dụ cụ thể cho hạn chế nêu ở mục 4.2.5.")
    heading(H3, "4.2.5. Nguyên tắc đối chiếu công bằng")


insert_before(p298, build_424)

# ------------------------------------------------ 5. Tai lieu tham khao [18]-[20]
r17 = find("[17]")
REFS = [
    "[18]\tI. Loshchilov and F. Hutter, “SGDR: Stochastic gradient descent with warm restarts,” in International "
    "Conference on Learning Representations (ICLR), 2017.",
    "[19]\tD. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in International Conference on Learning "
    "Representations (ICLR), 2015.",
    "[20]\tR. Pascanu, T. Mikolov, and Y. Bengio, “On the difficulty of training recurrent neural networks,” in Proc. "
    "International Conference on Machine Learning (ICML), 2013.",
]
prev = r17._p
for txt in REFS:
    e = copy.deepcopy(r17._p)
    rs = e.findall(qn("w:r"))
    for r in rs[1:]:
        e.remove(r)
    for c in list(rs[0]):
        if c.tag != qn("w:rPr"):
            rs[0].remove(c)
    lab, rest = txt.split("\t")
    for kind, val in (("t", lab), ("tab", None), ("t", rest)):
        c = OxmlElement(f"w:{kind}")
        if val is not None:
            c.text = val; c.set(qn("xml:space"), "preserve")
        rs[0].append(c)
    prev.addnext(e); prev = e

doc.save(DST)

# ------------------------------------------------ 6. kiem tra
d2 = Document(DST)
def instr(p): return "".join(i.text or "" for i in p._p.iter(qn("w:instrText")))
caps = [p for p in d2.paragraphs if p.style.name == "Caption"]
print("Hinh ch4:", [re.match(r"Hình 4\.\d+", p.text)[0] for p in caps if p.text.startswith("Hình 4.")])
print("TC hinh ch4:", [re.search(r"Hình 4\.\d+", instr(p))[0] for p in caps if p.text.startswith("Hình 4.")])
print("Bang ch4:", [re.match(r"Bảng 4\.\d+", p.text)[0] for p in caps if p.text.startswith("Bảng 4.")])
print("Headings:")
for p in d2.paragraphs:
    if p.style.name.startswith("Heading") and re.match(r"(2\.[5-8]|4\.[1-3])", p.text):
        print("  ", p.style.name, "|", p.text)
print("Refs:", [p.text[:5] for p in d2.paragraphs if re.match(r"\[\d+\]", p.text)][-5:])
print("so oMath:", len(d2.element.body.findall(".//" + qn("m:oMath"))))
print("saved", DST)
