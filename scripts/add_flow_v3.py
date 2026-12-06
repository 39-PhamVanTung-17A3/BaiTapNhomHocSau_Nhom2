# -*- coding: utf-8 -*-
"""Them 5 phan giai thich vao ban v2 (da duoc sua tay), luu thanh ban v3. Khong sua file v2.
Chay: python scripts/add_flow_v3.py [duong_dan_v2]"""
import ast, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph
from docx.text.run import Run

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "BaoCao_BTL_Chu_de_5_Nhom02_MoRong_v2.docx"
FONT = "Times New Roman"

_tree = ast.parse((ROOT / "scripts/build_report_docx.py").read_text(encoding="utf-8"))
_keep = {"set_font", "runs", "P", "B", "H", "shade", "table", "figure"}
exec(compile(ast.Module([n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name in _keep], []), "helpers", "exec"))


def caption(kind, text):
    p = doc.add_paragraph(style="Caption")
    if kind == "Bảng":
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"{kind} @. "); set_font(r, 12, bold=True, italic=True)
    r = p.add_run(text); set_font(r, 12, italic=True)


def flow_figure(path):
    plt.rcParams.update({"font.family": "Times New Roman"})
    steps = [("1. Dữ liệu", "BCI II Data set IV, 1000 Hz\ntrain 316 mẫu, test 100 mẫu, kích thước 28 × 500"),
             ("2. Chia tập", "316 mẫu train → 252 train + 64 validation\n(phân tầng theo nhãn, cố định split_seed = 0)"),
             ("3. Tiền xử lý", "Đổi độ dài nếu cần (Thí nghiệm D)\nz-score theo kênh, tham số tính trên 252 mẫu train"),
             ("4. Huấn luyện", "Học trên train, sau mỗi epoch đo trên validation\ndừng sớm, giữ trọng số tốt nhất; lặp 10 seed"),
             ("5. Đánh giá", "Chấm trên 100 mẫu test: accuracy, macro-F1, chi phí\nnhiễu loạn đầu vào, trích attention, phân tích lỗi"),
             ("6. Kết luận", "Mean ± SD, kiểm định t ghép cặp, McNemar\ntrả lời Q1 và Q2 kèm hạn chế")]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_xlim(0, 10); ax.set_ylim(0, len(steps) * 1.5); ax.axis("off")
    for i, (title, text) in enumerate(steps):
        y = (len(steps) - 1 - i) * 1.5 + 0.35
        ax.add_patch(FancyBboxPatch((0.2, y), 9.6, 1.0, boxstyle="round,pad=0.05", fc="#D9E2F3" if i % 2 == 0 else "#EEF2FA", ec="#2F5597"))
        ax.text(0.5, y + 0.5, title, va="center", fontsize=13, fontweight="bold")
        ax.text(3.2, y + 0.5, text, va="center", fontsize=11, linespacing=1.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(5, y - 0.43), xytext=(5, y - 0.07), arrowprops=dict(arrowstyle="-|>", color="#2F5597", lw=1.5))
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


flow_figure(ROOT / "results/report_figures/pipeline_flow.png")


def replace_span(p, start, end, new):
    """Thay ky tu [start, end) cua doan van, ke ca khi nam tren nhieu run."""
    pos, done = 0, False
    for r in p.runs:
        t = r.text; a, b = pos, pos + len(t); pos = b
        if b <= start or a >= end:
            continue
        left = t[:max(0, start - a)]
        right = t[end - a:] if end < b else ""
        r.text = left + ("" if done else new) + right
        done = True


def build(mark):
    global doc
    doc = Document(SRC)
    body = doc.element.body
    touched = []

    def find(prefix, style):
        for p in doc.paragraphs:
            if p.style.name == style and p.text.strip().startswith(prefix):
                return p
        raise KeyError(prefix)

    def insert_before(anchor, fn):
        n = len(body) - 1
        fn()
        new = list(body)[n:-1]
        for e in new:
            anchor.addprevious(e)
        touched.extend(new)

    def page_anchor(heading):
        """Doan ngat trang dung ngay truoc tieu de chuong (neu co)."""
        h = find(heading, "Heading 1")._p
        prev = h.getprevious()
        while prev is not None and prev.tag == qn("w:p"):
            if any(b.get(qn("w:type")) == "page" for b in prev.iter(qn("w:br"))):
                return prev
            if "".join(t.text or "" for t in prev.iter(qn("w:t"))).strip():
                break
            prev = prev.getprevious()
        return h

    # ---- sua vi tri muc 6.4 (dang nam sau chuong 7)
    start = find("6.4.", "Heading 2")._p
    stop = page_anchor("TÀI LIỆU THAM KHẢO")
    block, e = [], start
    while e is not None and e is not stop and e.tag != qn("w:sectPr"):
        block.append(e); e = e.getnext()
    anchor = page_anchor("CHƯƠNG 7.")
    for e in block:
        anchor.addprevious(e)
    touched.append(start)

    # ---- phan 1: so do quy trinh
    def part1():
        P("Hình dưới đây tóm tắt toàn bộ quy trình. Thứ tự các bước có chủ đích: **chia tập trước, chuẩn hóa sau** để thống "
          "kê chuẩn hóa không chứa thông tin của validation và test; **chọn mô hình bằng validation, chấm bằng test** để "
          "điểm cuối không bị dùng cho việc lựa chọn; **lặp nhiều seed trước khi so sánh** để không kết luận từ một lượt "
          "chạy may mắn. Các mục sau trình bày chi tiết từng bước.")
        figure("results/report_figures/pipeline_flow.png", 15, "Quy trình thực hiện của đề tài")
    insert_before(find("4.1.", "Heading 2")._p, part1)

    # ---- phan 3: ly do chon mo hinh
    def part3():
        P("**Lý do chọn các mô hình.** Mỗi mô hình được đưa vào để phục vụ một phép so sánh cụ thể:", indent=False)
        table(["Mô hình", "Vì sao đưa vào", "So sánh với"],
              [["FCN", "Đại diện CNN đơn giản, ít tham số, làm mốc cơ sở", "Các mô hình còn lại (Q1)"],
               ["TCN", "CNN có trường tiếp nhận dài hơn nhờ dilation", "BiLSTM khi độ dài thay đổi (Q1, Q2)"],
               ["BiLSTM", "Đại diện kiến trúc hồi quy, đọc chuỗi theo hai chiều", "FCN, TCN (Q1)"],
               ["CNN-CI", "Giống FCN về cấu trúc thời gian nhưng không trộn kênh", "FCN (cross-channel)"],
               ["BiLSTM-CI", "Giống BiLSTM nhưng đọc từng kênh riêng", "BiLSTM (cross-channel)"],
               ["Transformer", "Đại diện attention theo thời gian", "Bản bỏ attention (Q2)"],
               ["Transformer bỏ attention", "Đối chứng: giữ cách tạo patch, bỏ trao đổi giữa các patch", "Transformer (Q2)"],
               ["Channel-Transformer", "Cho attention giữa các kênh và quan sát được ma trận 28 × 28", "Đối chiếu với C3/C4"]],
              [4.0, 7.8, 4.2], "Vai trò của từng mô hình trong thiết kế so sánh", size=11)
        P("Trong hai cặp trộn kênh – kênh độc lập, số tham số được giữ gần bằng nhau để chênh lệch accuracy khó bị quy cho "
          "việc một mô hình lớn hơn mô hình kia. Cặp Transformer – bỏ attention **không** cân bằng tham số (121.410 so với "
          "34.818), và hai mô hình còn khác nhau về mã hóa vị trí và phần đầu ra, nên chênh lệch giữa chúng không chỉ phản "
          "ánh riêng self-attention.")
    insert_before(find("4.2.", "Heading 2")._p, part3)

    # ---- phan 4: ly do cua quy trinh huan luyen
    def part4():
        P("**Lý do của quy trình huấn luyện.**", indent=False)
        table(["Lựa chọn", "Tác dụng"],
              [["Tách riêng validation", "Cần dữ liệu ngoài train để biết lúc nào mô hình bắt đầu học thuộc, mà không đụng tới test"],
               ["Chia phân tầng, cố định cách chia", "Giữ tỉ lệ hai lớp; mọi mô hình học và được chọn trên cùng dữ liệu"],
               ["Chọn epoch tốt nhất theo validation", "Trọng số ở epoch cuối có thể đã quá khớp"],
               ["Dừng sớm, patience 20", "Dừng khi validation không cải thiện lâu, tiết kiệm thời gian và hạn chế quá khớp"],
               ["10 seed", "Đo được độ dao động giữa các lần huấn luyện và cho phép kiểm định"],
               ["AdamW, weight decay", "Tối ưu với tốc độ học thích nghi; weight decay kìm trọng số quá lớn"],
               ["Cosine annealing", "Giảm dần learning rate để cập nhật nhỏ hơn về cuối"],
               ["Gradient clipping", "Chặn các bước cập nhật quá lớn, hữu ích với mạng hồi quy"],
               ["Cross-entropy", "Hàm mất mát chuẩn cho bài toán phân loại"],
               ["Dùng chung siêu tham số", "Không mô hình nào được ưu ái tinh chỉnh nhiều hơn"]],
              [5.0, 11.0], "Tác dụng của các lựa chọn trong quy trình huấn luyện", size=11)
        P("Các giá trị cụ thể (learning rate 10⁻³, weight decay 0,01, patience 20, patch 10 bước) là cấu hình cố định của "
          "đề tài; nhóm không khảo sát các giá trị khác, nên không khẳng định đây là lựa chọn tối ưu.")
    insert_before(find("4.3.", "Heading 2")._p, part4)

    # ---- phan 2: cau hoi -> thi nghiem
    def part2():
        P("Hai câu hỏi nghiên cứu được tách thành các câu hỏi nhỏ, mỗi câu ứng với một thí nghiệm. Nguyên tắc chung là "
          "**thay đổi một yếu tố, giữ các yếu tố khác giống nhau nhất có thể**, rồi quan sát kết quả.")
        table(["Thí nghiệm", "Câu hỏi cần trả lời", "Yếu tố thay đổi", "Cách đọc kết quả"],
              [["A – Baseline", "Mô hình nào chính xác hơn, tốn kém hơn? (Q1)", "Kiến trúc", "So accuracy, SD, tham số, bộ nhớ"],
               ["B – Temporal", "Mô hình có dùng thứ tự thời gian không? (Q1)", "Thứ tự thời gian của test; trường tiếp nhận; số tầng", "Accuracy giảm: mô hình dựa vào yếu tố bị thay đổi"],
               ["C – Cross-channel", "Trộn thông tin giữa các kênh có ích không? (Q1)", "Trộn hay độc lập; xáo, bỏ kênh", "Chênh lệch giữa hai biến thể; mức giảm khi phá kênh"],
               ["D – Độ dài chuỗi", "Chuỗi dài hơn thì attention có cần không? (Q2)", "Độ dài L; có hay không có attention", "Attention có ích nếu hiệu dương và tăng theo L"],
               ["Phân tích lỗi", "Mô hình sai ở đâu, vì sao?", "Không huấn luyện thêm", "So nhóm mẫu khó với mẫu dễ; mang tính thăm dò"]],
              [3.0, 4.4, 4.0, 4.6], "Liên hệ giữa câu hỏi nghiên cứu và thí nghiệm", size=11)
    insert_before(find("4.3.1.", "Heading 3")._p, part2)

    # ---- phan 5: bang bang chung
    def part5():
        P("Trước khi thảo luận, bảng sau tóm tắt mỗi nhận định dựa trên số liệu nào và đáng tin đến đâu.")
        table(["Nhận định", "Bằng chứng", "Mức độ chắc chắn"],
              [["BiLSTM chính xác hơn FCN ở L = 500", "0,711 so với 0,674; p = 0,077", "Yếu: chưa đạt p < 0,05"],
               ["BiLSTM chính xác hơn TCN khi L ≤ 500", "+4,6 đến +7,2 pp; p chưa hiệu chỉnh ≤ 0,012", "Khá, xét qua seed trên cùng tập test"],
               ["Trộn kênh tốt hơn kênh độc lập", "+9,1 pp và +9,6 pp; p theo seed 0,0004 và 0,007; McNemar 0,17 và 0,39", "Ổn định qua seed; chưa chắc ở mức mẫu"],
               ["Họ BiLSTM dùng thứ tự thời gian", "Đảo thời gian: −13,6 pp (BiLSTM), −7,7 pp (BiLSTM-CI); p < 0,001", "Khá rõ đối với các mô hình đã huấn luyện"],
               ["CNN rẻ hơn BiLSTM", "29.954 so với 147.714 tham số; 60 so với 461 MB", "Rõ về tham số; bộ nhớ phụ thuộc thiết bị"],
               ["Attention không cải thiện accuracy", "Transformer − bỏ attention: −4,3 đến −0,1 pp; p (Holm) ≥ 0,057", "Không thấy lợi ích; chưa chứng minh hai mô hình tương đương"],
               ["Mẫu khó có chênh lệch C3 − C4 ngược lớp", "Mann–Whitney p (Holm) < 0,001", "Thăm dò: nhóm mẫu chọn từ chính lỗi trên test"]],
              [5.0, 6.4, 4.6], "Bằng chứng và mức độ chắc chắn của các nhận định", size=11)
    insert_before(find("6.1.", "Heading 2")._p, part5)

    # ---- chuong 4 bat dau o trang moi
    if page_anchor("CHƯƠNG 4.") is find("CHƯƠNG 4.", "Heading 1")._p:
        find("CHƯƠNG 4.", "Heading 1").paragraph_format.page_break_before = True

    # ---- danh lai so bang, hinh
    chap, count, mapping = None, {}, {}
    for el in body.iterchildren():
        if el.tag != qn("w:p"):
            continue
        p = Paragraph(el, doc._body)
        if p.style.name == "Heading 1":
            m = re.match(r"CHƯƠNG (\d+)", p.text.strip())
            chap = m.group(1) if m else ("PL" if p.text.strip().startswith("PHỤ LỤC") else chap)
        if p.style.name != "Caption":
            continue
        text = "".join(r.text for r in p.runs)
        m = re.match(r"\s*(Bảng|Hình)\s+(@|(?:\d+|PL)\.\d+)\.", text)
        if not m:
            print("! khong doc duoc chu thich:", text)
            continue
        kind, old = m[1], m[2]
        count[(chap, kind)] = count.get((chap, kind), 0) + 1
        new = f"{chap}.{count[(chap, kind)]}"
        if old != "@":
            mapping[(kind, old)] = new
        replace_span(p, m.start(2), m.end(2), new)
    for el in body.iter(qn("w:p")):
        p = Paragraph(el, doc._body)
        if p.style.name == "Caption" or p.style.name.lower().startswith("toc"):
            continue
        text = "".join(r.text for r in p.runs)
        for m in reversed(list(re.finditer(r"(Bảng|Hình) (\d+\.\d+)", text))):
            new = mapping.get((m[1], m[2]), m[2])
            if new != m[2]:
                replace_span(p, m.start(2), m.end(2), new)

    if mark:
        for el in touched:
            for r in el.iter(qn("w:r")):
                Run(r, None).font.highlight_color = WD_COLOR_INDEX.YELLOW
    out = ROOT / f"BaoCao_BTL_Chu_de_5_Nhom02_MoRong_v3{'_DanhDau' if mark else ''}.docx"
    doc.save(out)
    print("saved", out.name, "| doi so:", {f"{k} {o}": n for (k, o), n in mapping.items() if o != n})


for mark in (False, True):
    build(mark)
