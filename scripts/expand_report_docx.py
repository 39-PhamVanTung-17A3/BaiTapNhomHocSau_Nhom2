# -*- coding: utf-8 -*-
"""Tao ban mo rong cua bao cao tu file Word hien co (khong sua file goc).
Chay o thu muc goc: python scripts/expand_report_docx.py
Sinh 2 file: *_MoRong.docx (sach) va *_MoRong_DanhDau.docx (to vang phan them/sua)."""
import ast, json, re
from pathlib import Path
import numpy as np
from scipy import stats
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "BaoCao_BTL_Chu_de_5_Nhom02.docx"
FONT = "Times New Roman"

# lay lai cac ham dinh dang tu script dung bao cao goc
_tree = ast.parse((ROOT / "scripts/build_report_docx.py").read_text(encoding="utf-8"))
_keep = {"set_font", "runs", "P", "B", "H", "shade", "table", "figure"}
exec(compile(ast.Module([n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name in _keep], []), "helpers", "exec"))


def caption(kind, text):
    """So hieu duoc danh lai o cuoi (dau @)."""
    p = doc.add_paragraph(style="Caption")
    if kind == "Bảng":
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"{kind} @. "); set_font(r, 12, bold=True, italic=True)
    r = p.add_run(text); set_font(r, 12, italic=True)


G = "results_gpu_verified/Q2_1000hz/"
MODELS = [("FCN", G + "fcn_1000hz_gpu_verified"), ("CNN-CI", G + "cnn_ci_1000hz_gpu_verified"),
          ("TCN", "results_gpu_verified/Q2_length_sweep/tcn_L500"), ("BiLSTM", G + "lstm_1000hz_gpu_verified"),
          ("BiLSTM-CI", "results/Q2_1000hz/lstm_ci_1000hz"), ("Transformer", G + "transformer_1000hz_gpu_verified"),
          ("Bỏ attention", G + "transformer_no_attention_1000hz_gpu_verified"),
          ("Channel-Transf.", G + "transformer_channel_1000hz_gpu_verified")]


def load(folder):
    return [json.load(open(ROOT / folder / f"seed{s}.json", encoding="utf-8-sig")) for s in range(10)]


def vn(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


RES = {n: load(f) for n, f in MODELS}


def col(n, k):
    return np.array([r[k] for r in RES[n]], float)


def build(mark):
    global doc
    doc = Document(SRC)
    body = doc.element.body
    touched = []

    def find(prefix, style=None):
        for p in doc.paragraphs:
            if p.text.strip().startswith(prefix) and not p.style.name.lower().startswith("toc") \
                    and (style is None or p.style.name == style):
                return p
        raise KeyError(prefix)

    def insert_before(anchor, fn):
        n = len(body) - 1                       # phan tu cuoi la sectPr
        fn()
        new = list(body)[n:-1]
        for e in new:
            anchor.addprevious(e)
        touched.extend(new)

    def chapter_end(next_heading, style="Heading 1"):
        h = find(next_heading, style)._p
        prev = h.getprevious()
        while prev is not None and prev.tag == qn("w:p"):
            if any(b.get(qn("w:type")) == "page" for b in prev.iter(qn("w:br"))):
                return prev
            if "".join(t.text or "" for t in prev.iter(qn("w:t"))).strip():
                break
            prev = prev.getprevious()
        return h

    def after_heading(prefix, fn):
        insert_before(find(prefix)._p.getnext(), fn)

    def rewrite(prefix, text):
        p = find(prefix)
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        runs(p, text)
        touched.append(p._p)

    # ============ SUA CAC CAU CHUA KHOP VOI SO LIEU ============
    rewrite("BiLSTM là mô hình duy nhất phụ thuộc rõ",
            "**Họ BiLSTM phụ thuộc rõ vào thứ tự thời gian.** Với BiLSTM, đảo ngược thời gian làm giảm 13,6 pp, xáo khối "
            "giảm 8,1 pp và xáo toàn bộ giảm 5,4 pp (đều p < 0,001). BiLSTM-CI cũng giảm khi đảo ngược (−7,7 pp, p < 0,001) "
            "và xáo khối (−4,8 pp, p = 0,029), nhưng không giảm khi xáo toàn bộ. Việc đảo ngược gây hại nhiều hơn xáo ngẫu "
            "nhiên có thể liên quan tới cách BiLSTM tóm tắt chuỗi bằng trạng thái cuối của mỗi chiều; nhóm chưa kiểm tra "
            "riêng giả thuyết này.")
    rewrite("Transformer không giảm khi bị xáo thời gian",
            "**Transformer không giảm khi bị xáo thời gian**, thậm chí tăng 2,7 pp (không có ý nghĩa thống kê). Dù có mã hóa "
            "vị trí, mô hình chia chuỗi thành patch rồi lấy trung bình các token, và trong thí nghiệm này kết quả cho thấy nó "
            "gần như không dựa vào thứ tự thời gian.")
    rewrite("Trên bản 1000 Hz, BiLSTM cho accuracy cao nhất (0,711 ở 500",
            "Trên bản 1000 Hz, **BiLSTM cho accuracy cao nhất** (0,711 ở 500 bước; 0,734 ở 100–200 bước) và hơn TCN có ý nghĩa "
            "thống kê ở mọi độ dài từ 50 đến 500. So với FCN, BiLSTM hơn 3,7 pp nhưng chưa có ý nghĩa thống kê (p = 0,077). "
            "Họ BiLSTM cũng là họ duy nhất cho thấy rõ việc khai thác thứ tự thời gian (Thí nghiệm B).")
    rewrite("Ở cả hai họ, cross-channel",
            "Trong các phép thử đã làm, **tác động liên quan tới kênh lớn hơn tác động liên quan tới thứ tự thời gian**: bỏ "
            "trộn kênh làm giảm 9–10 pp, xáo kênh đưa mô hình về gần mức ngẫu nhiên, trong khi xáo thời gian hầu như không "
            "ảnh hưởng tới CNN. Cần đọc thận trọng: xáo kênh đồng thời phá danh tính điện cực (biến thể kênh độc lập cũng "
            "giảm), nên không đo riêng được quan hệ giữa các kênh.")
    rewrite("Trả lời Q1:",
            "**Trả lời Q1:** Với dữ liệu này, kiến trúc hồi quy (BiLSTM) cho accuracy cao hơn một chút khi L ≤ 500, nhưng lợi "
            "thế so với FCN không chắc chắn về mặt thống kê, trong khi chi phí cao hơn nhiều và kém ổn định ở L = 1000. Chênh "
            "lệch giữa trộn kênh và kênh độc lập (9–10 pp) lớn hơn chênh lệch giữa FCN và BiLSTM (3,7 pp). Nếu cần cân bằng "
            "độ chính xác, chi phí và độ ổn định, CNN là lựa chọn hợp lý; nếu ưu tiên accuracy ở độ dài vừa phải, BiLSTM nhỉnh hơn.")
    rewrite("Chỉ BiLSTM khai thác rõ thứ tự",
            "Họ BiLSTM khai thác rõ thứ tự thời gian; CNN và Transformer gần như không bị ảnh hưởng khi xáo thời gian.")
    rewrite("Các thí nghiệm trên bản 1000 Hz (A, C, D)",
            "Phần lớn số liệu trên bản 1000 Hz (Thí nghiệm A và D) được chạy lại trên GPU NVIDIA và lưu trong thư mục "
            "results_gpu_verified; BiLSTM-CI chạy trên NVIDIA GeForce RTX 4050 Laptop. Một số lượt nhiễu loạn (FCN, CNN-CI, "
            "Transformer) dùng checkpoint của các lượt chạy trước đó trong thư mục results. Với bản .ts, các lượt LSTM theo độ "
            "sâu đã được chạy lại trên GPU. Do các cấu hình không cùng chạy trên một máy, số liệu thời gian và bộ nhớ chỉ nên "
            "dùng để so sánh tương đối.")
    note = find("* p < 0,05 so với cột Gốc")
    for r in list(note.runs):
        r._r.getparent().remove(r._r)
    set_font(note.add_run("* p < 0,05 so với cột Gốc. FCN, CNN-CI và Transformer dùng lượt chạy trước đó nên cột Gốc "
                          "khác nhẹ so với bảng baseline."), 11, italic=True)
    touched.append(note._p)
    rewrite("Cross-channel dependency đóng vai trò quan trọng hơn",
            "Tác động liên quan tới kênh lớn hơn tác động liên quan tới thứ tự thời gian: với số tham số xấp xỉ nhau, trộn "
            "kênh hơn xử lý kênh độc lập khoảng 9–10 pp ở cả CNN và BiLSTM (nhất quán qua seed, chưa có ý nghĩa theo mẫu "
            "test); xáo kênh làm mô hình về gần mức ngẫu nhiên.")

    # ============ CHUONG 1 ============
    def c1():
        H("1.4. Bài toán qua cách diễn đạt đơn giản", 2)
        P("Có thể hình dung mỗi mẫu dữ liệu là một **bảng số gồm 28 hàng**. Mỗi hàng là tín hiệu của một điện cực trên da "
          "đầu, mỗi cột là một thời điểm. Bảng này được ghi ngay trước khi người tham gia gõ một phím. Nhiệm vụ của mô hình "
          "là đoán người đó sắp dùng **tay trái hay tay phải**. Vì chỉ có hai lớp gần cân bằng, đoán ngẫu nhiên đạt khoảng "
          "50% và mọi kết quả cần được so với mốc này.")
        table(["Khái niệm", "Cách hiểu đơn giản", "Ví dụ trong bài"],
              [["Temporal dependency", "Đọc dọc một hàng: giá trị trước và sau liên quan thế nào", "Điện thế tại C3 tăng dần trước khi gõ"],
               ["Cross-channel dependency", "So các hàng với nhau", "C3 (bán cầu trái) khác C4 (bán cầu phải)"],
               ["Trộn kênh", "Mô hình nhìn nhiều hàng cùng lúc ngay từ lớp đầu", "FCN, BiLSTM"],
               ["Kênh độc lập", "Mô hình đọc từng hàng riêng, chỉ gộp ở cuối", "CNN-CI, BiLSTM-CI"]],
              [4.2, 6.4, 5.4], "Các khái niệm cốt lõi của đề tài")
        H("1.5. Quá trình thực hiện", 2)
        P("Công việc được triển khai theo trình tự sau. Mỗi bước giải quyết một vấn đề nảy sinh từ bước trước.")
        table(["Bước", "Nội dung", "Lý do / kết quả"],
              [["1", "Xây dựng pipeline dùng chung: đọc dữ liệu, chia tập, chuẩn hóa, huấn luyện, lưu kết quả", "Mọi mô hình được đối xử như nhau"],
               ["2", "Chạy mô hình cơ sở trên bản .ts", "Accuracy gần mức ngẫu nhiên"],
               ["3", "Đối chiếu bản .ts với bản gốc 1000 Hz", "Chỉ một số ít kênh trùng khớp; chưa xác minh được quan hệ giữa hai bản"],
               ["4", "Rà soát mã nguồn, bổ sung kiểm định thống kê", "Giảm nguy cơ dùng nhầm kết quả và kết luận quá mức"],
               ["5", "Bổ sung TCN, BiLSTM, các biến thể Transformer và kênh độc lập", "Đủ cặp so sánh cho Q1 và Q2"],
               ["6", "Chạy các thí nghiệm A–D trên bản 1000 Hz", "Nguồn số liệu chính của báo cáo"],
               ["7", "Hợp nhất mã và kết quả của các thành viên", "Một thư mục dự án chung"],
               ["8", "Phân tích lỗi, vẽ hình, viết báo cáo", "Giải thích các mẫu bị đoán sai"]],
              [1.4, 8.0, 6.6], "Trình tự thực hiện đề tài")
    insert_before(chapter_end("CHƯƠNG 2."), c1)

    # ============ CHUONG 2 ============
    def c2():
        H("2.6. Các khái niệm huấn luyện và đánh giá", 2)
        table(["Thuật ngữ", "Ý nghĩa"],
              [["Tập train", "Dữ liệu để mô hình học trọng số (252 mẫu), tương tự bài tập"],
               ["Tập validation", "Dữ liệu để chọn epoch tốt nhất (64 mẫu), tương tự thi thử"],
               ["Tập test", "Dữ liệu chỉ dùng để chấm điểm cuối (100 mẫu), tương tự thi thật"],
               ["Epoch", "Một lượt học qua toàn bộ tập train"],
               ["Dừng sớm (patience)", "Dừng nếu 20 epoch liên tiếp validation không cải thiện"],
               ["Seed", "Số khởi tạo ngẫu nhiên; ở đây đổi trọng số ban đầu, thứ tự batch và dropout, không đổi cách chia dữ liệu"],
               ["Quá khớp (overfitting)", "Học thuộc tập train nhưng kém trên dữ liệu mới"],
               ["Số tham số", "Số trọng số phải học; càng nhiều càng dễ quá khớp khi dữ liệu ít"],
               ["Accuracy", "Tỉ lệ mẫu đoán đúng"],
               ["Recall của một lớp", "Trong các mẫu thật thuộc lớp đó, tỉ lệ được đoán đúng"],
               ["Macro-F1", "Trung bình F1 của hai lớp; F1 là trung bình điều hòa của precision và recall"],
               ["Điểm phần trăm (pp)", "Hiệu hai tỉ lệ, ví dụ 0,711 − 0,615 = 9,6 pp"]],
              [4.5, 11.5], "Thuật ngữ huấn luyện và đánh giá")
        H("2.7. Cách đọc các đại lượng thống kê", 2)
        P("**Mean ± SD:** trung bình và độ lệch chuẩn qua 10 seed. Ví dụ 0,711 ± 0,048 nghĩa là các lượt chạy dao động "
          "quanh 0,711 với mức phân tán điển hình khoảng 4,8 pp.")
        P("**Giá trị p:** xác suất quan sát được một chênh lệch lớn ít nhất bằng chênh lệch đang thấy, nếu thực ra hai mô "
          "hình không khác nhau. p < 0,05 thường được coi là có ý nghĩa thống kê. p lớn **không** chứng minh hai mô hình "
          "bằng nhau, chỉ cho biết dữ liệu chưa đủ để phân biệt.")
        P("**Kiểm định t ghép cặp:** với mỗi seed lấy hiệu accuracy của hai mô hình, rồi kiểm tra trung bình 10 hiệu số có "
          "khác 0 hay không. **Hiệu chỉnh Holm:** khi làm nhiều phép so sánh cùng lúc, xác suất gặp ít nhất một p nhỏ do may "
          "rủi tăng lên; Holm nhân các giá trị p với hệ số phù hợp để bù lại. **Bootstrap:** lấy mẫu lại nhiều lần để ước "
          "lượng khoảng tin cậy của hiệu trung bình. **McNemar:** chỉ xét những mẫu test mà một mô hình đúng còn mô hình kia sai.")
        P("**Mục đích của kiểm định t ghép cặp** là trả lời câu hỏi: chênh lệch giữa mô hình A và mô hình B có đủ lớn và "
          "đủ đều so với dao động ngẫu nhiên giữa các lần huấn luyện hay không. Hai lượt cùng seed được xếp thành một cặp và "
          "lấy hiệu d. Nếu hai mô hình thực ra ngang nhau, các hiệu sẽ lúc dương lúc âm và có trung bình gần 0. Thống kê "
          "kiểm định là t = d̄ / (s_d / √n), trong đó d̄ là trung bình hiệu, s_d là độ lệch chuẩn của hiệu và n = 10 là số "
          "seed. |t| càng lớn thì p càng nhỏ. Ví dụ tính bằng số liệu thật được trình bày ở mục 5.6.4.")
        P("Vì tập test chỉ có 100 mẫu, sai số lấy mẫu của một giá trị accuracy khá lớn. Với accuracy khoảng 0,67, sai số "
          "chuẩn nhị thức là √(0,67 × 0,33 / 100) ≈ 0,047, tức khoảng tin cậy 95% xấp xỉ ±9 pp. Chạy thêm seed không làm "
          "giảm phần sai số này.")
    insert_before(chapter_end("CHƯƠNG 3."), c2)

    # ============ CHUONG 3 ============
    def c3():
        audit = json.load(open(ROOT / "results/data_audit_1000hz/audit_summary.json", encoding="utf-8-sig"))
        H("3.5. Khảo sát dữ liệu 1000 Hz", 2)
        P("Một mẫu có kích thước 28 × 500, tức 14.000 giá trị. Toàn bộ tập train là mảng 316 × 28 × 500. Khảo sát trước khi "
          "huấn luyện cho thấy dữ liệu không có giá trị thiếu (NaN) hay vô hạn.")
        rows = []
        for k, lab in (("train", "Train"), ("test", "Test")):
            a = audit[k]
            rows.append([lab, str(a["shape"][0]), vn(a["global_mean"], 1), vn(a["global_std"], 1),
                         vn(a["global_min"], 1), vn(a["global_max"], 1), str(a["nan_count"])])
        table(["Tập", "Số mẫu", "Trung bình", "Độ lệch chuẩn", "Nhỏ nhất", "Lớn nhất", "NaN"], rows,
              [2.0, 2.0, 2.4, 2.8, 2.4, 2.4, 1.6], "Thống kê toàn cục của tín hiệu thô trước chuẩn hóa")
        figure("results/data_audit_1000hz/waveform_first_trial.png", 15, "Dạng sóng của mẫu huấn luyện đầu tiên (bản 1000 Hz)")
        figure("results/data_audit_1000hz/channel_std.png", 14, "Độ lệch chuẩn theo từng kênh (bản 1000 Hz)")
        P("Các kênh có biên độ dao động khác nhau, nên cần chuẩn hóa z-score theo từng kênh: x' = (x − μ_c) / σ_c, trong đó "
          "μ_c và σ_c tính trên phần train. Nếu tính cả test, thông tin của test sẽ lọt vào quá trình huấn luyện và làm kết "
          "quả lạc quan hơn thực tế.")
    insert_before(chapter_end("CHƯƠNG 4."), c3)

    # ============ CHUONG 4 ============
    def c4():
        H("4.6. Diễn giải từng mô hình", 2)
        P("Mục này mô tả đường đi của một mẫu 28 × 500 qua từng mô hình.")
        H("4.6.1. FCN và CNN-CI", 3)
        P("**FCN:** 28 × 500 → tích chập 64 bộ lọc, k = 5 → 64 × 500 → tích chập lần hai → 64 × 500 → lấy trung bình theo "
          "thời gian → vector 64 chiều → lớp tuyến tính → 2 logits. Hai lớp k = 5 cho trường tiếp nhận 9 bước (9 ms ở "
          "1000 Hz).")
        table(["Thành phần", "Cách tính", "Tham số"],
              [["Conv1d thứ nhất", "28 × 64 × 5 + 64", "9.024"], ["BatchNorm thứ nhất", "2 × 64", "128"],
               ["Conv1d thứ hai", "64 × 64 × 5 + 64", "20.544"], ["BatchNorm thứ hai", "2 × 64", "128"],
               ["Lớp phân loại", "64 × 2 + 2", "130"], ["Tổng", "", "29.954"]],
              [5, 7, 4], "Cách tính số tham số của FCN")
        P("**CNN-CI:** mỗi kênh 1 × 500 đi qua cùng một mạng tích chập 71 bộ lọc, cho vector 71 chiều; ghép 28 vector thành "
          "1.988 chiều rồi phân loại. Phần trích đặc trưng không bao giờ nhìn hai kênh cùng lúc.")
        H("4.6.2. TCN", 3)
        P("Bốn khối residual với dilation 1, 2, 4, 8. Mỗi khối gồm hai tích chập nhân quả k = 3, tức đầu ra tại thời điểm t "
          "chỉ dùng dữ liệu từ t trở về trước. Trường tiếp nhận RF = 1 + 2 × 2 × (1 + 2 + 4 + 8) = 61 bước. Kết nối tắt cộng "
          "đầu vào của khối vào đầu ra, giúp mạng sâu dễ huấn luyện hơn.")
        H("4.6.3. BiLSTM và BiLSTM-CI", 3)
        P("**BiLSTM:** chuỗi được đổi thành 500 bước, mỗi bước là vector 28 kênh. Một LSTM đọc từ đầu tới cuối, một LSTM đọc "
          "ngược lại; hai trạng thái ẩn cuối (64 + 64 = 128 chiều) được đưa vào lớp phân loại. **BiLSTM-CI:** cùng cách làm "
          "nhưng đầu vào mỗi bước chỉ là một số (một kênh), chạy 28 lần với trọng số dùng chung rồi ghép trạng thái.")
        H("4.6.4. Transformer và mô hình bỏ attention", 3)
        P("**Transformer:** cắt 500 bước thành 50 đoạn dài 10 bước; mỗi đoạn (28 × 10) được chiếu thành token 64 chiều; cộng "
          "mã hóa vị trí; qua hai tầng encoder, trong đó mỗi token tính trọng số chú ý tới cả 50 token; lấy trung bình token "
          "rồi phân loại. **Bỏ attention:** giữ bước tạo token, lấy trung bình 50 token ngay, sau đó qua một MLP. Mô hình này "
          "không dùng mã hóa vị trí và các đoạn không trao đổi thông tin với nhau.")
        table(["Thành phần của Transformer", "Cách tính", "Tham số"],
              [["Nhúng patch", "28 × 64 × 10 + 64", "17.984"], ["Mã hóa vị trí", "50 × 64", "3.200"],
               ["Self-attention (mỗi tầng)", "4 × (64 × 64 + 64)", "16.640"],
               ["Mạng truyền thẳng (mỗi tầng)", "64 × 256 + 256 + 256 × 64 + 64", "33.088"],
               ["LayerNorm (mỗi tầng)", "2 × 128", "256"], ["Hai tầng encoder", "2 × (16.640 + 33.088 + 256)", "99.968"],
               ["Lớp ra", "128 + 64 × 2 + 2", "258"], ["Tổng", "", "121.410"]],
              [5.6, 7.2, 3.2], "Cách tính số tham số của Transformer (T = 500)")
        H("4.6.5. Channel-Transformer", 3)
        P("Mỗi kênh dài 500 bước được một phép chiếu tuyến tính đổi thành một token 64 chiều, cộng embedding danh tính kênh. "
          "Attention được tính giữa 28 token, cho ma trận 28 × 28: hàng là kênh đang hỏi, cột là kênh được chú ý.")
        H("4.7. Trình tự của một lượt huấn luyện", 2)
        table(["Bước", "Việc thực hiện", "Tệp mã"],
              [["1", "Đọc cấu hình JSON và cố định seed", "src/train.py, src/utils.py"],
               ["2", "Đọc dữ liệu, đổi độ dài chuỗi nếu cần", "src/data.py"],
               ["3", "Chia 252/64 và chuẩn hóa theo thống kê của phần train", "src/data.py"],
               ["4", "Mỗi epoch: duyệt batch, tính cross-entropy, lan truyền ngược, cắt gradient, cập nhật AdamW", "src/train.py"],
               ["5", "Đánh giá trên validation, giữ trọng số tốt nhất, dừng sớm", "src/train.py"],
               ["6", "Nạp trọng số tốt nhất, chấm một lần trên test", "src/train.py"],
               ["7", "Lưu seed{n}.json, seed{n}_preds.npz, seed{n}_best.pt", "src/train.py"],
               ["8", "Gộp 10 seed, tính mean ± SD và kiểm định", "src/aggregate.py, scripts/"]],
              [1.4, 10.0, 4.6], "Các bước của một lượt huấn luyện")
        H("4.8. Vì sao chọn các độ dài 50, 100, 200, 500 và 1000", 2)
        P("Q2 hỏi về ảnh hưởng của chuỗi dài, nên cần thay đổi độ dài L và quan sát accuracy cùng chi phí biến đổi ra sao. "
          "Một điểm phải hiểu đúng: **mọi độ dài đều biểu diễn cùng một cửa sổ 500 ms**. Tăng L không làm đoạn ghi dài hơn "
          "về thời gian mà làm mỗi mẫu được chia thành nhiều điểm hơn (tần số lấy mẫu cao hơn).")
        table(["L", "Tần số tương đương", "Một bước", "Nguồn tạo ra", "Vai trò"],
              [["50", "100 Hz", "10 ms", "Giảm mẫu 10 lần", "Mốc ngắn nhất, cùng độ dài với bản .ts"],
               ["100", "200 Hz", "5 ms", "Giảm mẫu 5 lần", "Mốc trung gian"],
               ["200", "400 Hz", "2,5 ms", "Giảm mẫu 2,5 lần", "Mốc trung gian"],
               ["500", "1000 Hz", "1 ms", "Tín hiệu gốc", "Độ phân giải thật cao nhất"],
               ["1000", "2000 Hz", "0,5 ms", "Nội suy từ 500", "Thử chuỗi dài gấp đôi bản gốc"]],
              [1.4, 3.0, 2.0, 3.4, 6.2], "Ý nghĩa của từng độ dài chuỗi", size=11)
        B("**Các mốc tăng xấp xỉ gấp đôi** (50, 100, 200, 500, 1000) và trải hơn một bậc độ lớn (20 lần), đủ để thấy xu "
          "hướng của accuracy, thời gian và bộ nhớ mà số lượt chạy vẫn khả thi (4 mô hình × 5 độ dài × 10 seed = 200).")
        B("**L = 50** cho biết mô hình làm được gì khi chỉ còn thành phần tần số dưới khoảng 50 Hz. Độ dài bằng bản .ts, "
          "nhưng không có nghĩa dữ liệu giống bản .ts.")
        B("**L = 100 và 200** lấp khoảng giữa, giúp phân biệt xu hướng đều đặn với dao động ngẫu nhiên.")
        B("**L = 500** là độ dài gốc, dùng chung với các thí nghiệm A, B, C.")
        B("**L = 1000** kiểm tra mô hình và chi phí khi chuỗi dài hơn nữa. Vì là nội suy, mốc này không chứa thông tin mới; "
          "nó chủ yếu trả lời câu hỏi mô hình có chịu được chuỗi nhiều bước hơn hay không.")
        P("Do kích thước patch và kernel được giữ cố định theo **số bước**, việc đổi L cũng đổi khoảng thời gian thật mà mỗi "
          "thành phần nhìn thấy:")
        table(["L", "Số token", "Một patch phủ", "RF của TCN (61 bước) phủ", "Tỉ lệ RF / L"],
              [["50", "5", "100 ms", "toàn bộ 500 ms", "trên 100%"], ["100", "10", "50 ms", "305 ms", "61%"],
               ["200", "20", "25 ms", "khoảng 153 ms", "31%"], ["500", "50", "10 ms", "61 ms", "12%"],
               ["1000", "100", "5 ms", "khoảng 31 ms", "6%"]],
              [1.8, 2.4, 3.2, 5.2, 3.4], "Độ phủ thời gian của patch và trường tiếp nhận theo độ dài")
        P("Vì vậy Thí nghiệm D đo tác động của **độ phân giải thời gian và số bước tính toán** trên một cửa sổ cố định. Để trả "
          "lời Q2 cho chuỗi dài theo nghĩa thời gian, cần dữ liệu có cửa sổ ghi dài hơn.")
    insert_before(chapter_end("CHƯƠNG 5."), c4)

    # ============ CHUONG 5: dan nhap tung thi nghiem ============
    after_heading("5.1. Thí nghiệm A", lambda: P(
        "**Mục đích:** xác lập mặt bằng so sánh. **Cách đọc:** so accuracy giữa các mô hình, đồng thời nhìn SD, số tham số "
        "và chi phí; một chênh lệch nhỏ hơn độ dao động giữa các seed chưa nên coi là khác biệt."))
    after_heading("5.2. Thí nghiệm B", lambda: P(
        "**Mục đích:** kiểm tra mô hình có thực sự dùng thứ tự thời gian hay không. **Cách làm:** giữ nguyên mô hình đã huấn "
        "luyện, chỉ làm hỏng thứ tự ở tập test. **Cách đọc:** accuracy giảm nhiều nghĩa là mô hình dựa vào thứ tự đã bị phá; "
        "không đổi nghĩa là mô hình không cần tới nó. Mức giảm cũng có thể một phần do dữ liệu bị nhiễu loạn khác xa dữ liệu "
        "lúc huấn luyện."))
    after_heading("5.3. Thí nghiệm C", lambda: P(
        "**Mục đích:** đánh giá vai trò của quan hệ giữa các kênh bằng ba góc nhìn: thay đổi kiến trúc (trộn kênh hay độc "
        "lập), làm hỏng đầu vào (xáo, bỏ kênh) và quan sát bên trong mô hình (attention)."))
    after_heading("5.4. Thí nghiệm D", lambda: P(
        "**Mục đích:** trả lời Q2 bằng so sánh có đối chứng. Nếu attention có ích cho chuỗi dài, khoảng cách Transformer − "
        "bỏ attention phải dương và tăng theo L. Lý do chọn các độ dài được trình bày ở mục 4.8."))
    after_heading("5.5. Phân tích lỗi", lambda: P(
        "**Mục đích:** accuracy chỉ cho biết đúng bao nhiêu; phân tích lỗi cho biết sai ở đâu, các mô hình có sai giống nhau "
        "không và những mẫu bị sai có đặc điểm gì."))

    def c5():
        H("5.6. Số liệu chi tiết bổ sung", 2)
        H("5.6.1. Diễn biến huấn luyện", 3)
        rows = [[n, vn(col(n, "best_epoch").mean(), 1), vn(col(n, "epochs_run").mean(), 1), vn(col(n, "val_acc").mean()),
                 vn(col(n, "test_acc").mean()), vn((col(n, "val_acc") - col(n, "test_acc")).mean() * 100, 1),
                 vn(col(n, "infer_ms_per_sample").mean(), 3)] for n, _ in MODELS]
        table(["Mô hình", "Epoch tốt nhất", "Số epoch đã chạy", "Val acc", "Test acc", "Val − test (pp)", "Suy luận (ms/mẫu)"],
              rows, [3.4, 2.0, 2.2, 1.9, 1.9, 2.2, 2.4], "Diễn biến huấn luyện trên bản 1000 Hz (trung bình 10 seed)", size=11)
        P("Accuracy validation cao hơn test ở mọi mô hình. Một phần nguyên nhân là epoch được chọn chính theo validation nên "
          "con số này lạc quan; ngoài ra 64 mẫu validation và 100 mẫu test đều nhỏ. Vì vậy chỉ accuracy test được dùng để so "
          "sánh. Channel-Transformer đạt tốt nhất rất sớm, phù hợp với nhận xét mô hình này gần như không học được.")
        H("5.6.2. Kết quả từng seed", 3)
        names = [n for n, _ in MODELS]
        rows = [[str(s)] + [vn(RES[n][s]["test_acc"], 2) for n in names] for s in range(10)]
        rows.append(["Min–max"] + [f"{vn(col(n,'test_acc').min(),2)}–{vn(col(n,'test_acc').max(),2)}" for n in names])
        table(["Seed", "FCN", "CNN-CI", "TCN", "BiLSTM", "BiLSTM-CI", "Transf.", "Bỏ att.", "Ch-Transf."], rows,
              [1.6] + [1.8] * 8, "Accuracy test của từng seed trên bản 1000 Hz", size=9)
        P("Cùng một mô hình, cùng dữ liệu, chỉ đổi seed mà accuracy có thể chênh nhiều điểm phần trăm. Đây là lý do không nên "
          "kết luận từ một lượt chạy.")
        H("5.6.3. Giá trị p của các phép nhiễu loạn", 3)
        pv = pd.read_csv(ROOT / "results/report_figures/perturbation_p.csv", index_col=0)
        dv = pd.read_csv(ROOT / "results/report_figures/perturbation_delta_pp.csv", index_col=0)
        cols = ["shuffle_time", "shuffle_time_blocks10", "reverse_time", "shuffle_channels", "drop_channels7"]
        rows = [[m] + [f"{'+' if dv.loc[m,c] > 0 else ''}{vn(dv.loc[m,c],1)} (p {'< 0,001' if pv.loc[m,c] < .001 else '= ' + vn(pv.loc[m,c])})"
                       for c in cols] for m in pv.index]
        table(["Mô hình", "Xáo thời gian", "Xáo khối", "Đảo thời gian", "Xáo kênh", "Bỏ 7 kênh"], rows,
              [2.8, 2.65, 2.65, 2.65, 2.65, 2.65], "Thay đổi accuracy (pp) và giá trị p chưa hiệu chỉnh", size=10)
        H("5.6.4. Ví dụ đọc kiểm định t ghép cặp", 3)
        a, b = col("FCN", "test_acc"), col("CNN-CI", "test_acc")
        d = (a - b) * 100
        tt = stats.ttest_rel(a, b)
        P("Câu hỏi: FCN (trộn kênh) hơn CNN-CI (kênh độc lập) là ổn định hay chỉ do may rủi khi huấn luyện? Bảng sau "
          "ghép hai mô hình theo từng seed.")
        rows = [[str(i), vn(a[i], 2), vn(b[i], 2), f"{'+' if d[i] > 0 else ''}{vn(d[i], 0)}"] for i in range(10)]
        rows.append(["**Trung bình**", vn(a.mean()), vn(b.mean()), f"**+{vn(d.mean(), 1)}**"])
        table(["Seed", "FCN", "CNN-CI", "Hiệu d (pp)"], rows, [3.2, 3.2, 3.2, 3.6],
              "Hiệu accuracy test theo từng seed giữa FCN và CNN-CI", size=11)
        P(f"FCN cao hơn ở {(d > 0).sum()}/10 seed. Trung bình hiệu d̄ = {vn(d.mean(), 1)} pp, độ lệch chuẩn s_d = "
          f"{vn(d.std(ddof=1), 2)} pp, nên t = {vn(d.mean(), 1)} / ({vn(d.std(ddof=1), 2)} / √10) ≈ {vn(tt.statistic, 2)} "
          f"với 9 bậc tự do, tương ứng p ≈ {vn(tt.pvalue, 4)}. Nếu hai mô hình thực ra ngang nhau thì rất hiếm khi quan sát "
          "được chênh lệch lớn và đều như vậy.")
        P("**Lưu ý:** cách chia dữ liệu trong bài cố định cho mọi seed, và hai kiến trúc khác nhau dù cùng seed cũng không "
          "có trọng số ban đầu giống nhau, nên lợi ích của việc ghép cặp ở đây không nhiều; kiểm định không ghép cặp "
          "(Welch) cho cặp này cũng cho p rất nhỏ. Kết luận chỉ áp dụng cho dao động giữa các lần huấn luyện trên đúng 100 "
          "mẫu test này. Mục tiếp theo xét cùng cặp mô hình theo từng mẫu test.")
        H("5.6.5. Ví dụ đọc kiểm định McNemar", 3)
        table(["Cặp (A, B)", "Cùng đúng", "Chỉ A đúng", "Chỉ B đúng", "Cùng sai", "p"],
              [["FCN, CNN-CI", "55", "17", "9", "19", "0,17"], ["BiLSTM, BiLSTM-CI", "67", "8", "4", "21", "0,39"],
               ["Bỏ attention, Transformer", "65", "6", "5", "24", "1,00"]],
              [4.8, 2.2, 2.2, 2.2, 2.2, 2.4], "Bảng đối chiếu dự đoán đa số trên 100 mẫu test")
        P("Với cặp FCN và CNN-CI, hai mô hình chỉ khác nhau ở 26 mẫu: 17 mẫu nghiêng về FCN, 9 mẫu nghiêng về CNN-CI. Tỉ lệ "
          "17 so với 9 chưa đủ lệch để loại trừ khả năng ngẫu nhiên (p = 0,17), dù kiểm định theo seed cho p rất nhỏ.")
        H("5.6.6. Macro-F1 theo độ dài chuỗi", 3)
        figure("results_gpu_verified/Q2_summary/Q2_macro_f1_vs_length.png", 13, "Macro-F1 theo độ dài chuỗi (10 seed mỗi điểm)")
    insert_before(chapter_end("CHƯƠNG 6."), c5)

    # ============ CHUONG 6 ============
    def c6():
        H("6.4. Một số câu hỏi phản biện", 2)
        for q, a in [
            ("Vì sao accuracy chỉ khoảng 0,7?", "Tín hiệu EEG một lần thử rất nhiễu, chỉ có 252 mẫu huấn luyện và nhóm không tinh chỉnh siêu tham số. Mốc đoán ngẫu nhiên là 0,5."),
            ("Vì sao không dùng bản .ts làm chính?", "Mọi cấu hình trên bản .ts đạt 0,49–0,53 nên không phân biệt được mô hình. Nguyên nhân khác biệt với bản 1000 Hz chưa được xác định."),
            ("Làm sao biết không rò rỉ dữ liệu test?", "Chuẩn hóa chỉ dùng thống kê train; epoch được chọn theo validation; test chấm ở cuối mỗi lượt. Tuy nhiên phân tích lỗi và việc chọn nguồn dữ liệu có dựa trên quan sát kết quả test, nên mang tính thăm dò."),
            ("BiLSTM có thật sự tốt hơn FCN?", "Trung bình cao hơn 3,7 pp nhưng p = 0,077, chưa đủ bằng chứng."),
            ("Vì sao bỏ attention lại không kém hơn?", "Giả thuyết: dữ liệu ít và thông tin chủ yếu cục bộ. Thí nghiệm chưa tách riêng được hai nguyên nhân; hai mô hình cũng khác nhau về số tham số và mã hóa vị trí."),
            ("Có kết luận được gì về vai trò C3/C4?", "Phân tích lỗi cho thấy mẫu khó có chênh lệch C3 − C4 ngược chiều lớp thật. Attention của Channel-Transformer không hỗ trợ kết luận này vì mô hình gần ngẫu nhiên.")]:
            P(f"**Hỏi: {q}**", indent=False, after=2)
            P(f"Đáp: {a}")
    insert_before(chapter_end("TÀI LIỆU THAM KHẢO"), c6)

    # ============ PHU LUC ============
    def appx():
        H("Nguồn số liệu và lưu ý khi tái lập", 2)
        table(["Nội dung", "Thư mục kết quả"],
              [["Baseline .ts", "results/A_baseline"], ["LSTM theo độ sâu (.ts)", "results_temporal_depth/A_baseline"],
               ["Baseline 1000 Hz", "results_gpu_verified/Q2_1000hz; BiLSTM-CI: results/Q2_1000hz/lstm_ci_1000hz"],
               ["Quét độ dài chuỗi", "results_gpu_verified/Q2_length_sweep, Q2_summary"],
               ["Nhiễu loạn", "results/perturb_1000hz"], ["Attention theo kênh", "results_attention"],
               ["Phân tích lỗi", "results/error_analysis"], ["Hình của báo cáo", "results/report_figures"]],
              [4.5, 11.5], "Vị trí các kết quả")
        P("**Lưu ý:** các tệp configs/tcn_rf13.json, tcn_rf17.json và tcn_rf29.json hiện ghi model là fcn_example, trong khi "
          "kết quả đã lưu được tạo bởi mô hình tcn. Khi chạy lại cần chỉ định --model tcn và kiểm tra số tham số khớp với "
          "bảng kết quả.", indent=False)
    n = len(body) - 1
    appx()
    touched.extend(list(body)[n:-1])

    # ============ DANH SO LAI BANG, HINH ============
    chap, count, mapping = None, {}, {}
    for el in body.iterchildren():
        if el.tag != qn("w:p"):
            continue
        p = Paragraph(el, doc._body)
        if p.style.name == "Heading 1":
            m = re.match(r"CHƯƠNG (\d+)", p.text)
            chap = m.group(1) if m else ("PL" if p.text.startswith("PHỤ LỤC") else chap)
        if p.style.name != "Caption":
            continue
        m = re.match(r"(Bảng|Hình) (@|(?:\d+|PL)\.\d+)\. ", p.text)
        kind, old = m.group(1), m.group(2)
        count[(chap, kind)] = count.get((chap, kind), 0) + 1
        new = f"{chap}.{count[(chap, kind)]}"
        if old != "@":
            mapping[(kind, old)] = new
        p.runs[0].text = f"{kind} {new}. "
    for el in body.iter(qn("w:p")):
        p = Paragraph(el, doc._body)
        if p.style.name == "Caption" or p.style.name.lower().startswith("toc"):
            continue
        for r in p.runs:
            if re.search(r"(Bảng|Hình) \d+\.\d+", r.text):
                r.text = re.sub(r"(Bảng|Hình) (\d+\.\d+)",
                                lambda m: f"{m[1]} {mapping.get((m[1], m[2]), m[2])}", r.text)

    if mark:
        for el in touched:
            for r in el.iter(qn("w:r")):
                from docx.text.run import Run
                Run(r, None).font.highlight_color = WD_COLOR_INDEX.YELLOW
    out = ROOT / f"BaoCao_BTL_Chu_de_5_Nhom02_MoRong_v2{'_DanhDau' if mark else ''}.docx"
    doc.save(out)
    print("saved", out.name, "| đổi số hiệu:", {f"{k} {o}": n for (k, o), n in mapping.items() if o != n})


for mark in (False, True):
    build(mark)
