# -*- coding: utf-8 -*-
"""(1) Danh so lai Bang 5.15-5.19 -> 5.14-5.18 (lap cho trong do muc 5.6.4 da xoa).
(2) Them 5.7.7 Nhieu loan tren ban .ts (Bang 5.19), 5.7.8 Baseline theo do dai doan cuoi (Hinh 5.13),
    5.7.9 Xep hang kenh theo attention (Hinh 5.14).
(3) Cap nhat Phu luc (Bang PL.1, PL.2).
Sua truc tiep file. Chay o thu muc goc: python scripts/add_supplement_57.py "<file.docx>" """
import copy, json, re, sys
import numpy as np
from scipy import stats
from PIL import Image
from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import Table

sys.stdout.reconfigure(encoding="utf-8")
PATH = sys.argv[1]
doc = Document(PATH)
body = doc.element.body
XS = "{http://www.w3.org/XML/1998/namespace}space"
assert not any(p.text.startswith("5.7.7") for p in doc.paragraphs), "da them roi"


# ------------------------------------------------ 1. danh so lai bang
def renumber(p, lo, hi, delta, prefix="Bảng 5."):
    nodes = list(p.iter(qn("w:t"), qn("w:instrText")))
    spans, pos = [], 0
    for n in nodes:
        spans.append((pos, pos + len(n.text or ""), n)); pos += len(n.text or "")
    full = "".join(n.text or "" for n in nodes)
    hits = [m for m in re.finditer(re.escape(prefix) + r"(\d+)", full) if lo <= int(m.group(1)) <= hi]
    for m in reversed(hits):
        s, e = m.span(1)
        for a, b, n in spans:
            if a <= s < b:
                assert e <= b, ("so bang bi tach run", full[:80])
                n.text = n.text[:s - a] + str(int(m.group(1)) + delta) + n.text[e - a:]
                break
    return len(hits)

print("danh so lai bang:", sum(renumber(p, 15, 19, -1) for p in body.iter(qn("w:p"))))

# ------------------------------------------------ cong cu
P = doc.paragraphs
def find(start):
    hits = [p for p in P if p.text.strip().startswith(start)]
    return hits[-1]          # phan than (khong phai muc luc)

H3 = find("5.7.6. Macro-F1")._p
IMG = H3.getnext(); CAP_F = IMG.getnext()
assert IMG.findall(".//" + qn("a:blip")) and Paragraph(CAP_F, doc).text.startswith("Hình 5.12")
CAP_T = find("Bảng 5.18. Bảng đối chiếu")._p
BODY_P = find("Với cặp FCN và CNN-CI, hai mô hình chỉ khác nhau")._p
TBL_PROTO = find("Bảng 5.16. Thay đổi accuracy")._p.getnext()
assert TBL_PROTO.tag == qn("w:tbl")
cursor = [CAP_F]


def put(e):
    cursor[0].addnext(e); cursor[0] = e


def set_runs_text(e, text):
    rs = [r for r in e.findall(qn("w:r")) if r.find(qn("w:t")) is not None]
    t = rs[0].find(qn("w:t")); t.text = text; t.set(XS, "preserve")
    for extra in rs[0].findall(qn("w:t"))[1:]:
        rs[0].remove(extra)
    for r in rs[1:]:
        e.remove(r)
    for x in e.iter(qn("w:instrText")):
        if x.text and (x.text.startswith("Bảng") or x.text.startswith("Hình")):
            x.text = text


def heading(text):
    e = copy.deepcopy(H3)
    for x in e.iter(qn("w:bookmarkStart"), qn("w:bookmarkEnd")):
        x.getparent().remove(x)
    set_runs_text(e, text); put(e)


def para(text):
    e = copy.deepcopy(BODY_P); set_runs_text(e, text); put(e)


NOTE_P = find("* p < 0,05 so với cột Gốc")._p
def note(text):
    e = copy.deepcopy(NOTE_P); set_runs_text(e, text); put(e)


def caption(proto, text):
    e = copy.deepcopy(proto); set_runs_text(e, text); put(e)


def figure(path, width_cm):
    e = copy.deepcopy(IMG)
    rid, _ = doc.part.get_or_add_image(path)
    e.find(".//" + qn("a:blip")).set(qn("r:embed"), rid)
    w, h = Image.open(path).size; cx = int(width_cm * 360000); cy = int(cx * h / w)
    for x in e.iter(qn("wp:extent"), qn("a:ext")):
        x.set("cx", str(cx)); x.set("cy", str(cy))
    ids = [int(x.get("id")) for x in body.iter(qn("wp:docPr"))]
    dp = e.find(".//" + qn("wp:docPr")); dp.set("id", str(max(ids) + 1)); dp.set("name", path.rsplit("/", 1)[-1])
    put(e)


def set_cell(tc, text):
    ps = tc.findall(qn("w:p"))
    for extra in ps[1:]:
        tc.remove(extra)
    p = ps[0]
    rs = p.findall(qn("w:r"))
    if not rs:
        raise ValueError("o mau khong co run")
    t = rs[0].find(qn("w:t")); t.text = text; t.set(XS, "preserve")
    for r in rs[1:]:
        p.remove(r)


def table(header, rows, widths=None):
    t = copy.deepcopy(TBL_PROTO)
    trs = t.findall(qn("w:tr")); hdr, proto = trs[0], trs[1]
    for tr in trs[1:]:
        t.remove(tr)
    n = len(header)
    for tr in [hdr, proto]:
        for tc in tr.findall(qn("w:tc"))[n:]:
            tr.remove(tc)
    grid = t.find(qn("w:tblGrid"))
    for g in grid.findall(qn("w:gridCol"))[n:]:
        grid.remove(g)
    if widths:
        tw = lambda w: str(int(w * 567))
        for g, w in zip(grid.findall(qn("w:gridCol")), widths):
            g.set(qn("w:w"), tw(w))
        for tr in [hdr, proto]:
            for tc, w in zip(tr.findall(qn("w:tc")), widths):
                tcw = tc.find(qn("w:tcPr")).find(qn("w:tcW")); tcw.set(qn("w:w"), tw(w)); tcw.set(qn("w:type"), "dxa")
    for tc, v in zip(hdr.findall(qn("w:tc")), header):
        set_cell(tc, v)
    for row in rows:
        tr = copy.deepcopy(proto); t.append(tr)
        for tc, v in zip(tr.findall(qn("w:tc")), row):
            set_cell(tc, v)
    put(t)
    return t


# ------------------------------------------------ 2a. nhieu loan tren ban .ts
CFG = [("FCN (RF = 9)", "results/A_baseline/fcn_example"),
       ("FCN, dilation 3 (RF = 25)", "results/A_baseline/fcn_rf25"),
       ("FCN, dilation 6 (RF = 49)", "results/A_baseline/fcn_rf49"),
       ("TCN, RF = 13", "results/A_baseline/tcn_rf13"), ("TCN, RF = 17", "results/A_baseline/tcn_rf17"),
       ("TCN, RF = 29", "results/A_baseline/tcn_rf29"), ("TCN, RF = 61", "results/A_baseline/tcn_rf61"),
       ("LSTM 1 tầng", "results_temporal_depth/A_baseline/lstm_depth1_verified_config"),
       ("LSTM 2 tầng", "results_temporal_depth/A_baseline/lstm_depth2_verified_config"),
       ("LSTM 3 tầng", "results_temporal_depth/A_baseline/lstm_depth3_verified_config"),
       ("Transformer (token = thời gian)", "results/A_baseline/transformer_temporal"),
       ("Channel-Transformer", "results/A_baseline/transformer_channel")]
f2 = lambda x: f"{x:.3f}".replace(".", ",")
def fpp(d, p):
    s = f"{d * 100:+.1f}".replace(".", ",").replace("-", "−")
    if s in ("+0,0", "−0,0"): s = "0,0"
    return s + ("*" if p < 0.05 else "")
rows, allp, deltas = [], [], []
for name, folder in CFG:
    J = [json.load(open(f"{folder}/seed{s}.json", encoding="utf-8-sig")) for s in range(10)]
    base = np.array([j["test_acc"] for j in J]); row = [name, f2(base.mean())]
    for k in ("shuffle_time", "shuffle_channels", "drop_channels7"):
        v = np.array([j[f"test_acc__{k}"] for j in J]); p = stats.ttest_rel(v, base).pvalue
        row.append(fpp((v - base).mean(), p)); allp.append(p); deltas.append((v - base).mean())
    rows.append(row)
nsig = sum(p < 0.05 for p in allp)
print("ts perturb: so p<0,05 =", nsig, "/", len(allp), "khoang", min(deltas) * 100, max(deltas) * 100)
assert nsig == 2

heading("5.7.7. Nhiễu loạn trên bản .ts")
para("Các phép nhiễu loạn của Thí nghiệm B và C cũng được chạy cho 12 cấu hình trên bản .ts (Bảng 5.1), ngay sau khi "
     "huấn luyện và trên đúng checkpoint của bảng đó. Bảng dưới đây ghi lại để đầy đủ.")
caption(CAP_T, "Bảng 5.19. Thay đổi accuracy (pp) khi nhiễu loạn tập test trên bản .ts (10 seed)")
table(["Cấu hình", "Gốc", "Xáo thời gian", "Xáo kênh", "Bỏ 7 kênh"], rows, widths=[5.6, 2.4, 2.7, 2.7, 2.6])
note("Gốc: accuracy trung bình 10 seed. Các cột còn lại là thay đổi so với Gốc; * p < 0,05 (kiểm định t ghép cặp "
     "theo seed, chưa hiệu chỉnh). LSTM là BiLSTM.")
para("Mọi phép nhiễu loạn chỉ làm accuracy thay đổi trong khoảng −4,0 đến +2,5 pp. Chỉ 2 trong 36 phép so sánh có "
     "p < 0,05 (TCN RF = 17 khi xáo thời gian, +2,5 pp; TCN RF = 61 khi bỏ 7 kênh, −4,0 pp), xấp xỉ số kết quả dương "
     "tính giả kỳ vọng khi kiểm định 36 lần ở mức 0,05 (khoảng 1,8). Một lượt đánh giá độc lập cho hai Transformer "
     "(results/perturbation_eval, với các hoán vị ngẫu nhiên khác) cho thay đổi từ −3,6 đến +2,7 pp. Vì mô hình gốc "
     "đã ở mức ngẫu nhiên, nhiễu loạn không còn gì để phá hỏng, nên các kết quả này không cho biết mô hình dùng "
     "thông tin thời gian hay thông tin giữa các kênh. Đây là lý do Thí nghiệm B và C được thực hiện trên bản 1000 Hz.")

# ------------------------------------------------ 2b. baseline theo do dai doan cuoi
heading("5.7.8. Baseline tuyến tính theo độ dài đoạn cuối W")
figure("results/report_figures/vi/baseline_window.png", 15.0)
caption(CAP_F, "Hình 5.13. Accuracy của baseline tuyến tính theo độ dài đoạn cuối W được dùng (bản 1000 Hz)")
para("Hình 5.13 bổ sung cho mục 5.6.1: với mỗi W từ 100 đến 500 ms, đặc trưng là điện thế trung bình 50 ms của W ms "
     "cuối. Accuracy kiểm định chéo trên tập train gần như không đổi theo W: 0,763–0,770 với hồi quy logistic và "
     "0,743–0,762 với shrinkage LDA. Riêng 100 ms cuối đã cho 0,762–0,767, tức gần như toàn bộ thông tin mà baseline "
     "dùng được nằm ở đoạn cuối cửa sổ, phù hợp với kết quả xóa 100 ms cuối ở mục 5.2.3. Accuracy test của shrinkage "
     "LDA dao động 0,73–0,82 giữa các W, rộng hơn nhiều so với kiểm định chéo; đường này chỉ để tham khảo và không "
     "được dùng để chọn W. Cách chọn B chọn W = 500 ms vì có accuracy kiểm định chéo cao nhất (0,770).")

# ------------------------------------------------ 2c. xep hang kenh theo attention
heading("5.7.9. Các kênh nhận attention cao nhất")
figure("results/report_figures/vi/attention_top10.png", 15.0)
caption(CAP_F, "Hình 5.14. Mười kênh nhận attention trung bình cao nhất ở mỗi tầng của Channel-Transformer (10 seed)")
para("Hình 5.14 tóm tắt Hình 5.4 và Hình 5.5 theo dạng xếp hạng: trọng số của mỗi kênh được chú ý được lấy trung bình "
     "trên mọi kênh truy vấn và 10 seed. Ở tầng 1 chỉ F3 (0,150) và F4 (0,072) vượt rõ mức đều 1/28 ≈ 0,036; từ hạng 3 "
     "trở đi các kênh chỉ nằm trong khoảng 0,031–0,041. Ở tầng 2, F3 và F4 vẫn đứng đầu, FC3, FC5 và F1 vượt mức đều "
     "rất ít. Không kênh nào trong nhóm C3, C4, Cz, CP3, CP4 có mặt trong top 10 ở cả hai tầng. Bảy kênh đứng đầu tầng 1 "
     "(F3, F4, F1, FC3, FC6, CP5, O1) là nhóm “7 kênh được chú ý nhiều nhất” bị loại bỏ trong Bảng 5.6.")

# ------------------------------------------------ 3. phu luc
P = doc.paragraphs
def table_after(start):
    e = find(start)._p.getnext()
    while e.tag != qn("w:tbl"):
        e = e.getnext()
    return Table(e, doc)

for p in P:
    if "thư mục gốc BTL_CH5_GROUP02)" in p.text:
        for t in p._p.iter(qn("w:t")):
            t.text = t.text.replace("BTL_CH5_GROUP02)", "BTL_CH5_GROUP02_fix)")
        break
else:
    raise SystemExit("khong thay cau thu muc goc")

def row_texts(tb):
    return [[c.text for c in r.cells] for r in tb.rows]

def add_row(tb, cells, after_idx=None):
    proto = tb.rows[1]._tr
    tr = copy.deepcopy(proto)
    for tc, v in zip(tr.findall(qn("w:tc")), cells):
        set_cell(tc, v)
    ref = tb.rows[after_idx]._tr if after_idx is not None else tb.rows[-1]._tr
    ref.addnext(tr)

def set_row(tb, i, cells):
    for tc, v in zip(tb.rows[i]._tr.findall(qn("w:tc")), cells):
        set_cell(tc, v)

pl1 = table_after("Bảng PL.1.")
R1 = row_texts(pl1)
i_models = next(i for i, r in enumerate(R1) if r[0] == "src/models/")
set_row(pl1, i_models, ["src/models/", "Các mô hình (fcn_example, cnn_ci, tcn, lstm, lstm_ci, transformer, "
                         "transformer_no_attention, transformer_channel); gru.py đã có nhưng chưa chạy"])
i_train = next(i for i, r in enumerate(R1) if r[0] == "src/train.py")
add_row(pl1, ["run_seeds.py", "Chạy một file cấu hình với nhiều seed (mặc định 0–9); ví dụ lệnh ở cuối phụ lục"], after_idx=i_train)
R1 = row_texts(pl1)
i_att = next(i for i, r in enumerate(R1) if r[0].startswith("scripts/extract_channel_attention.py"))
set_row(pl1, i_att, ["scripts/extract_channel_attention.py, rank_attention_channels.py, eval_fixed_channel_ablation.py",
                     "Attention, xếp hạng kênh và bỏ kênh của Channel-Transformer"])
i_fig = next(i for i, r in enumerate(R1) if r[0] == "scripts/make_report_figures.py")
set_row(pl1, i_fig, ["scripts/make_figures_v3.py, make_report_figures.py, make_lr_schedule_figure.py, "
                     "make_attention_layers_figure.py, make_supplement_figures.py",
                     "Vẽ các hình của báo cáo (lưu ở results/report_figures/vi) và tính kiểm định cho hình"])
R1 = row_texts(pl1)
i_cfg = next(i for i, r in enumerate(R1) if r[0] == "configs/")
add_row(pl1, ["requirements.txt", "Danh sách thư viện cần cài (pip install -r requirements.txt)"], after_idx=i_cfg)

pl2 = table_after("Bảng PL.2.")
R2 = row_texts(pl2)
i_pert = next(i for i, r in enumerate(R2) if r[0] == "Nhiễu loạn")
set_row(pl2, i_pert, ["Nhiễu loạn", "Bản 1000 Hz: results/perturb_1000hz_v4; bản .ts: trong các file JSON của "
                      "results/A_baseline và results_temporal_depth, results/perturbation_eval"])

doc.save(PATH)
print("ok")
