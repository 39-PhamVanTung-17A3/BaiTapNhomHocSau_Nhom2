# -*- coding: utf-8 -*-
# Phan loi van cua Thi nghiem B/C phu thuoc so lieu nhieu loan moi. Duoc exec() trong make_report_v4.py
# (dung chung cac ham va bien cua script do).
d = lambda m, c: pp(dlt(m, c))

# --- tom tat va ket luan
replace_text(find("Xáo thứ tự thời gian hầu như không ảnh hưởng", "List Bullet"),
             "họ BiLSTM có dùng thứ tự thời gian.", "họ BiLSTM có dùng thông tin thời gian, gần như chỉ ở 100 ms cuối cửa sổ.")
replace_text(find("Họ BiLSTM khai thác rõ thứ tự thời gian", "List Bullet"),
             "gần như không bị ảnh hưởng khi xáo thời gian.",
             "gần như không bị ảnh hưởng khi xáo thời gian. Thông tin họ BiLSTM dùng tập trung ở 100 ms cuối cửa sổ: xóa đoạn "
             f"này làm BiLSTM giảm {pp(-dlt('BiLSTM', 'zero_last100'), sign=False)} pp, còn đảo 400 ms đầu không làm giảm accuracy.")

# --- 4.3.2: mo ta phep nhieu loan moi
b_rev = find("Đảo ngược thời gian: lật trục thời gian", "List Bullet")
after(b_rev, clone_par(b_rev, "Tác động lên một phần cửa sổ (mục 5.2.3): đảo hoặc xáo 400 ms đầu và giữ nguyên 100 ms cuối; "
                              "đặt riêng 400 ms đầu hoặc 100 ms cuối về 0."))

# --- 5.2.1
replace_text(find("FCN và CNN-CI gần như không bị ảnh hưởng bởi nhiễu loạn thời gian"), "dưới 2 pp", "không quá 1 pp")
replace_text(find("Họ BiLSTM phụ thuộc rõ vào thứ tự thời gian"),
             "Việc đảo ngược gây hại nhiều hơn xáo ngẫu nhiên có thể liên quan tới cách BiLSTM tóm tắt chuỗi bằng trạng thái "
             "cuối của mỗi chiều; nhóm chưa kiểm tra riêng giả thuyết này.",
             "Mục 5.2.3 kiểm tra vì sao đảo ngược gây hại nhiều hơn xáo ngẫu nhiên.")
replace_text(find("Transformer không giảm khi bị xáo thời gian"), "thậm chí tăng 2,7 pp",
             f"thậm chí tăng {pp(dlt('Transformer', 'shuffle_time'), sign=False)} pp")

# --- 5.2.3 moi (truoc khung "Tom lai Thi nghiem B")
EX = ["reverse_first400", "shuffle_first400", "zero_first400", "zero_last100"]
rows = [[m, vn(acc(m, "baseline"))] + [f"{d(m, c)}{star(m, c)}" for c in EX] for m in M5]
boxB = find_table("Tóm lại Thí nghiệm B")
els = build(lambda: (
    doc.add_heading("5.2.3. Vai trò của đoạn cuối cửa sổ", 3),
    new_p("Kết quả ở mục 5.2.1 để ngỏ một câu hỏi: vì sao đảo ngược thời gian làm BiLSTM giảm mạnh hơn xáo ngẫu nhiên? Một giả "
          "thuyết là đoạn cuối cửa sổ, gần lúc gõ phím, chứa phần lớn thông tin, và đảo ngược đưa đoạn này lên đầu chuỗi. Để "
          "kiểm tra, nhóm chỉ tác động lên 400 ms đầu và giữ nguyên 100 ms cuối, hoặc xóa (đặt về 0) riêng từng phần. Các mô "
          "hình vẫn không được huấn luyện lại."),
    table(["Mô hình", "Gốc", "Đảo 400 ms đầu", "Xáo 400 ms đầu", "Xóa 400 ms đầu", "Xóa 100 ms cuối"], rows,
          [3.0, 1.8, 2.8, 2.8, 2.8, 2.8], "Bảng 5.4", "Thay đổi accuracy (pp) khi chỉ tác động lên một phần cửa sổ (10 seed)",
          note="Xóa: đặt về 0, tức giá trị trung bình của kênh sau chuẩn hóa. * p < 0,05 so với Gốc (t ghép cặp, chưa hiệu chỉnh)."),
    new_p(f"Với BiLSTM, đảo hay xáo 400 ms đầu gần như không đổi accuracy ({d('BiLSTM', 'reverse_first400')} và "
          f"{d('BiLSTM', 'shuffle_first400')} pp); xóa 400 ms đầu còn làm accuracy tăng {pp(dlt('BiLSTM', 'zero_first400'), sign=False)} pp. "
          f"Ngược lại, xóa 100 ms cuối làm accuracy giảm {pp(-dlt('BiLSTM', 'zero_last100'), sign=False)} pp, về mức ngẫu nhiên "
          f"({vn(acc('BiLSTM', 'zero_last100'))}). BiLSTM-CI cho kết quả tương tự. Như vậy họ BiLSTM gần như chỉ dựa vào 100 ms cuối; "
          "đảo ngược gây hại vì đưa đoạn này ra khỏi vị trí cuối chuỗi, không phải vì mô hình khai thác thứ tự của toàn bộ 500 ms. "
          "Nhận xét ở mục 5.2.1 vì vậy cần được hiểu hẹp lại: BiLSTM dùng thông tin về vị trí của đoạn cuối, không dùng phụ thuộc "
          "thời gian dài."),
    new_p(f"FCN giảm khi xóa cả 400 ms đầu ({d('FCN', 'zero_first400')} pp) lẫn 100 ms cuối ({d('FCN', 'zero_last100')} pp), phù hợp "
          "với việc global average pooling lấy trung bình trên toàn cửa sổ. Transformer hầu như không đổi khi xóa 100 ms cuối "
          f"({d('Transformer', 'zero_last100')} pp), tức không dùng đoạn mà BiLSTM và baseline tuyến tính (mục 5.6.3) dựa vào nhiều "
          "nhất. Đây có thể là một lý do khiến Transformer kém BiLSTM."),
))
for e in els:
    boxB._tbl.addprevious(e)
replace_text(Paragraph(boxB.rows[0].cells[0].paragraphs[0]._p, boxB.rows[0].cells[0]),
             "họ BiLSTM dựa vào thứ tự thời gian;",
             "họ BiLSTM dựa vào thông tin thời gian, gần như chỉ ở 100 ms cuối cửa sổ (xóa đoạn này đưa BiLSTM về mức ngẫu nhiên);")

# --- 5.3.2
p532 = find("Theo Bảng 5.3, xáo kênh làm mọi mô hình trộn kênh")
replace_text(p532, "FCN −17,7 pp, BiLSTM −21,1 pp, Transformer −8,7 pp",
             f"FCN {d('FCN', 'shuffle_channels')} pp, BiLSTM {d('BiLSTM', 'shuffle_channels')} pp, "
             f"Transformer {d('Transformer', 'shuffle_channels')} pp")
replace_text(p532, "(CNN-CI −7,6 pp, BiLSTM-CI −12,3 pp)",
             f"(CNN-CI {d('CNN-CI', 'shuffle_channels')} pp, BiLSTM-CI {d('BiLSTM-CI', 'shuffle_channels')} pp)")
p532b = find("Bỏ 7 kênh ngẫu nhiên làm FCN giảm")
replace_text(p532b, "FCN giảm 9,3 pp và BiLSTM giảm 10,0 pp",
             f"FCN giảm {pp(-dlt('FCN', 'drop_channels7'), sign=False)} pp và BiLSTM giảm "
             f"{pp(-dlt('BiLSTM', 'drop_channels7'), sign=False)} pp")
lo_ci, hi_ci = sorted([-dlt("CNN-CI", "drop_channels7"), -dlt("BiLSTM-CI", "drop_channels7")])
replace_text(p532b, "chỉ giảm 3,0–3,4 pp", f"chỉ giảm {pp(lo_ci, sign=False)}–{pp(hi_ci, sign=False)} pp")

# --- bang 6.1
t61_ = find_table("Nhận định")
r = [x.cells[0].text.strip() for x in t61_.rows].index("Họ BiLSTM dùng thứ tự thời gian")
set_cell(t61_, r, 0, "Họ BiLSTM dùng thông tin thời gian, chủ yếu ở 100 ms cuối")
set_cell(t61_, r, 1, f"Đảo thời gian {d('BiLSTM', 'reverse_time')} / {d('BiLSTM-CI', 'reverse_time')} pp; xóa 100 ms cuối "
                     f"{d('BiLSTM', 'zero_last100')} / {d('BiLSTM-CI', 'zero_last100')} pp; đảo 400 ms đầu không làm giảm")
