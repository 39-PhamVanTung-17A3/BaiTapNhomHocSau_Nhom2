# Phân tích lỗi trên tập test

Dữ liệu: BCI Competition II, Data set IV, 1000 Hz, 500 bước. Test 100 mẫu, 10 seed mỗi mô hình.
Nguồn: `results_gpu_verified/Q2_1000hz/*` và `results/Q2_1000hz/lstm_ci_1000hz`.
Tái lập: `python scripts/error_analysis.py` (không train lại). CI = independent-channel.

## 1. Lỗi theo lớp

| Mô hình | Accuracy | Recall left | Recall right | Độ tin cậy khi sai | Mẫu sai có độ tin cậy > 0,9 |
|---|---|---|---|---|---|
| CNN (FCN) | 0,674 | 0,759 | 0,592 | 0,680 | 8% |
| CNN-CI | 0,583 | 0,598 | 0,569 | 0,662 | 7% |
| BiLSTM | 0,711 | 0,743 | 0,680 | 0,803 | 36% |
| BiLSTM-CI | 0,615 | 0,671 | 0,561 | 0,682 | 9% |
| Transformer | 0,623 | 0,637 | 0,610 | 0,715 | 21% |
| No-attention | 0,638 | 0,710 | 0,569 | 0,696 | 17% |
| Channel-Transformer | 0,515 | 0,537 | 0,494 | 0,593 | 1% |

- Cả 7 mô hình đều nhận lớp `right` kém hơn lớp `left`. Mức lệch lớn nhất ở CNN (0,59 so với 0,76). Chưa xác định được nguyên nhân.
- BiLSTM chính xác nhất nhưng cũng sai một cách tự tin nhất: 36% lượt đoán sai có xác suất trên 0,9.
- Hình: `confusion_matrices.png`.

## 2. Mẫu khó và độ trùng lặp lỗi

"Mô hình sai một mẫu" = sai ở hơn 5/10 seed. Xét 6 mô hình (bỏ Channel-Transformer vì gần ngẫu nhiên):
57 mẫu dễ (nhiều nhất 1 mô hình sai), 27 mẫu trung gian, 16 mẫu khó (ít nhất 5 mô hình sai).
11 mẫu bị cả 6 mô hình đoán sai: chỉ số 3, 6, 16, 25, 40, 46, 61, 62, 67, 69, 84 (6 left, 5 right).

Tương quan tỉ lệ lỗi theo mẫu (`error_correlation.png`):
BiLSTM và BiLSTM-CI 0,83; CNN và No-attention 0,82; Transformer và No-attention 0,80; BiLSTM và CNN-CI 0,45.
Các mô hình có cơ chế gộp theo thời gian tương tự thường sai trên cùng mẫu.

## 3. Vì sao các mẫu khó bị sai?

So 16 mẫu khó với 57 mẫu dễ (Mann-Whitney, hiệu chỉnh Holm cho 5 đặc trưng):

| Đặc trưng | Trung vị khó | Trung vị dễ | p (Holm) |
|---|---|---|---|
| Biên độ đỉnh-đỉnh lớn nhất | 91,9 | 91,7 | 1,00 |
| Độ lệch chuẩn trung bình các kênh | 10,1 | 11,1 | 0,62 |
| Độ trôi đầu-cuối | 0,31 | 0,36 | 1,00 |
| Độ gần trung bình lớp đúng (dương = gần lớp đúng) | -0,09 | 0,00 | 0,012 |
| Chênh lệch C3-C4 ở 100 ms cuối, đổi dấu theo lớp (dương = đúng chiều) | -0,15 | 0,11 | < 0,001 |

- Không thấy bằng chứng mẫu khó có biên độ lớn hay trôi mạnh hơn.
- Ở tập train, C3-C4 trong 100 ms cuối thường cao hơn với `left` (AUC 0,77; test 0,68). Mẫu khó có xu hướng
  **ngược chiều** này: tín hiệu hai vùng vỏ não vận động giống lớp còn lại. Điều này phù hợp với hiện tượng
  điện thế chuẩn bị vận động mạnh hơn ở bán cầu đối bên.
- Hình `c3_c4_easy_vs_hard.png`: ở các mẫu khó thuộc lớp `left`, cả C3 và C4 còn lệch dương rõ so với trung bình train.
  Đây là quan sát trên hình (8 mẫu), chưa kiểm định.

## 4. Trộn kênh so với independent-channel theo từng mẫu

Dự đoán của mỗi mô hình lấy theo đa số 10 seed (hòa 5-5 tính là đúng). McNemar chính xác:

| Cặp (A, B) | Cùng đúng | Chỉ A đúng | Chỉ B đúng | Cùng sai | p |
|---|---|---|---|---|---|
| CNN, CNN-CI | 55 | 17 | 9 | 19 | 0,17 |
| BiLSTM, BiLSTM-CI | 67 | 8 | 4 | 21 | 0,39 |
| No-attention, Transformer | 65 | 6 | 5 | 24 | 1,00 |

**Lưu ý quan trọng:** kiểm định ghép cặp theo seed cho thấy trộn kênh hơn independent-channel (p < 0,01),
nhưng kiểm định theo mẫu test **không** đạt ý nghĩa thống kê. Hai kiểm định trả lời hai câu hỏi khác nhau:
theo seed là độ ổn định qua các lần train trên cùng tập test; theo mẫu là khả năng khác biệt còn giữ khi đổi mẫu test.
Với 100 mẫu, nên viết "trộn kênh cho accuracy cao hơn một cách ổn định qua 10 seed; cỡ tập test chưa đủ để khẳng định
khác biệt ở mức mẫu".

## 5. Hạn chế

- Phân tích mang tính thăm dò. Nhóm khó/dễ được định nghĩa từ chính lỗi trên test; không dùng kết quả này để chỉnh mô hình.
- Hai đặc trưng cuối ở mục 3 dùng nhãn thật, chỉ để giải thích lỗi, không phải để dự đoán.
- Một người tham gia, 100 mẫu test; không suy rộng sang người khác.
- Tương quan không chứng minh mô hình quyết định dựa trên C3/C4.
