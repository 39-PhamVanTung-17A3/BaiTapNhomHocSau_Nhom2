# BTL Học sâu – Chủ đề 5 (FingerMovements): Dữ liệu & Pipeline dùng chung

Quy ước toàn nhóm: tensor đầu vào **(B, C, T) = (batch, 28 kênh, thời gian)**, 2 lớp (left=0, right=1).

## 0. Cấu trúc
```
configs/base.json     cấu hình chung (split, optimizer, epochs, perturbations...)
src/data.py           tải dữ liệu, chia train/val, chuẩn hóa từng kênh, đổi độ dài chuỗi
src/train.py          1 lần train/eval (1 model x 1 seed), đo params/thời gian/bộ nhớ
src/perturb.py        xáo thời gian, xáo kênh, bỏ kênh (thí nghiệm B, C)
src/aggregate.py      gộp kết quả -> mean ± std, kiểm định thống kê
src/models/           MỖI NGƯỜI THẢ FILE MÔ HÌNH CỦA MÌNH VÀO ĐÂY (@register("ten"))
run_seeds.py          chạy nhiều seed
```

## 1. Cài đặt
```
pip install -r requirements.txt
```

## 2. Kiểm tra pipeline bằng dữ liệu giả (làm đầu tiên)
```
python run_seeds.py --source synthetic --epochs 3 --seeds 0-1
```
Chạy ra accuracy + params + sec/epoch là pipeline ổn.

## 3. Chạy dữ liệu thật
```
python run_seeds.py --config configs/base.json --model fcn_example --seeds 0-9
python -m src.aggregate results/A_baseline --ref fcn_example
```
Trước khi chạy hãy in `X_train.shape` và phải ra `(252, 28, 50)` (316 train chia 80/20 thành 252/64), test `(100, 28, 50)`.

## 4. Giao thức công bằng (BẮT BUỘC cả nhóm tuân theo)
1. Test set chỉ dùng 1 lần ở cuối mỗi run, tại epoch có **val acc** tốt nhất. Tuyệt đối không tune theo test.
2. Chia train/val cố định bằng `split_seed` (mặc định 0). `seed` của mô hình chỉ đổi khởi tạo và thứ tự batch.
3. Val chỉ ~64 mẫu nên rất nhiễu (±6%). Khi tune siêu tham số nên dùng `--override '{"n_folds":5,"fold":0}'` rồi lặp fold 0..4.
4. Chuẩn hóa z-score từng kênh, thống kê **chỉ tính trên phần train** (tránh rò rỉ).
5. Ít nhất 5–10 seed, báo cáo mean ± std. So sánh mô hình bằng kiểm định (Welch t-test / Mann–Whitney trong `aggregate.py`).
6. Cùng ngân sách tune cho mọi mô hình, số tham số xấp xỉ nhau (cột `params`).

## 5. Cách cắm mô hình
Tạo `src/models/ten_file.py`:
```python
from . import register
@register("lstm")
class LSTMClassifier(nn.Module):
    def __init__(self, in_channels, seq_len, n_classes, **kw): ...
    def forward(self, x):   # x: (B, C, T) -> logits (B, n_classes)
```
Chạy: `python run_seeds.py --model lstm --seeds 0-9`. Biến thể: dùng `--tag` và `--override`.

## 6. Dữ liệu 1000 Hz cho Q2 (chuỗi dài)
Lưu ý: đường dẫn/tên file/tên biến trong .mat CHƯA được kiểm chứng, phải tự kiểm tra.
1. Vào https://www.bbci.de/competition/ii/ → Data set IV, tải bản **1000 Hz** (train, test) và file nhãn test.
2. In `scipy.io.loadmat(file).keys()` xem tên biến; `load_bci2_1000hz` đã tự tìm mảng 3 chiều và tự đưa về `(N, 28, 500)`.
3. **Kiểm tra khớp bản 100 Hz** bằng `sanity_check_against_100hz(X1000_train, X100_train)`: tương quan phải gần 1 (gần 0 là sai thứ tự trial hoặc khác nguồn, KHÔNG được dùng chung nhãn).
4. Chạy: sửa config `"source": "bci2_1000hz"` và điền `bci.train_mat/test_mat/test_labels`, rồi quét `--seq_len 50/100/200/500`.
5. Nếu không tải được: dùng `--seq_len 100/200/500/1000` trên bản 100 Hz (nội suy). Phải ghi rõ trong báo cáo đây chỉ là nội suy, **không thêm thông tin thật**, nên kết luận về Q2 yếu hơn.

## 7. Đầu ra mỗi run
`results/<exp_name>/<tag>/seed{n}.json` (metric + chi phí), `seed{n}_preds.npz` (y_true, y_pred, prob → dùng cho phân tích lỗi), `seed{n}_best.pt` (trọng số tốt nhất → vẽ attention).
