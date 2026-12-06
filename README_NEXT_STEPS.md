# Trạng thái dự án và việc còn lại (cập nhật 06/12/2026)

## Đã hoàn thành
- `configs/lstm_depth1.json`, `lstm_depth2.json`, `lstm_depth3.json` đã sửa `model` thành `lstm` và **đã chạy đủ 10 seed**
  trên bản .ts. Kết quả ở `results_temporal_depth/A_baseline/lstm_depth*_verified_config`, tổng hợp nhiễu loạn ở
  `results_temporal_depth/lstm_depth_perturbation_summary.csv`; số liệu đã đưa vào Bảng 5.1 và 5.19 của báo cáo.
- `configs/tcn_rf13.json`, `tcn_rf17.json`, `tcn_rf29.json` đã sửa `model` thành `tcn` (trước đó ghi nhầm `fcn_example`);
  thêm `configs/tcn_rf61.json`. Tham số mô hình khớp với kết quả trong `results/A_baseline/tcn_rf*`:
  RF13 = 2 tầng, RF29 = 3 tầng, RF61 = 4 tầng (dilation 1/2/4/8), RF17 = 4 tầng với `dilation_base` = 1.
- `configs/fcn_rf25.json`, `fcn_rf49.json` thêm `tag` để kết quả không ghi đè `results/A_baseline/fcn_example`.

## Có code nhưng chưa chạy
- GRU: `src/models/gru.py`, `configs/gru.json`. Chưa có kết quả; báo cáo chỉ nhắc ở mục 7.2.

## Chưa có
- Depthwise CNN (mỗi kênh một bộ lọc riêng). CNN-CI dùng chung bộ lọc cho mọi kênh nên không phải depthwise.
- Thí nghiệm trường tiếp nhận và độ sâu LSTM trên bản 1000 Hz (hiện chỉ có trên bản .ts).

## Lệnh chạy (PowerShell, từ thư mục gốc)
```powershell
python run_seeds.py --config configs/tcn_rf13.json --seeds 0-9
python run_seeds.py --config configs/gru.json --seeds 0-9
```
Lưu ý: chạy lại sẽ ghi vào `results/A_baseline/<tag>` và thay kết quả cũ cùng tên.
