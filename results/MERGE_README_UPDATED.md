# KẾT QUẢ TỔNG HỢP – BẢN CẬP NHẬT

## Q2_length_sweep_official
- Đếm được 200 file JSON kết quả: 4 mô hình × 5 độ dài chuỗi × 10 seed.
- Kiểm tra sự hiện diện của JSON, checkpoint `.pt` và prediction `.npz`: 200/200 bộ ba đầy đủ.
- Đã tái tạo:
  - `q2_length_sweep_per_seed.csv` (200 dòng dữ liệu)
  - `q2_length_sweep_summary.csv` (20 nhóm cấu hình)
  - `q2_length_sweep_partial.csv` (đồng bộ lại thành bản xuất đầy đủ; tên file cũ được giữ để tương thích)
  - `q2_completeness_report.json`

## A_baseline
- Đếm được 120 file JSON: 12 cấu hình × 10 seed.
- Đã tái tạo:
  - `summary.csv` (12 dòng cấu hình)
  - `per_seed.csv` (120 dòng)
  - `significance.csv` (66 so sánh cặp; paired t-test theo seed, hiệu chỉnh Holm)
  - `baseline_completeness_report.json`

## Lưu ý phương pháp
- Các thống kê Accuracy/F1/loss/chi phí được tính từ các file JSON hiện có; không huấn luyện lại mô hình.
- Độ lệch chuẩn dùng sample standard deviation (ddof=1).
- Kiểm định paired t-test trên 10 seed không thay thế kiểm định ghép cặp theo từng mẫu test. Cần thận trọng khi diễn giải p-value.
- Việc có đủ file checkpoint/prediction không tự chứng minh nội dung checkpoint đúng hoặc có thể tái lập chính xác.
- Không xóa các file JSON, checkpoint hoặc prediction gốc.
