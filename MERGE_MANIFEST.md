# BTL CHỦ ĐỀ 5 – NHÓM 02
## Bản hợp nhất từ 3 thành viên

Nguồn đầu vào:
- btl_ch5.tao.zip
- btl_ch5_Ducanh.zip
- btl_ch5_tung1.zip

Quy tắc hợp nhất:
- Dùng bản của Tao làm nền vì toàn bộ đường dẫn trong bản Đức Anh đã có trong bản Tao.
- Bổ sung tất cả tệp riêng của bản Tùng, bao gồm mô hình CNN Channel Independent, LSTM Channel Independent, cấu hình, log, checkpoint và kết quả thực nghiệm.
- Dữ liệu FingerMovements và dữ liệu 1000 Hz chỉ giữ một bản khi nội dung giống hệt nhau.
- Với hai tệp mã nguồn bị khác giữa các bản (`src/models/example_fcn.py`, `src/models/tcn.py`), giữ bản của Tao vì có phần cấu hình bổ sung.
- Loại bỏ `__pycache__`, `.pyc` và tệp ZIP lồng bên trong. Nội dung ZIP lồng đã trùng với các kết quả ở thư mục chính.
- Không tự sửa số liệu thực nghiệm, không tự tạo kết quả còn thiếu.

Lưu ý:
- Đây là bản hợp nhất tệp, chưa phải xác nhận toàn bộ thí nghiệm đã hoàn thành hoặc kết quả đã được kiểm chứng khoa học.
- Các kết quả chạy khác cấu hình/phần cứng được giữ riêng, không gộp thành một bảng chung nếu chưa bảo đảm khả năng so sánh.
