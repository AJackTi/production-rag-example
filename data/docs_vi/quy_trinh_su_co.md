# Sổ Tay Ứng Phó Sự Cố Cổng Thanh Toán (`OPS-PAY-500`)

Hướng dẫn kỹ thuật trực vận hành SRE cho hệ thống thanh toán chuyển khoản nhanh và đối soát liên ngân hàng.

## Điều 1 — Xử Lý Lỗi Hết Thời Gian Chờ (`ERR-VN-504`)
- Khi hệ thống ghi nhận mã lỗi **`ERR-VN-504`** (hết thời gian chờ kết nối cổng thanh toán liên ngân hàng NAPAS vượt ngưỡng 5 giây), bộ cân bằng tải phải tự động chuyển lưu lượng sang **cổng dự phòng sau 30 giây**.
- Kỹ sư trực ban kích hoạt quy trình **`OPS-PAY-500`**, kiểm tra hàng đợi giao dịch treo và không tự ý hoàn tác giao dịch khi chưa đối soát mã tham chiếu ngân hàng.

## Điều 2 — Cam Kết SLA & Thông Báo Khách Hàng
- Hệ thống thanh toán cam kết mức sẵn sàng **SLA 99.95%** tính theo tháng dương lịch.
- Nếu sự cố ảnh hưởng trên 1% lưu lượng giao dịch, đội vận hành phải gửi thông báo trạng thái cho khách hàng doanh nghiệp trong vòng **15 phút** kể từ lúc phát hiện.
