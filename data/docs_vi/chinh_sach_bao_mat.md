# Chính Sách Bảo Mật Dữ Liệu & Phân Quyền Nội Bộ (`SEC-DATA-09`)

Quy định bắt buộc của Khối An toàn Thông tin về phân loại tài liệu, mã hóa và ứng phó sự cố rò rỉ dữ liệu.

## Điều 1 — Phân Loại Dữ Liệu Mật Cấp 3 (`SEC-DATA-09`)
- Theo chính sách **`SEC-DATA-09`**, toàn bộ tài liệu thuộc **Mật Cấp 3** (hợp đồng khách hàng, bảng lương, mã nguồn lõi) bị **cấm tuyệt đối** gửi lên các dịch vụ LLM công cộng không có thỏa thuận không lưu log.
- Dữ liệu nhạy cảm phải được mã hóa chuẩn **AES-256** khi lưu trữ và truyền qua giao thức **TLS 1.3** trở lên.

## Điều 2 — Xoay Vòng Khóa Truy Cập & Báo Cáo Rò Rỉ
- Toàn bộ khóa API (API key) và chứng chỉ dịch vụ phải được xoay vòng định kỳ mỗi **90 ngày** thông qua hệ thống quản lý bí mật tập trung.
- Khi phát hiện dấu hiệu rò rỉ dữ liệu mật, nhân viên phải báo cáo khẩn cấp trong vòng **2 giờ** tới Trung tâm Giám sát An toàn Thông tin (**`SOC-VN-01`**).
