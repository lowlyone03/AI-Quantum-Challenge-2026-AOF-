# 📔 Nhật ký Công việc - Nhóm A (Thành viên A2)
**Ngày thực hiện:** 09/06/2026
**Dự án:** AI-Quantum Challenge 2026 - Phát hiện gian lận BCTC Bất động sản

Đây là tóm tắt toàn bộ lịch sử trò chuyện và các thành quả mà chúng ta đã đạt được trong phiên làm việc vừa rồi.

---

## 1. Tìm hiểu và Lên kế hoạch
- AI đã đọc và hiểu toàn bộ kiến trúc dự án thông qua tài liệu Word của nhóm.
- Xác định rõ vai trò của **Thành viên A2 (Data Engineer / ML Engineer)**: Tập trung vào cào dữ liệu, xử lý Data Pipeline và huấn luyện mô hình phân loại XGBoost.
- Đã tạo riêng một file `task.md` (Checklist công việc) để A2 có thể theo dõi tiến độ từ Vòng 1 đến Vòng 3.

## 2. Cài đặt Môi trường
- Gặp lỗi thiếu file build (wheel) với Python 3.14, sau đó đã chuyển sang **Python 3.12** thành công.
- Cài đặt đầy đủ bộ công cụ cần thiết cho cả 2 nhóm A và B: `vnstock`, `pandas`, `xgboost`, `qiskit`, `cvxpy`, v.v.

## 3. Sửa lỗi & Hoàn thành POC (Chạy thử nghiệm)
- Phát hiện thư viện `vnstock` thay đổi API khiến dữ liệu trả về bị lỗi `NaN`.
- **Thành quả sửa lỗi trên file `feature_engineering.py`:**
  - Cập nhật hàm `process_df` để lật ngược bảng dữ liệu cho đúng định dạng cũ.
  - Cập nhật (mapping) lại tên của hơn 20 cột dữ liệu Tiếng Việt (Ví dụ: Đổi "TỔNG TÀI SẢN" thành "TỔNG CỘNG TÀI SẢN").
  - Xử lý triệt để các cảnh báo chữ đỏ (Deprecation Warning) rườm rà của `vnstock` bằng cách định tuyến lại bảng mã `UTF-8`.
- Thay vì in hàng loạt số liệu rối mắt ra màn hình đen Terminal, luồng code đã được cấu hình lại để tự động lưu kết quả sạch sẽ vào file **`test_results.csv`**.

## 4. Giải thích Phân tích Dữ liệu
- AI đã "phiên dịch" ý nghĩa của các con số được trích xuất:
  - **Z-Score (Phá sản):** Novaland (NVL) cảnh báo đỏ ở mức 0.45.
  - **M-Score (Gian lận):** HU1 (năm 2025) vọt lên mức -0.985 (Nghi ngờ xào nấu).
  - **Tồn kho:** NVL kẹt 61% tài sản vào tồn kho, trong khi VHM chỉ có 9%.

## 5. Viết Tài Liệu (Documentation)
- Đã tạo thành công file **`README.md`** bao quát toàn bộ dự án, kiến trúc hệ thống, cách cài đặt và giải thích chi tiết các "từ điển" tính năng tài chính.

---

## 🚀 Bước tiếp theo cần làm (Tuần 3-4)
1. **Chạy Batch Processing:** Mở khóa đoạn code chạy toàn bộ ngành BĐS.
2. **Mở rộng 300 mã:** Lấy dữ liệu các ngành khác làm tập đối chứng.
3. **Chuyển sang Quý:** Đổi `period="year"` thành `period="quarter"` để nhân khối lượng dữ liệu lên mức 12.000 dòng.
