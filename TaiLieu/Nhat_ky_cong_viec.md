# 📔 Nhật ký Công việc - Nhóm A (Thành viên A2)
**Dự án:** AI-Quantum Challenge 2026 - Phát hiện gian lận BCTC Bất động sản

Đây là tóm tắt toàn bộ lịch sử làm việc và các thành quả đã đạt được theo từng phiên.

---

## 📅 Phiên 1 — Ngày 09/06/2026: Khởi tạo & POC

### 1. Tìm hiểu và Lên kế hoạch
- AI đã đọc và hiểu toàn bộ kiến trúc dự án thông qua tài liệu Word của nhóm.
- Xác định rõ vai trò của **Thành viên A2 (Data Engineer / ML Engineer)**: Tập trung vào cào dữ liệu, xử lý Data Pipeline và huấn luyện mô hình phân loại XGBoost.
- Đã tạo riêng một file `task.md` (Checklist công việc) để A2 có thể theo dõi tiến độ từ Vòng 1 đến Vòng 3.

### 2. Cài đặt Môi trường
- Gặp lỗi thiếu file build (wheel) với Python 3.14, sau đó đã chuyển sang **Python 3.12** thành công.
- Cài đặt đầy đủ bộ công cụ cần thiết cho cả 2 nhóm A và B: `vnstock`, `pandas`, `xgboost`, `qiskit`, `cvxpy`, v.v.

### 3. Sửa lỗi & Hoàn thành POC (Chạy thử nghiệm)
- Phát hiện thư viện `vnstock` thay đổi API khiến dữ liệu trả về bị lỗi `NaN`.
- **Thành quả sửa lỗi trên file `feature_engineering.py`:**
  - Cập nhật hàm `process_df` để lật ngược bảng dữ liệu cho đúng định dạng cũ.
  - Cập nhật (mapping) lại tên của hơn 20 cột dữ liệu Tiếng Việt (Ví dụ: Đổi "TỔNG TÀI SẢN" thành "TỔNG CỘNG TÀI SẢN").
  - Xử lý triệt để các cảnh báo chữ đỏ (Deprecation Warning) rườm rà của `vnstock` bằng cách định tuyến lại bảng mã `UTF-8`.
- Luồng code được cấu hình lại để tự động lưu kết quả sạch sẽ vào file `test_results.csv`.

### 4. Giải thích Phân tích Dữ liệu
- AI đã "phiên dịch" ý nghĩa của các con số được trích xuất:
  - **Z-Score (Phá sản):** Novaland (NVL) cảnh báo đỏ ở mức 0.45.
  - **M-Score (Gian lận):** HU1 (năm 2025) vọt lên mức -0.985 (Nghi ngờ xào nấu).
  - **Tồn kho:** NVL kẹt 61% tài sản vào tồn kho, trong khi VHM chỉ có 9%.

### 5. Viết Tài Liệu (Documentation)
- Đã tạo thành công file **`README.md`** bao quát toàn bộ dự án.

---

## 📅 Phiên 2 — Ngày 03/07/2026: Batch Processing & Chuẩn bị Pipeline

### 1. Chạy Batch Processing toàn bộ 30 DN BĐS
- Đã chạy thành công `feature_engineering.py` cho toàn bộ **30 doanh nghiệp BĐS**.
- **Kết quả:** 91 dòng × 37 cột → lưu tại `calculated_features_full.csv`.
- Dữ liệu đã được winsorize (clip percentile 1%-99%) để xử lý outlier cực đoan.
- Đã lưu song song vào MongoDB (collection: `calculated_features`).

### 2. Tạo file Template Labels cho A1
- Đã chạy `export_template.py` → sinh file `template_labels.csv` (91 dòng).
- File sẵn sàng gửi cho A1 để điền nhãn gian lận (0/1/2).

### 3. Refactor `feature_engineering.py` (thay đổi lớn)
- ✅ **Thêm `if __name__ == "__main__":` guard** — Module có thể import mà không trigger batch.
- ✅ **Thêm CLI arguments** qua `argparse`:
  - `--source VCI|TCBS` — chọn nguồn dữ liệu (TCBS có thể nhiều năm hơn).
  - `--years N` — số năm lấy cho mỗi DN (mặc định: 8).
  - `--tickers-csv PATH` — đọc danh sách mã CK từ file config.
  - `--output PATH` — tùy chỉnh đường dẫn file CSV đầu ra.
- ✅ **MongoDB fallback** — Nếu MongoDB không chạy → tự động chuyển sang chế độ CSV-only, không crash.
- ✅ **Đọc tickers từ CSV** — Tạo `DuLieu/tickers_bds.csv` thay vì hardcode 30 mã trong code.
- ✅ **Tách hàm** — Chia code thành các hàm tái sử dụng: `postprocess_dataset()`, `save_results()`, `load_tickers_from_csv()`.

### 4. Tạo mới Script EDA (`eda_analysis.py` — 886 dòng)
Script phân tích khám phá dữ liệu đầy đủ, hỗ trợ 2 chế độ:
- **`--no-labels`**: Chạy ngay được (không cần chờ A1):
  - Thống kê tổng quan, phân phối đặc trưng, correlation heatmap
  - Phát hiện outlier (IQR method), data coverage theo DN
- **Mặc định** (cần `labels.csv`):
  - Phân phối nhãn, boxplot so sánh fraud vs non-fraud
  - Kiểm định Mann-Whitney U, pairplot top features
  - Correlation heatmap theo từng nhóm nhãn

### 5. Tạo mới Training Pipeline (`train_model.py` — 1076 dòng)
Pipeline huấn luyện ML hoàn chỉnh:
- **3 mô hình:** Logistic Regression (baseline), XGBoost, Random Forest
- **Train/test split theo thời gian** (tránh data leakage)
- **SMOTE** xử lý dữ liệu mất cân bằng
- **Đánh giá:** AUC-ROC, Confusion Matrix, Classification Report
- **Feature Importance** + SHAP analysis (optional)
- **Cross-validation:** StratifiedKFold
- **2 chế độ:** `--binary` (gộp cờ vàng + đỏ) hoặc `--multiclass` (3 lớp)
- **Tự động lưu** mô hình tốt nhất (`.joblib`), metrics report, biểu đồ

### 6. Cập nhật các script phụ trợ
- **`export_features_data.py`**: Thêm MongoDB fallback + đường dẫn tự detect.
- **`export_template.py`**: Thêm MongoDB fallback + hướng dẫn chi tiết cho A1.

### 7. Cập nhật tài liệu
- **`README.md`**: Cập nhật cấu trúc project, thêm bảng trạng thái, hướng dẫn chạy pipeline.
- **`KhoiLuongCongViec_A2.md`**: Đánh dấu hoàn thành các task mới.
- **`Nhat_ky_cong_viec.md`**: Bổ sung phiên 2 (file này).

---

## 🚀 Bước tiếp theo cần làm

### Ưu tiên 1 — Đang chờ (Blocker)
1. **Nhận file `labels.csv` từ A1** — đây là blocker chính cho toàn bộ pipeline ML.

### Ưu tiên 2 — Làm ngay khi có labels
2. **Chạy EDA đầy đủ:** `python MaNguon/eda_analysis.py`
3. **Train mô hình baseline:** `python MaNguon/train_model.py --binary`
4. **Lấy điểm AUC sơ bộ** để điền vào hồ sơ thi Vòng 1.

### Ưu tiên 3 — Nâng cao (Vòng 2)
5. **Thử nguồn TCBS:** `python MaNguon/feature_engineering.py --source TCBS --years 10`
6. **Mở rộng 300 DN** từ các ngành khác làm tập đối chứng.
7. **Chuyển sang dữ liệu Quý** (`period="quarter"`) để tăng lượng dữ liệu.
