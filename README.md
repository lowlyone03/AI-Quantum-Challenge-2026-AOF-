# 🏆 AI-Quantum Challenge 2026

Dự án tham dự cuộc thi **AI-Quantum Challenge 2026** (Chung kết dự kiến tại Học viện Tài chính). Kho lưu trữ này chứa mã nguồn và tài liệu của cả 2 nhóm A và B.

---

## 🔴 Nhóm A: Phát hiện gian lận BCTC Doanh nghiệp Bất động sản VN
**Mục tiêu:** Xây dựng hệ thống Trí tuệ nhân tạo (AI) giúp phân tích, đánh giá và phát cảnh báo sớm về các dấu hiệu gian lận Báo cáo tài chính (BCTC) của các doanh nghiệp niêm yết thuộc nhóm ngành Bất động sản tại Việt Nam.

### 🌟 Tính năng cốt lõi (Kiến trúc 3 lớp)
1. **Lớp 1 (Định lượng):** Khai thác dữ liệu BCTC qua thư viện `vnstock`. Tự động tính toán các chỉ số kinh điển như **Beneish M-Score**, **Altman Z-Score** và các chỉ số đặc thù ngành BĐS. Huấn luyện mô hình XGBoost phân loại rủi ro.
2. **Lớp 2 (NLP - Định tính):** Sử dụng `PhoBERT` để phân tích ngữ nghĩa của các "Vấn đề kiểm toán then chốt" và thuyết minh BCTC nhằm tìm kiếm các dấu hiệu bất thường về ngôn từ.
3. **Lớp 3 (Network Graph):** Sử dụng đồ thị mạng lưới để vẽ sơ đồ giao dịch bên liên quan, qua đó phát hiện các công ty vệ tinh bất thường.

### 📁 Cấu trúc File (Nhóm A)

```
AI-Quantum Challenge 2026(AOF)/
├── DuLieu/                               # Dữ liệu thô & config
│   ├── Data_Dictionary_NhomA_BDS.xlsx    # Từ điển định nghĩa chi tiết các biến & công thức
│   └── tickers_bds.csv                   # [MỚI] Config danh sách 30 mã CK BĐS (phân nhóm A/B/C)
│
├── MaNguon/                              # Mã nguồn chính
│   ├── feature_engineering.py            # Script tự động cào BCTC + tính 33 đặc trưng
│   ├── eda_analysis.py                   # [MỚI] Phân tích khám phá dữ liệu (EDA)
│   ├── train_model.py                    # [MỚI] Pipeline huấn luyện mô hình ML
│   ├── test_validation.py                # Kiểm tra tính hợp lệ của dữ liệu
│   ├── export_features_data.py           # Xuất dữ liệu features từ MongoDB/CSV
│   └── export_template.py               # Tạo file template labels cho A1
│
├── TaiLieu/                              # Tài liệu dự án
│   ├── KhoiLuongCongViec_A2.md           # Lộ trình công việc chi tiết cho A2
│   ├── Nhat_ky_cong_viec.md              # Nhật ký tiến độ theo ngày
│   ├── TongHop_ThuatToan_CongThuc.md     # Tổng hợp tất cả thuật toán & công thức
│   └── ...                               # Các tài liệu Word, PDF khác
│
├── KetQua/                               # [MỚI] Thư mục output
│   ├── EDA/                              # Biểu đồ EDA (tạo khi chạy eda_analysis.py)
│   ├── Models/                           # Mô hình .joblib (tạo khi chạy train_model.py)
│   └── Training/                         # Biểu đồ ROC, confusion matrix, etc.
│
├── TriThuc/                              # Tri thức tham khảo (hiện trống)
├── FileTam/                              # File tạm (test_results.csv, extracted_text, etc.)
│
├── calculated_features_full.csv          # Output chính: 91 dòng × 37 cột (30 DN × ~3 năm)
├── template_labels.csv                   # Template gửi A1 điền nhãn gian lận
└── README.md                             # File này
```

### 📊 Giải thích các chỉ số tài chính cốt lõi (Features)
Sau khi chạy script `feature_engineering.py`, file `calculated_features_full.csv` sẽ được sinh ra chứa 33 đặc trưng tài chính. Dưới đây là "từ điển mini" giải thích ý nghĩa các cột quan trọng nhất:

**1. Nhóm chỉ số phá sản (Altman Z-Score)**
- `Z_Score`: Điểm tổng hợp rủi ro phá sản.
  - `< 1.1`: Vùng nguy hiểm (Distress) - Rủi ro vỡ nợ, cạn kiệt thanh khoản rất cao.
  - `1.1` đến `2.6`: Vùng cảnh báo (Grey).
  - `> 2.6`: Vùng an toàn (Safe).
- `Z_Zone`: Phân loại vùng rủi ro bằng chữ (Distress, Grey, Safe) để dễ nhận diện.

**2. Nhóm chỉ số gian lận (Beneish M-Score)**
- `M_Score`: Điểm tổng hợp rủi ro thao túng BCTC. (Nếu **> -1.78**: Cảnh báo có dấu hiệu xào nấu lợi nhuận ảo).
- `DSRI` (Days Sales in Receivables Index): Chỉ số thao túng khoản phải thu. Đo lường việc nhồi nhét doanh thu ảo bằng cách bán chịu.
- `AQI` (Asset Quality Index): Tỷ lệ tài sản vô hình/ảo trên tổng tài sản. Đo lường rủi ro vốn hóa chi phí.

**3. Nhóm đặc thù Bất Động Sản**
- `Inventory_Ratio`: (Tồn kho / Tổng tài sản). Rất quan trọng với BĐS. Tồn kho quá cao chứng tỏ dự án đang đắp chiếu, dòng tiền bị chôn vùi.
- `CustAdvance_Ratio`: (Người mua trả trước / Tổng nợ). Đặc thù BĐS Việt Nam: Khách đóng tiền theo tiến độ trước khi nhận nhà. Tỷ lệ này cao chứng tỏ DN bán hàng cực tốt, dòng tiền khỏe.
- `Debt_to_Equity`: (Nợ vay / Vốn chủ sở hữu). Đo lường rủi ro dùng đòn bẩy. Đòn bẩy cao rất dễ đứt gãy thanh khoản khi thị trường đóng băng.

**4. Nhóm chất lượng lợi nhuận (Earnings Quality)**
- `OCF_to_NetIncome`: (Dòng tiền HĐKD / Lợi nhuận sau thuế). Nếu Lợi nhuận cao ngất ngưởng nhưng dòng tiền âm (tỷ lệ < 0), chứng tỏ DN chỉ "lãi trên giấy", không thu được tiền tươi.
- `Rev_vs_Receivable_Gap`: Chênh lệch giữa Tốc độ tăng doanh thu và Tốc độ tăng khoản phải thu. Mánh khóe ghi nhận khống doanh thu.

*(Chi tiết công thức của toàn bộ 33 biến vui lòng xem trong file `Data_Dictionary_NhomA_BDS.xlsx` hoặc `TongHop_ThuatToan_CongThuc.md`)*

---

## 🔵 Nhóm B: Quantum Portfolio Optimization
**Mục tiêu:** Ứng dụng Điện toán lượng tử (Quantum Computing) thông qua thuật toán **QAOA** (Quantum Approximate Optimization Algorithm) để giải quyết bài toán tối ưu hóa danh mục đầu tư cho nhóm cổ phiếu VN30. 

### 🌟 Tính năng cốt lõi
- Khắc phục giới hạn của mô hình truyền thống (Markowitz Mean-Variance) khi thêm các ràng buộc thực tế: Số lượng mã cổ phiếu giới hạn (Cardinality) và Giao dịch theo lô chẵn (Integer lot constraint).
- So sánh hiệu năng mô phỏng lượng tử (trên Qiskit Aer) với các bộ giải cổ điển (MIQP qua Gurobi/CVXPY).
- Dashboard giao diện cho phép nhập khẩu vị rủi ro và nhận về danh mục tối ưu.

---

## 🛠 Hướng dẫn Cài đặt & Chạy dự án

### 1. Yêu cầu hệ thống
- **Python:** Khuyến nghị phiên bản **3.11** hoặc **3.12**.
- Hệ điều hành: Windows / macOS / Linux.

### 2. Cài đặt thư viện

**Nhóm A (Phát hiện gian lận BCTC):**
```bash
pip install vnstock pandas numpy scikit-learn xgboost matplotlib seaborn scipy imbalanced-learn joblib shap
```

**Nhóm B (Quantum Optimization):**
```bash
pip install qiskit qiskit-optimization qiskit-aer cvxpy fastapi uvicorn streamlit
```

### 3. Chạy Pipeline Nhóm A (từ đầu)

```bash
# Bước 1: Cào dữ liệu & tính đặc trưng (5-10 phút)
$env:PYTHONIOENCODING="utf-8"; python MaNguon/feature_engineering.py

# Bước 2: Tạo file template gửi cho A1 điền nhãn
$env:PYTHONIOENCODING="utf-8"; python MaNguon/export_template.py

# Bước 3: Chạy EDA sơ bộ (chạy ngay, không cần labels)
$env:PYTHONIOENCODING="utf-8"; python MaNguon/eda_analysis.py --no-labels

# Bước 4: Khi A1 gửi labels.csv → EDA đầy đủ
$env:PYTHONIOENCODING="utf-8"; python MaNguon/eda_analysis.py

# Bước 5: Huấn luyện mô hình
$env:PYTHONIOENCODING="utf-8"; python MaNguon/train_model.py --binary
```

### 4. Tùy chọn nâng cao

```bash
# Dùng nguồn TCBS (có thể nhiều năm dữ liệu hơn VCI)
python MaNguon/feature_engineering.py --source TCBS --years 10

# Train multiclass (3 lớp: bình thường, cờ vàng, cờ đỏ)
python MaNguon/train_model.py --multiclass

# Tùy chỉnh năm cutoff cho test set
python MaNguon/train_model.py --binary --test-year 2024
```

---

## 📋 Trạng thái hiện tại (Cập nhật: 03/07/2026)

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Cào dữ liệu 30 DN BĐS | ✅ Hoàn thành | 91 dòng × 37 cột |
| Feature Engineering (33 đặc trưng) | ✅ Hoàn thành | M-Score, Z-Score, BĐS-specific |
| MongoDB Data Warehouse | ✅ Hoàn thành | Có fallback CSV-only |
| Script EDA | ✅ Sẵn sàng | Chờ labels để chạy đầy đủ |
| Script Training Pipeline | ✅ Sẵn sàng | LR + XGBoost + RF + SMOTE + SHAP |
| **Labels từ A1** | ⏳ **Đang chờ** | **Blocker chính** |
| NLP (PhoBERT) — Lớp 2 | 🔲 Chưa bắt đầu | Phụ trách: A3 |
| Network Graph — Lớp 3 | 🔲 Chưa bắt đầu | Phụ trách: A3 |

---
**Dự án đang trong giai đoạn phát triển (Vòng 1 - Xây dựng Baseline).** Mọi đóng góp và cập nhật vui lòng tham khảo bảng kế hoạch tiến độ chung.
