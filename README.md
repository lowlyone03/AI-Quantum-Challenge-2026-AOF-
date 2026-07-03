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
- `feature_engineering.py`: Script tự động cào BCTC 10 năm của các công ty chứng khoán, làm sạch dữ liệu và xuất ra 30+ đặc trưng (features) phục vụ huấn luyện mô hình.
- `Data_Dictionary_NhomA_BDS.xlsx`: Từ điển định nghĩa chi tiết các biến và công thức tính toán tài chính.
- `test_results.csv`: File dữ liệu dạng bảng chứa toàn bộ kết quả sau khi chạy script trích xuất.

### 📊 Giải thích các chỉ số tài chính cốt lõi (Features)
Sau khi chạy script `feature_engineering.py`, file `test_results.csv` sẽ được sinh ra chứa hơn 30 đặc trưng tài chính. Dưới đây là "từ điển mini" giải thích ý nghĩa các cột quan trọng nhất:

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

*(Chi tiết công thức của toàn bộ 30+ biến vui lòng xem trong file `Data_Dictionary_NhomA_BDS.xlsx`)*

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
Mở Terminal/Command Prompt và chạy lệnh sau để cài đặt các thư viện cần thiết:
```bash
pip install vnstock pandas numpy scikit-learn xgboost matplotlib seaborn qiskit qiskit-optimization qiskit-aer cvxpy fastapi uvicorn streamlit
```

### 3. Chạy thử nghiệm trích xuất dữ liệu (Nhóm A)
Để chạy kịch bản tự động tải và tính toán M-Score, Z-Score cho các công ty BĐS mẫu (VHM, NVL, HU1):
```bash
# Đối với Windows PowerShell (Khuyên dùng để tránh lỗi font chữ):
$env:PYTHONIOENCODING="utf-8"; python feature_engineering.py

# Đối với các Terminal khác (Linux/Mac/CMD):
python feature_engineering.py
```
*Lưu ý: Quá trình chạy có thể mất vài giây để kết nối với API của vnstock.*

---
**Dự án đang trong giai đoạn phát triển (Vòng 1 - Xây dựng Baseline).** Mọi đóng góp và cập nhật vui lòng tham khảo bảng kế hoạch tiến độ chung.
