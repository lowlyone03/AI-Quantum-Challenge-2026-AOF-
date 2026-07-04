# 🎯 Tổng hợp Khối lượng Công việc - Thành viên A2 (Data Engineer & ML)

**Dự án:** AI-Quantum Challenge 2026 (Nhóm A - Phát hiện gian lận Báo cáo tài chính)
**Vai trò:** Kỹ sư Dữ liệu (Data Engineer) và Kỹ sư Học máy (Machine Learning Engineer)
**Tóm tắt nhiệm vụ:** Biến dữ liệu thô từ internet thành một hệ thống AI dự đoán gian lận chạy được, chính xác và ổn định qua 3 bước lớn: `(1) Lấy & dọn dữ liệu` → `(2) Train & tinh chỉnh mô hình` → `(3) Kiểm chứng`.

---

## 📅 LỘ TRÌNH CÔNG VIỆC CHI TIẾT

### 🥇 Vòng 1 — Sơ loại (08/06 → 30/07/2026)
*Mục tiêu:* Có tập dữ liệu sạch và huấn luyện thành công mô hình cơ sở (Baseline) để lấy kết quả sơ bộ đưa vào hồ sơ đăng ký.

* **Tuần 1–2: Khởi tạo và Thử nghiệm (POC)**
  - [x] Cài đặt môi trường làm việc: `Python`, `vnstock`, `Selenium`, hệ quản trị CSDL `PostgreSQL`.
  - [x] Chạy POC (Proof of Concept): Cào thử dữ liệu của 1 doanh nghiệp mẫu.
  - [x] Phối hợp chia sẻ hạ tầng lấy dữ liệu mã nguồn `vnstock` với nhóm B (Đây là định hướng phối hợp chung của dự án để tiết kiệm 1-2 tuần).

* **Tuần 3–4: Xây dựng Kho dữ liệu (Data Warehouse)**
  - [x] Viết mã tự động tải Báo cáo tài chính (BCTC) theo quý và năm của khoảng **300 doanh nghiệp tiêu biểu** trên sàn HOSE (chu kỳ 10 năm). *(Hoàn thành bước lấy 30 doanh nghiệp BĐS ở Sheet 4 để làm tập Train Vòng 1)*.
  - [x] Thiết lập Data Warehouse với cấu trúc bảng (schema) minh bạch. *(Đã chuyển sang sử dụng MongoDB)*.

* **Tuần 5–6: Xử lý Đặc trưng (Feature Engineering) & Khám phá Dữ liệu (EDA)**
  - [x] Tính toán hàng loạt các chỉ số phát hiện gian lận: *Beneish M-Score*, *Altman Z-Score*. *(Đã tính đủ 33 đặc trưng chuẩn — output: `calculated_features_full.csv`, 91 dòng × 37 cột)*.
  - *(Lưu ý về Dechow/Piotroski F-Score: Kế hoạch chung có nhắc đến F-Score, nhưng trong Bộ Từ điển Dữ liệu (Sheet 3) hiện chỉ chốt 32 đặc trưng mà không có F-Score. Bạn chỉ cần bám sát 32 đặc trưng của Excel, trừ khi nhóm có cập nhật mới).*
  - [x] **Script EDA đã tạo xong:** `MaNguon/eda_analysis.py` (886 dòng). Hỗ trợ 2 chế độ:
    - `--no-labels`: Chạy ngay (phân phối, tương quan, outlier, data coverage)
    - Mặc định: Cần `labels.csv` → boxplot, pairplot, kiểm định Mann-Whitney U
  - [ ] **Chạy EDA đầy đủ** *(Đang chờ file `labels.csv` từ A1 để vẽ biểu đồ so sánh fraud vs non-fraud)*.

* **Tuần 7–8: Huấn luyện Mô hình Cơ sở (Baseline)**
  - [x] **Script training pipeline đã tạo xong:** `MaNguon/train_model.py` (1076 dòng). Bao gồm:
    - 3 mô hình: Logistic Regression, XGBoost, Random Forest
    - SMOTE xử lý mất cân bằng, train/test split theo thời gian
    - AUC-ROC, Confusion Matrix, Feature Importance, SHAP
    - Hỗ trợ `--binary` (2 lớp) và `--multiclass` (3 lớp)
  - [ ] **Chạy train mô hình** *(Chờ `labels.csv` từ A1)*.
  - [ ] Lấy điểm độ chính xác (AUC sơ bộ) để điền vào hồ sơ thi Vòng 1.

---

### 🥈 Vòng 2 — Bán kết (25/08 → 25/10/2026)
*Mục tiêu:* Mở rộng quy mô, nâng cao độ chính xác của AI và đóng gói mã nguồn.

* **Tuần 1–2: Mở rộng toàn thị trường**
  - [ ] Nâng cấp quy mô cào dữ liệu lên tối đa **1.700 doanh nghiệp** (toàn bộ các sàn).
  - [ ] Xử lý làm sạch (cleanup) và điền các giá trị trống (missing data).

* **Tuần 3: Đào tạo AI chuyên sâu**
  - [ ] Xử lý dữ liệu mất cân bằng bằng kỹ thuật `SMOTE` và `Focal loss`.
  - [ ] Kiểm định chéo (Cross-validation) và tinh chỉnh thông số tự động (Hyperparameter tuning) bằng `Optuna`.

* **Tuần 4: Đánh giá Tính công bằng và Giải thích**
  - [ ] Chạy `SHAP analysis` để bắt AI giải thích lý do cảnh báo rủi ro.
  - [ ] Kiểm tra công bằng (Fairness check).

* **Tuần 5: Kiểm chứng Thực tế (Backtest)**
  - [ ] Đưa AI về quá khứ kiểm tra vụ án chấn động của **FLC vào Quý 3/2021**.

* **Tuần 6: Tối ưu Mã nguồn**
  - [ ] Đóng gói toàn bộ mã nguồn thành module chuẩn mực kèm `docstring`.

---

### 🥇 Vòng 3 — Chung kết (25/10 → 10/11/2026)
*Mục tiêu:* Đảm bảo tuyệt đối hệ thống không gặp sự cố khi chạy trực tiếp.

* **Tuần chạy nước rút:**
  - [ ] **Stress test**: Chạy mô hình trên các doanh nghiệp hoàn toàn mới chưa từng xuất hiện trong lúc train (để kiểm tra khả năng tổng quát hóa - generalization trên dữ liệu lạ), để chắc chắn không lỗi/không crash khi demo.

---

## 🛠 CÔNG CỤ CLI ĐÃ SẴN SÀNG

Tất cả các script dưới đây đã được tạo xong và sẵn sàng chạy:

| Script | Mô tả | Lệnh chạy |
|---|---|---|
| `feature_engineering.py` | Cào BCTC + tính 33 đặc trưng | `python MaNguon/feature_engineering.py` |
| `eda_analysis.py` | Phân tích EDA (có/không labels) | `python MaNguon/eda_analysis.py --no-labels` |
| `train_model.py` | Huấn luyện 3 mô hình ML | `python MaNguon/train_model.py --binary` |
| `export_template.py` | Tạo template labels cho A1 | `python MaNguon/export_template.py` |
| `export_features_data.py` | Xuất features từ MongoDB/CSV | `python MaNguon/export_features_data.py` |

**Tùy chọn nâng cao:**
```bash
python MaNguon/feature_engineering.py --source TCBS --years 10   # Nguồn TCBS, 10 năm
python MaNguon/train_model.py --binary --test-year 2024          # Binary, test từ 2024
```

---

## 📊 CHI TIẾT BỘ TỪ ĐIỂN DỮ LIỆU (PHÂN TÍCH TỪ FILE EXCEL)

File `Data_Dictionary_NhomA_BDS.xlsx` chính là "kim chỉ nam" cho việc xử lý dữ liệu của bạn. Đây là nội dung chi tiết của 5 sheet giúp bạn nắm trọn vẹn quy trình:

### 1. Sheet 1: Hướng dẫn (Workflow)
Quy định luồng làm việc mượt mà giữa A1 (Phụ trách tài chính) và A2 (Phụ trách dữ liệu là bạn):
- **Bước 1:** A1 đọc hiểu ý nghĩa các trường dữ liệu và xác định đúng các khái niệm.
- **Bước 2:** Bạn cào dữ liệu thô về, sau đó chạy notebook `feature_engineering.ipynb` để tính toán các đặc trưng (features) dựa trên danh sách doanh nghiệp ở Sheet 4.
- **Bước 3:** A1 đối chiếu các báo cáo, bản án ngoài đời thực và gắn nhãn (label) theo Sheet 5.
- **Bước 4:** Bạn gộp (merge) bảng đặc trưng và cột nhãn lại với nhau để đưa vào huấn luyện mô hình XGBoost.
- **Bước 5:** *(Lưu ý: Bạn không phải mắt xích cuối cùng)* Bạn A3 sẽ bổ sung thêm các features từ NLP (mô hình PhoBERT) trên thuyết minh BCTC để hoàn thiện hệ thống.

### 2. Sheet 2: Trường Báo cáo tài chính (Raw fields)
Chứa danh sách **55 trường dữ liệu thô** cần lấy trực tiếp từ Bảng cân đối kế toán, Kết quả kinh doanh và Lưu chuyển tiền tệ.
- **Đặc thù ngành Bất động sản:** Bạn cần đặc biệt quan tâm đến *Hàng tồn kho* (thường chiếm tới 40-70% tổng tài sản BĐS) và *Người mua trả tiền trước* (dòng tiền đặt cọc của khách hàng).
- **Cờ đỏ cảnh báo:** Các mục "mơ hồ" như *Phải thu ngắn hạn/dài hạn khác* thường là nơi doanh nghiệp cố tình giấu dòng tiền đem cho các sân sau, công ty con vay mượn.

### 3. Sheet 3: Đặc trưng cho Học máy (Features)
Đây là "bài giải" của bạn. Từ 55 trường thô ở Sheet 2, bạn phải viết code tự động tính ra **~32 công thức đặc trưng** làm input cho AI học:
- **Nhóm Beneish M-Score (8 chỉ số):** Đo lường thao túng doanh thu (DSRI), tăng tài sản mơ hồ / tài sản phi cốt lõi (AQI)...
- **Nhóm Altman Z-Score (5 chỉ số):** Đo lường nguy cơ phá sản, thanh khoản.
- **Nhóm đặc thù BĐS (18 chỉ số):** Tỷ lệ tồn kho, đòn bẩy nợ vay, tỷ lệ đặt cọc. Đặc biệt lưu ý `OCF_to_NetIncome` (Lãi giấy) - nếu doanh nghiệp báo lãi khủng nhưng dòng tiền kinh doanh bị âm liên tục thì chắc chắn có vấn đề.
- **Nhóm Sinh lời (2 chỉ số):** ROA và ROE.

### 4. Sheet 4: Danh sách Doanh nghiệp (Dataset ban đầu)
Gồm 30 công ty BĐS được chia làm 3 nhóm để làm tập huấn luyện ban đầu:
- **Nhóm A (Đã có sai phạm/biến cố công khai):** Gồm FLC, ROS, TGG, HU1, ITA... Nhóm này cực kỳ giá trị để AI học nhận diện cờ đỏ hoặc cờ vàng từ các quyết định xử phạt, ngoại trừ của kiểm toán.
- **Nhóm B (Công ty sạch):** Gồm VHM, VIC, KDH, NLG... Các công ty vốn hóa cực lớn, kiểm toán uy tín Big4, dùng làm thước đo cho "người tốt".
- **Nhóm C (Cần xác minh):** Một số công ty quy tự vừa, cần phân tích thêm.

### 5. Sheet 5: Schema gắn nhãn (Labeling)
Quy tắc chấm điểm (target variable) để chia nhóm cho AI học:
- **Nhãn 0 (Bình thường):** Kiểm toán chấp nhận toàn phần, doanh nghiệp sạch.
- **Nhãn 1 (Cờ vàng):** Bị kiểm toán đưa ý kiến ngoại trừ, bị UBCKNN nhắc nhở nhẹ.
- **Nhãn 2 (Cờ đỏ):** Tội phạm thật sự. Bị UBCKNN phạt nặng vì vi phạm BCTC, lãnh đạo bị bắt, hoặc hủy niêm yết (Điển hình như vụ án FLC).

---

## 📖 TỪ ĐIỂN "BÌNH DÂN HỌC VỤ" DÀNH CHO A2

Dưới đây là tóm tắt các thuật ngữ bạn sẽ gặp hằng ngày:

- **`vnstock` / `Selenium`**: Bộ công cụ để tự động cào dữ liệu chứng khoán cực nhanh thay vì copy tay.
- **`Optuna`**: Trợ lý giúp vặn các thông số não bộ AI tự động để nó tìm ra cấu hình thông minh nhất.
- **`SMOTE / Focal loss`**: Chiêu thức ép AI học kỹ dữ liệu. Vì gian lận hiếm hơn doanh nghiệp thường rất nhiều, 2 thuật toán này giúp AI không bị lười và chẩn đoán sai.
- **`SHAP`**: Công cụ "tra khảo" bắt AI giải thích tại sao nó lại kết luận công ty này có rủi ro (Ví dụ: vì tồn kho cao, hay vì nợ nhiều).
- **`Backtest`**: Thử tài tiên tri. Đưa cho AI báo cáo quá khứ (ví dụ năm 2021) xem nó có nhận ra mùi lừa đảo của FLC trước khi vụ án nổ ra hay không.
