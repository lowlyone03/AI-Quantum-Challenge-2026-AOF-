# 📐 Tổng hợp Thuật toán & Công thức Tính toán

**Dự án:** AI-Quantum Challenge 2026 (Nhóm A + Nhóm B)  
**Ngày tạo:** 03/07/2026  
**Mục đích:** Liệt kê chi tiết và giải thích dễ hiểu tất cả các thuật toán, công thức, chỉ số tài chính được sử dụng trong dự án.

---

## MỤC LỤC

1. [NHÓM A — Phát hiện gian lận BCTC](#nhóm-a--phát-hiện-gian-lận-bctc)
   - [1.1. Beneish M-Score (8 chỉ số + 1 tổng hợp)](#11-beneish-m-score)
   - [1.2. Altman Z-Score (5 chỉ số + 1 tổng hợp)](#12-altman-z-score)
   - [1.3. Chỉ số đặc thù Bất động sản (18 chỉ số)](#13-chỉ-số-đặc-thù-bất-động-sản)
   - [1.4. Chỉ số Sinh lời (2 chỉ số)](#14-chỉ-số-sinh-lời)
   - [1.5. Xử lý dữ liệu — Winsorize](#15-xử-lý-dữ-liệu--winsorize)
   - [1.6. Thuật toán Học máy (Machine Learning)](#16-thuật-toán-học-máy)
   - [1.7. Kỹ thuật Xử lý mất cân bằng dữ liệu](#17-kỹ-thuật-xử-lý-mất-cân-bằng-dữ-liệu)
   - [1.8. Phân tích NLP (Lớp 2)](#18-phân-tích-nlp-lớp-2)
   - [1.9. Phân tích Đồ thị mạng lưới (Lớp 3)](#19-phân-tích-đồ-thị-mạng-lưới-lớp-3)
2. [NHÓM B — Quantum Portfolio Optimization](#nhóm-b--quantum-portfolio-optimization)
   - [2.1. Markowitz Mean-Variance](#21-markowitz-mean-variance)
   - [2.2. QUBO (Quadratic Unconstrained Binary Optimization)](#22-qubo)
   - [2.3. QAOA (Quantum Approximate Optimization Algorithm)](#23-qaoa)
   - [2.4. Chỉ số đánh giá Backtest](#24-chỉ-số-đánh-giá-backtest)
3. [Hàm tiện ích (Utility Functions)](#3-hàm-tiện-ích)
4. [Schema gắn nhãn](#4-schema-gắn-nhãn)

---

## NHÓM A — Phát hiện gian lận BCTC

> **Mục tiêu:** Xây dựng hệ thống AI cảnh báo sớm rủi ro gian lận Báo cáo tài chính của doanh nghiệp BĐS niêm yết Việt Nam.

### 1.1. Beneish M-Score

> **Nguồn gốc:** Beneish (1999) — Mô hình phát hiện thao túng lợi nhuận.  
> **Nguyên lý:** So sánh 8 chỉ số tài chính giữa **năm t** (hiện tại) với **năm t-1** (năm trước). Nếu điểm tổng hợp M-Score > -1.78 → nghi vấn gian lận.

#### 1) DSRI — Days Sales in Receivables Index (Chỉ số thao túng khoản phải thu)

```
DSRI = (Phải thu / Doanh thu thuần)ₜ  ÷  (Phải thu / Doanh thu thuần)ₜ₋₁
```

| Thành phần | Nguồn dữ liệu |
|---|---|
| Phải thu (AR) | Bảng CĐKT → "Các khoản phải thu" |
| Doanh thu thuần (Sales) | KQKD → "Doanh thu thuần" |

- **Ý nghĩa:** Đo lường việc doanh nghiệp có đang "nhồi nhét" doanh thu ảo bằng cách bán chịu bất thường hay không.
- **Ngưỡng cảnh báo:** DSRI > **1.465** → đáng ngờ.
- **Cách đọc:** Nếu tỷ lệ phải thu/doanh thu năm nay cao hơn năm trước → doanh nghiệp có thể đang ghi nhận doanh thu nhưng chưa thu được tiền thật.

---

#### 2) GMI — Gross Margin Index (Chỉ số biên lợi nhuận gộp)

```
Biên LN gộp (GM) = (Doanh thu thuần - |Giá vốn hàng bán|) / Doanh thu thuần

GMI = GM(t-1) / GM(t)
```

| Thành phần | Nguồn dữ liệu |
|---|---|
| Giá vốn hàng bán (COGS) | KQKD → "Giá vốn hàng bán" *(lấy trị tuyệt đối vì vnstock trả số âm)* |

- **Ý nghĩa:** Biên lợi nhuận giảm → doanh nghiệp có động lực thao túng số liệu để trông đẹp hơn.
- **Ngưỡng cảnh báo:** GMI > **1.193** → biên lợi nhuận đang xấu đi, cần cảnh giác.

---

#### 3) AQI — Asset Quality Index (Chỉ số chất lượng tài sản)

```
Chất lượng TS (AQ) = (Tổng TS - TS ngắn hạn - TS cố định) / Tổng TS

AQI = AQ(t) / AQ(t-1)
```

| Thành phần | Nguồn dữ liệu |
|---|---|
| Tổng tài sản (TA) | Bảng CĐKT → "TỔNG CỘNG TÀI SẢN" |
| TS ngắn hạn | Bảng CĐKT → "TÀI SẢN NGẮN HẠN" |
| TS cố định (PPE) | Bảng CĐKT → "Tài sản cố định" |

- **Ý nghĩa:** Tỷ lệ tài sản "mơ hồ" (không phải tiền mặt, không phải nhà xưởng) tăng lên → doanh nghiệp có thể đang vốn hóa chi phí để thổi phồng tài sản.
- **Ngưỡng cảnh báo:** AQI > **1.254**

---

#### 4) SGI — Sales Growth Index (Chỉ số tăng trưởng doanh thu)

```
SGI = Doanh thu thuần(t) / Doanh thu thuần(t-1)
```

- **Ý nghĩa:** Doanh thu tăng trưởng đột ngột bất thường cũng là một dấu hiệu cảnh báo.
- **Ngưỡng cảnh báo:** SGI > **1.607** (doanh thu tăng >60% so với năm trước)

---

#### 5) DEPI — Depreciation Index (Chỉ số khấu hao)

```
Tỷ lệ khấu hao = Khấu hao / (Khấu hao + TS cố định)

DEPI = Tỷ lệ khấu hao(t-1) / Tỷ lệ khấu hao(t)
```

| Thành phần | Nguồn dữ liệu |
|---|---|
| Khấu hao (Dep) | LCTT → "Khấu hao TSCĐ và BĐSĐT" |

- **Ý nghĩa:** Doanh nghiệp cố tình giảm khấu hao (kéo dài thời gian khấu hao tài sản) để tăng lợi nhuận trên giấy.
- **Ngưỡng cảnh báo:** DEPI > **1.077**

---

#### 6) SGAI — SG&A Index (Chỉ số chi phí bán hàng & quản lý)

```
SGAI = (SGA / Doanh thu thuần)ₜ  ÷  (SGA / Doanh thu thuần)ₜ₋₁

Trong đó: SGA = Chi phí bán hàng + Chi phí quản lý doanh nghiệp
```

- **Ý nghĩa:** Chi phí SGA tăng nhanh hơn doanh thu → hiệu quả hoạt động giảm.
- **Ngưỡng cảnh báo:** SGAI > **1.041**

---

#### 7) LVGI — Leverage Index (Chỉ số đòn bẩy)

```
Đòn bẩy (LEV) = (Nợ dài hạn + Nợ ngắn hạn) / Tổng tài sản

LVGI = LEV(t) / LEV(t-1)
```

- **Ý nghĩa:** Đòn bẩy tài chính tăng → rủi ro vỡ nợ tăng, doanh nghiệp có thể đang vay mượn để che đậy tình hình xấu.
- **Ngưỡng cảnh báo:** LVGI > **1.111**

---

#### 8) TATA — Total Accruals to Total Assets (Dồn tích trên Tổng tài sản)

```
TATA = (Lợi nhuận sau thuế - Dòng tiền HĐKD) / Tổng tài sản
```

| Thành phần | Nguồn dữ liệu |
|---|---|
| Lợi nhuận sau thuế (NI) | KQKD → "Lãi/(lỗ) thuần sau thuế" |
| Dòng tiền HĐKD (OCF) | LCTT → "Lưu chuyển tiền tệ ròng từ các hoạt động sản xuất kinh doanh" |

- **Ý nghĩa:** Khoản dồn tích cao (lợi nhuận lớn hơn nhiều so với dòng tiền thực thu) là dấu hiệu mạnh nhất của "lãi giấy" — lợi nhuận không có tiền mặt thật.
- **Ngưỡng cảnh báo:** TATA > **0.031**

---

#### 9) M-Score — Điểm tổng hợp Beneish

```
M-Score = -4.840
         + 0.920 × DSRI
         + 0.528 × GMI
         + 0.404 × AQI
         + 0.892 × SGI
         + 0.115 × DEPI
         - 0.172 × SGAI
         + 4.679 × TATA
         - 0.327 × LVGI
```

- **Ý nghĩa:** Điểm tổng hợp kết hợp tất cả 8 chỉ số trên.
- **Ngưỡng cảnh báo:** M-Score > **-1.78** → **NGHI VẤN GIAN LẬN** (M_Score_Flag = 1)
- **Lưu ý code:** Nếu một chỉ số thành phần bị NaN (thiếu dữ liệu), mặc định thay bằng 0 trong phép tính tổng.

---

### 1.2. Altman Z-Score

> **Nguồn gốc:** Altman (1968), phiên bản Z'-Score cho doanh nghiệp tư nhân.  
> **Nguyên lý:** Dự báo xác suất phá sản dựa trên 5 tỷ số tài chính.

#### Các biến thành phần:

| # | Biến | Công thức | Ý nghĩa |
|---|---|---|---|
| 1 | X1 | Vốn lưu động / Tổng TS | Khả năng thanh khoản |
| 2 | X2 | Lợi nhuận giữ lại / Tổng TS | Mức tích lũy của doanh nghiệp |
| 3 | X3 | EBIT / Tổng TS | Khả năng sinh lời từ tài sản |
| 4 | X4 | Vốn chủ sở hữu / Tổng nợ phải trả | "Đệm vốn" bảo vệ chủ nợ |
| 5 | X5 | Doanh thu thuần / Tổng TS | Vòng quay tài sản |

**Chi tiết tính từng biến:**

```
Vốn lưu động (WC) = Tài sản ngắn hạn - Nợ ngắn hạn

EBIT = Lãi/(lỗ) trước thuế + Chi phí lãi vay

Lợi nhuận giữ lại (RE) = Lãi chưa phân phối
   (hoặc = LNST chưa phân phối lũy kế đến cuối kỳ trước + LNST chưa phân phối kỳ này)
```

#### Công thức Z-Score tổng hợp:

```
Z-Score = 0.717 × X1  +  0.847 × X2  +  3.107 × X3  +  0.420 × X4  +  0.998 × X5
```

#### Cách đọc kết quả:

| Khoảng | Phân loại | Ý nghĩa |
|---|---|---|
| Z < **1.23** | 🔴 Vùng nguy hiểm (Distress) | Rủi ro vỡ nợ, cạn kiệt thanh khoản rất cao |
| 1.23 ≤ Z < **2.9** | 🟡 Vùng xám (Grey) | Cần theo dõi sát, chưa rõ ràng |
| Z ≥ **2.9** | 🟢 Vùng an toàn (Safe) | Tình hình tài chính lành mạnh |

> **⚠️ Lưu ý đặc biệt cho ngành BĐS:** Ngưỡng gốc của Altman (1.23/2.9) được thiết kế cho DN sản xuất Mỹ, **không phù hợp** hoàn toàn với ngành BĐS Việt Nam. DN BĐS có vòng quay tài sản (X5) và biên lợi nhuận (X3) thấp tự nhiên → 96% DN đều rơi vào Distress/Grey kể cả VHM (DN sạch nhất). Vì vậy, dự án giữ Z-Score dạng **số liên tục** để XGBoost tự tìm ngưỡng tối ưu cho ngành.

---

### 1.3. Chỉ số đặc thù Bất động sản

> Đây là các tỷ số tài chính được thiết kế **riêng cho ngành BĐS**, không có trong các framework chuẩn quốc tế.

#### 📦 Nhóm Hàng tồn kho (Inventory Analytics)

| # | Chỉ số | Công thức | Ngưỡng cảnh báo | Ý nghĩa |
|---|---|---|---|---|
| 16 | **Inventory_Ratio** | Hàng tồn kho / Tổng TS | > 70% bất thường | Tỷ trọng tồn kho — BĐS thường 40-70% |
| 17 | **Inventory_Growth** | (Tồn kho(t) - Tồn kho(t-1)) / Tồn kho(t-1) | > 50% mà DT không tăng = 🔴 | Tăng tồn kho mà không bán được |
| 18 | **Inventory_to_Revenue** | Hàng tồn kho / Doanh thu thuần | > 5 (kho = 5 năm DT) | Đo mức ứ đọng hàng |
| 19 | **Days_Inventory** | (Hàng tồn kho / \|Giá vốn\|) × 365 | > 1000 ngày = đáng ngờ | Số ngày giải phóng tồn kho |

---

#### 🏠 Nhóm Khách hàng trả trước (Customer Advances)

| # | Chỉ số | Công thức | Ngưỡng cảnh báo | Ý nghĩa |
|---|---|---|---|---|
| 20 | **CustAdvance_Ratio** | Người mua trả trước / Tổng nợ phải trả | — | Kho doanh thu tương lai |
| 21 | **CustAdvance_Growth** | (CA(t) - CA(t-1)) / CA(t-1) | Giảm đột ngột = dự án không bán được | Động lực bán hàng |
| 22 | **CustAdvance_to_Inventory** | Người mua trả trước / Hàng tồn kho | — | % tồn kho đã có khách đặt cọc |

> **Đặc thù BĐS Việt Nam:** Khách hàng đóng tiền theo tiến độ trước khi nhận nhà. Tỷ lệ này cao chứng tỏ DN bán hàng tốt, dòng tiền khỏe.

---

#### 💳 Nhóm Cấu trúc Nợ (Debt Structure)

| # | Chỉ số | Công thức | Ngưỡng cảnh báo | Ý nghĩa |
|---|---|---|---|---|
| 23 | **Debt_to_Equity** | (Vay NH + Vay DH) / Vốn chủ sở hữu | > 3 ở DN BĐS = đáng lo | Đòn bẩy tài chính |
| 24 | **ShortTerm_Debt_Ratio** | Vay NH / (Vay NH + Vay DH) | > 60% = rủi ro đảo nợ | Cấu trúc kỳ hạn nợ |
| 25 | **Bond_Ratio** | Trái phiếu / Tổng nợ | 🔴 sau vụ Tân Hoàng Minh | Tỷ trọng trái phiếu |
| 26 | **Interest_Coverage** | EBIT / Chi phí lãi vay | < 1.5 = đáng lo | Khả năng trả lãi vay |
| 27 | **Capitalized_Interest_Ratio** | Lãi vay vốn hóa / Lãi vay tổng | > 50% bất thường | Lãi vay "giấu" vào tồn kho |

```
EBIT = Lãi/(lỗ) trước thuế + Chi phí lãi vay
```

> **Lưu ý:** Bond_Ratio và Capitalized_Interest_Ratio hiện là `NaN` (placeholder) — cần A3 bóc tách từ thuyết minh BCTC.

---

#### 📊 Nhóm Chất lượng Lợi nhuận (Earnings Quality) — **QUAN TRỌNG NHẤT**

| # | Chỉ số | Công thức | Ngưỡng cảnh báo | Ý nghĩa |
|---|---|---|---|---|
| 28 | **OCF_to_NetIncome** | Dòng tiền HĐKD / LN sau thuế | < 0.5 liên tiếp 2 năm = 🔴 | **"Lãi giấy"** — LN cao nhưng không thu được tiền |
| 29 | **Cumulative_OCF_3y** | Tổng dòng tiền HĐKD 3 năm gần nhất | Âm = nguy hiểm | Dòng tiền dài hạn |
| 30 | **OCF_to_TotalAssets** | Dòng tiền HĐKD / Tổng TS | — | Hiệu quả tạo tiền từ tài sản |
| 31 | **OtherIncome_Ratio** | Thu nhập khác / LN trước thuế | > 30% = LN không bền | LN từ nguồn bất thường (bán TS, thanh lý...) |
| 32 | **Rev_vs_Receivable_Gap** | Tăng trưởng DT - Tăng trưởng phải thu | Âm = đáng ngờ | Bán hàng có thu tiền thật không? |

```
Tăng trưởng DT = (DT(t) - DT(t-1)) / DT(t-1)
Tăng trưởng phải thu = (Phải thu(t) - Phải thu(t-1)) / Phải thu(t-1)
Rev_vs_Receivable_Gap = Tăng trưởng DT - Tăng trưởng phải thu
```

> **Tín hiệu Lev-Thiagarajan:** Nếu phải thu tăng nhanh hơn doanh thu (Gap < 0), doanh nghiệp có thể đang ghi nhận doanh thu khống hoặc bán chịu bất thường.

```
Cumulative_OCF_3y = OCF(t) + OCF(t-1) + OCF(t-2)
```

> **Lưu ý code:** `OCF_to_NetIncome` dùng `min_abs_den = 1e6` — bỏ qua nếu |lợi nhuận| < 1 triệu VNĐ để tránh chia cho số gần 0.

---

### 1.4. Chỉ số Sinh lời

| # | Chỉ số | Công thức | Ý nghĩa |
|---|---|---|---|
| 33 | **ROA** | LN sau thuế / Tổng tài sản | Khả năng sinh lời trên tổng tài sản |
| 34 | **ROE** | LN sau thuế / Vốn chủ sở hữu | Khả năng sinh lời trên vốn chủ sở hữu |

---

### 1.5. Xử lý dữ liệu — Winsorize

> **Mục đích:** Loại bỏ các giá trị cực đoan (outlier) có thể làm lệch mô hình.

```
Với mỗi cột số liệu:
  q_low  = Percentile thứ 1%  (giá trị tại vị trí 1% nhỏ nhất)
  q_high = Percentile thứ 99% (giá trị tại vị trí 99% lớn nhất)

  Giá trị mới = clip(giá trị gốc, q_low, q_high)
  
  Nghĩa là:
    - Nếu giá trị < q_low  → gán = q_low
    - Nếu giá trị > q_high → gán = q_high
    - Nếu nằm trong khoảng → giữ nguyên
```

- **Áp dụng cho:** Tất cả cột số, **ngoại trừ** `year_idx`, `year`, `M_Score_Flag`.

---

### 1.6. Thuật toán Học máy (Machine Learning)

#### a) Logistic Regression (Hồi quy Logistic) — Baseline

```
P(gian lận = 1 | x) = 1 / (1 + e^(-(β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ)))
```

- **Loại:** Mô hình phân loại nhị phân (binary classification).
- **Vai trò:** Làm mô hình nền (baseline) — mọi mô hình phức tạp hơn phải vượt qua baseline thì mới đáng dùng.
- **Ưu điểm:** Đơn giản, dễ giải thích, chạy nhanh.

#### b) XGBoost (eXtreme Gradient Boosting) — Mô hình chủ lực

- **Loại:** Ensemble learning — ghép nhiều cây quyết định yếu (weak learner) thành một mô hình mạnh.
- **Nguyên lý:**
  1. Cây đầu tiên dự đoán → tính sai số (residual).
  2. Cây tiếp theo học từ sai số đó → giảm sai số.
  3. Lặp lại hàng trăm lần → mô hình cuối cùng là tổng tất cả các cây.
- **Tại sao chọn XGBoost?** Nổi tiếng cho kết quả cực tốt với dữ liệu dạng bảng (tabular data), là vũ khí hàng đầu trên Kaggle.
- **Tham số quan trọng:** `scale_pos_weight` — dùng để cân bằng khi dữ liệu gian lận là minority class (<10%).

#### c) Chỉ số đánh giá: AUC (Area Under ROC Curve)

```
AUC = Diện tích dưới đường cong ROC (Receiver Operating Characteristic)

- AUC = 0.5 → mô hình đoán bừa (như tung đồng xu)
- AUC = 0.7 → tạm được
- AUC = 0.8 → tốt
- AUC = 0.9 → rất tốt
- AUC = 1.0 → hoàn hảo (thường là overfitting!)
```

---

### 1.7. Kỹ thuật Xử lý mất cân bằng dữ liệu

> **Vấn đề:** DN gian lận là minority class (<10%). Nếu mô hình lười biếng đoán "không gian lận" cho tất cả, vẫn đúng 90%+ nhưng vô dụng.

#### a) SMOTE (Synthetic Minority Over-sampling Technique)

```
Bước 1: Chọn một mẫu gian lận x
Bước 2: Tìm k hàng xóm gần nhất (k-nearest neighbors) cùng nhóm gian lận
Bước 3: Tạo mẫu tổng hợp mới = x + λ × (xₙₙ - x)    (λ ∈ [0, 1] ngẫu nhiên)
Bước 4: Lặp lại cho đến khi 2 lớp cân bằng
```

- **Hiểu đơn giản:** Tạo thêm các "bản sao biến đổi nhẹ" của nhóm gian lận để AI có đủ mẫu mà học.

#### b) Focal Loss

```
FL(pₜ) = -αₜ × (1 - pₜ)^γ × log(pₜ)

Trong đó:
  pₜ = xác suất mô hình dự đoán đúng lớp thật
  α  = trọng số cân bằng lớp (tăng trọng số cho lớp hiếm)
  γ  = focusing parameter (thường = 2)
```

- **Hiểu đơn giản:** Phạt mô hình nặng hơn khi nó bỏ sót ca gian lận (ca hiếm), buộc nó phải tập trung học các ca khó.

---

### 1.8. Phân tích NLP (Lớp 2)

> **Công cụ:** PhoBERT (VinAI) — mô hình ngôn ngữ tiếng Việt tiền huấn luyện.

#### Nhiệm vụ:
1. **Fine-tune PhoBERT** để phân loại đoạn text trong báo cáo kiểm toán:
   - "Vấn đề kiểm toán then chốt" (KAM)
   - "Going concern" (nghi ngờ khả năng hoạt động liên tục)
   - "Ý kiến ngoại trừ" (qualified opinion)
2. **Sentiment analysis** trên thuyết minh BCTC.
3. **So sánh diễn ngôn** năm nay vs năm trước → flag thay đổi đột ngột.

- **Target:** F1-Score > 0.75 cho task phát hiện red-flag language.

---

### 1.9. Phân tích Đồ thị mạng lưới (Lớp 3)

> **Công cụ:** NetworkX + Neo4j — Graph Neural Network

#### Nhiệm vụ:
1. Trích xuất **giao dịch bên liên quan** từ thuyết minh BCTC.
2. Xây đồ thị quan hệ: cùng cổ đông, cùng địa chỉ, cùng người đại diện...
3. Tính các **Graph Features:**
   - **Centrality** (độ trung tâm): DN nào là nút trung tâm của mạng lưới?
   - **Community detection** (phát hiện cộng đồng): tìm cụm DN giao dịch lòng vòng.
4. Đưa graph features vào mô hình tổng hợp.

#### Output cuối cùng (Lớp 3):
```
Risk Score = f(Quant Score, NLP Score, Graph Score)   →  0 đến 100
+ Red Flags cụ thể
+ Similar Past Cases (các vụ việc tương tự trong lịch sử)
```

---

### 1.10. Kỹ thuật đánh giá & tinh chỉnh mô hình

#### a) Cross-validation (Kiểm định chéo)

```
1. Chia dataset thành K phần (thường K=5 hoặc K=10)
2. Lần 1: Train trên 4 phần, Test trên phần còn lại → ghi nhận AUC
3. Lần 2: Đổi phần test → ghi nhận AUC
4. ... Lặp K lần
5. AUC cuối = Trung bình K lần
```

> **⚠️ LƯU Ý QUAN TRỌNG:** Train/test **PHẢI** chia theo **thời gian**, không random. Train trên 2015-2022, test trên 2023-2025. Random split sẽ gây **data leakage** vì pattern lan từ năm trước sang năm sau.

#### b) Hyperparameter Tuning bằng Optuna

- Optuna tự động tìm bộ tham số tối ưu cho XGBoost:
  - `max_depth` (độ sâu cây)
  - `learning_rate` (tốc độ học)
  - `n_estimators` (số cây)
  - `min_child_weight`
  - `subsample`
  - v.v.

#### c) SHAP (SHapley Additive exPlanations)

```
Giá trị SHAP của đặc trưng j cho mẫu i:

φⱼ(i) = Σ   |S|!(p - |S| - 1)!  × [f(S ∪ {j}) - f(S)]
       S⊆N\{j}        p!

Trong đó:
  N = tập tất cả đặc trưng
  S = tập con không chứa j
  p = tổng số đặc trưng
  f(S) = giá trị dự đoán khi chỉ dùng các đặc trưng trong S
```

- **Hiểu đơn giản:** SHAP cho biết mỗi đặc trưng đã đẩy dự đoán lên hay xuống bao nhiêu, giúp trả lời "Vì sao AI báo công ty X có rủi ro?"

---

## NHÓM B — Quantum Portfolio Optimization

> **Mục tiêu:** Tối ưu hóa danh mục đầu tư VN30 sử dụng QAOA mô phỏng, so sánh với baseline cổ điển.

### 2.1. Markowitz Mean-Variance

> **Nguồn gốc:** Harry Markowitz (1952) — Lý thuyết danh mục đầu tư hiện đại.

#### Bài toán tối ưu:

```
Minimize:    w^T × Σ × w                    (Rủi ro = phương sai danh mục)
Subject to:  w^T × μ ≥ r_target             (Lợi nhuận kỳ vọng ≥ mức mong muốn)
             Σwᵢ = 1                         (Tổng tỷ trọng = 100%)
             wᵢ ≥ 0                          (Không bán khống)

Trong đó:
  w  = vector tỷ trọng các mã CK (w₁, w₂, ..., wₙ)
  Σ  = ma trận hiệp phương sai (covariance matrix) NxN
  μ  = vector lợi nhuận kỳ vọng (Nx1)
```

#### Tính toán đầu vào:

```
Lợi nhuận hàng ngày:  rₜ = (Pₜ - Pₜ₋₁) / Pₜ₋₁

Lợi nhuận kỳ vọng:   μᵢ = (1/T) × Σ rᵢₜ     (trung bình cộng)

Hiệp phương sai:     Σᵢⱼ = (1/(T-1)) × Σ (rᵢₜ - μᵢ)(rⱼₜ - μⱼ)
```

#### Hạn chế của Markowitz:
1. **Cardinality constraint:** Nhà đầu tư chỉ muốn nắm K mã (VD: K=10 từ VN30), không muốn nắm tất cả → bài toán trở thành **NP-hard**.
2. **Integer lot constraint:** Cổ phiếu giao dịch theo lô 100 cổ → biến phải là **số nguyên**.

---

### 2.2. QUBO

> QUBO = Quadratic Unconstrained Binary Optimization  
> Biến đổi bài toán tối ưu danh mục thành dạng mà máy tính lượng tử xử lý được.

```
Minimize:    x^T × Q × x

Trong đó:
  x  = vector nhị phân (0 hoặc 1) — mã CK thứ i có được chọn hay không
  Q  = ma trận QUBO (NxN) — mã hóa cả mục tiêu (risk/return) 
       và các ràng buộc (cardinality, budget)
```

#### Cách xây ma trận Q:

```
Q = λ₁ × Σ                         (tối thiểu rủi ro)
  - λ₂ × diag(μ)                   (tối đa lợi nhuận)
  + λ₃ × penalty_cardinality       (phạt nếu chọn ≠ K mã)
  + λ₄ × penalty_budget            (phạt nếu tổng tỷ trọng ≠ 1)
```

---

### 2.3. QAOA

> QAOA = Quantum Approximate Optimization Algorithm  
> **Nguồn gốc:** Farhi, Goldstone & Gutmann (2014)

#### Nguyên lý hoạt động:

```
1. Khởi tạo N qubit trong trạng thái chồng chất |+⟩^⊗N
2. Áp dụng xen kẽ 2 loại cổng lượng tử:
   - Cổng Problem (Cost):     U_C(γ) = e^(-iγC)   (mã hóa hàm mục tiêu QUBO)
   - Cổng Mixer:              U_B(β) = e^(-iβB)   (trộn các trạng thái)
3. Lặp p lần (p = số layers, thường p = 1, 2, 3)
4. Đo kết quả → thu được chuỗi bit (0/1) = danh mục đề xuất
5. Dùng classical optimizer (COBYLA hoặc SPSA) để tối ưu các tham số (γ, β)
6. Lặp lại bước 2-5 cho đến khi hội tụ
```

#### Mạch lượng tử (Circuit):

```
|0⟩ — H — U_C(γ₁) — U_B(β₁) — U_C(γ₂) — U_B(β₂) — ... — Đo
|0⟩ — H — U_C(γ₁) — U_B(β₁) — U_C(γ₂) — U_B(β₂) — ... — Đo
...
|0⟩ — H — U_C(γ₁) — U_B(β₁) — U_C(γ₂) — U_B(β₂) — ... — Đo

H = cổng Hadamard (tạo trạng thái chồng chất)
```

#### So sánh 3 Solver:

| Solver | Loại | Đặc điểm |
|---|---|---|
| Markowitz giải tích | Classical | Nhanh, nhưng không xử lý ràng buộc cardinality |
| Mixed-Integer QP (MIQP) | Classical | Xử lý ràng buộc số nguyên, nhưng chậm khi N lớn |
| **QAOA** | **Quantum** | Tiềm năng nhanh hơn MIQP khi N rất lớn |

---

### 2.4. Chỉ số đánh giá Backtest

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| **Sharpe Ratio** | (Rₚ - Rꜰ) / σₚ | Lợi nhuận trên mỗi đơn vị rủi ro |
| **Max Drawdown** | max(Peakₜ - Troughₜ) / Peakₜ | Mức sụt giảm lớn nhất từ đỉnh |
| **Turnover** | Σ \|wₜ - wₜ₋₁\| / 2 | Tần suất thay đổi danh mục |

```
Trong đó:
  Rₚ  = lợi nhuận danh mục
  Rꜰ  = lãi suất phi rủi ro
  σₚ  = độ lệch chuẩn lợi nhuận danh mục
```

---

## 3. Hàm tiện ích

> Các hàm trợ giúp trong code để xử lý dữ liệu an toàn.

### safe_get(df, col, idx)
```python
# Lấy giá trị từ DataFrame, trả NaN nếu cột không tồn tại hoặc index vượt ngoài phạm vi.
# Tránh crash pipeline khi BCTC thiếu trường.
```

### safe_div(num, den, min_abs_den)
```python
# Chia an toàn: trả NaN nếu mẫu số = 0, NaN, hoặc |mẫu| < ngưỡng min_abs_den.
# Ví dụ: safe_div(OCF, NI, min_abs_den=1e6) — bỏ qua nếu |LN| < 1 triệu VNĐ.
```

### safe_abs(val)
```python
# Lấy trị tuyệt đối an toàn.
# Dùng cho: COGS từ vnstock luôn trả số âm → cần abs() trước khi tính biên LN gộp.
```

---

## 4. Schema gắn nhãn

> Do A1 (Finance Lead) thực hiện. Là biến mục tiêu (target variable) cho mô hình ML.

| Nhãn | Tên | Tiêu chí | Ví dụ |
|---|---|---|---|
| **0** | Bình thường | Kiểm toán "chấp nhận toàn phần", không bị xử phạt | VHM 2022, KDH 2023 |
| **1** | 🟡 Cờ vàng | Kiểm toán ngoại trừ/nhấn mạnh, bị nhắc nhở CBTT | HU1 2024 |
| **2** | 🔴 Cờ đỏ | UBCKNN phạt, hồi tố BCTC, lãnh đạo bị khởi tố, hủy NY | FLC 2021, ROS 2019-2021 |

---

## 📋 Bảng tổng hợp nhanh — Tất cả 33+ đặc trưng

| STT | Nhóm | Tên | Công thức tóm tắt |
|---|---|---|---|
| 1 | Beneish | DSRI | (AR/Sales)ₜ / (AR/Sales)ₜ₋₁ |
| 2 | Beneish | GMI | GM(t-1) / GM(t) |
| 3 | Beneish | AQI | AQ(t) / AQ(t-1) |
| 4 | Beneish | SGI | Sales(t) / Sales(t-1) |
| 5 | Beneish | DEPI | DepRate(t-1) / DepRate(t) |
| 6 | Beneish | SGAI | (SGA/Sales)ₜ / (SGA/Sales)ₜ₋₁ |
| 7 | Beneish | LVGI | LEV(t) / LEV(t-1) |
| 8 | Beneish | TATA | (NI - OCF) / TA |
| 9 | Beneish | **M_Score** | -4.84 + 0.92·DSRI + 0.528·GMI + ... |
| 10 | Altman | Z_X1 | WC / TA |
| 11 | Altman | Z_X2 | RE / TA |
| 12 | Altman | Z_X3 | EBIT / TA |
| 13 | Altman | Z_X4 | Equity / TotalLiab |
| 14 | Altman | Z_X5 | Sales / TA |
| 15 | Altman | **Z_Score** | 0.717·X1 + 0.847·X2 + ... |
| 16 | BĐS | Inventory_Ratio | Inv / TA |
| 17 | BĐS | Inventory_Growth | ΔInv / Inv(t-1) |
| 18 | BĐS | Inv_to_Revenue | Inv / Sales |
| 19 | BĐS | Days_Inventory | (Inv / COGS) × 365 |
| 20 | BĐS | CustAdvance_Ratio | CustAdv / TotalLiab |
| 21 | BĐS | CustAdvance_Growth | ΔCA / CA(t-1) |
| 22 | BĐS | CustAdv_to_Inv | CustAdv / Inv |
| 23 | BĐS | Debt_to_Equity | TotalDebt / Equity |
| 24 | BĐS | ShortTerm_Debt_Ratio | STD / TotalDebt |
| 25 | BĐS | Bond_Ratio | *(placeholder)* |
| 26 | BĐS | Interest_Coverage | EBIT / InterestExp |
| 27 | BĐS | Cap_Interest_Ratio | *(placeholder)* |
| 28 | BĐS | **OCF_to_NetIncome** | OCF / NI |
| 29 | BĐS | Cumulative_OCF_3y | OCF(t) + OCF(t-1) + OCF(t-2) |
| 30 | BĐS | OCF_to_TotalAssets | OCF / TA |
| 31 | BĐS | OtherIncome_Ratio | OtherInc / PreTax |
| 32 | BĐS | Rev_vs_Recv_Gap | ΔRev% - ΔAR% |
| 33 | Sinh lời | ROA | NI / TA |
| 34 | Sinh lời | ROE | NI / Equity |

---

> **File này được tạo tự động từ việc phân tích toàn bộ mã nguồn và tài liệu trong dự án.**  
> **Nguồn:** `feature_engineering.py`, `Data_Dictionary_NhomA_BDS.xlsx`, `README.md`, `KhoiLuongCongViec_A2.md`, `extracted_text.txt`
