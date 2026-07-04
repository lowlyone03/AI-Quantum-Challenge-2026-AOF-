# # Feature Engineering cho phát hiện gian lận BCTC — DN Bất động sản VN
#
# **Đề tài**: AI-Quantum Challenge 2026 — Nhóm A
#
# **Mục đích**: Trích xuất ~30 đặc trưng quan trọng nhất từ BCTC để huấn luyện mô hình phát hiện gian lận.
#
# **Đầu vào**: Mã CK + năm (qua thư viện `vnstock`)
# **Đầu ra**: DataFrame với mỗi dòng = 1 (DN, năm), mỗi cột = 1 đặc trưng
#
# ## Setup môi trường
# pip install vnstock pandas numpy pymongo
#
# ## Cách chạy
# python MaNguon/feature_engineering.py                    # Mặc định: source=VCI, 8 năm
# python MaNguon/feature_engineering.py --source TCBS      # Dùng TCBS (nhiều dữ liệu lịch sử hơn)
# python MaNguon/feature_engineering.py --years 10         # Lấy 10 năm/DN
# python MaNguon/feature_engineering.py --source TCBS --years 10  # Kết hợp


import pandas as pd
import numpy as np
from vnstock import Vnstock
from typing import Optional
import warnings
import argparse
import os
import sys

warnings.filterwarnings("ignore")

# --- Đường dẫn gốc dự án (tự detect từ vị trí script) ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TICKERS_CSV = os.path.join(PROJECT_ROOT, "DuLieu", "tickers_bds.csv")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "calculated_features_full.csv")

# --- Setup MongoDB Connection (có fallback nếu MongoDB không chạy) ---
MONGO_AVAILABLE = False
raw_financials_col = None
calculated_features_col = None

try:
    from pymongo import MongoClient
    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=3000)
    client.server_info()  # Trigger connection check
    db = client["AI_AOF"]
    # Xóa collection test nếu có
    if "test" in db.list_collection_names():
        db.test.drop()
    raw_financials_col = db["raw_financials"]
    calculated_features_col = db["calculated_features"]
    MONGO_AVAILABLE = True
except Exception:
    # MongoDB không chạy → fallback sang chế độ CSV-only
    MONGO_AVAILABLE = False

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)

# ## 1. Hàm tải dữ liệu BCTC từ vnstock
#
# `vnstock` cung cấp 3 báo cáo chính:
# - `balance_sheet`: Bảng cân đối kế toán
# - `income_statement`: Báo cáo kết quả kinh doanh
# - `cash_flow`: Báo cáo lưu chuyển tiền tệ
#
# Period: `"year"` (năm) hoặc `"quarter"` (quý)

def process_df(df):
    if df is None or df.empty or 'item' not in df.columns: return df
    df = df.set_index('item').drop(columns=['item_en', 'item_id'], errors='ignore').T
    df = df.sort_index(ascending=False)
    df['yearReport'] = df.index.astype(int)
    return df.reset_index(drop=True)

def fetch_financials(ticker: str, period: str = "year", source: str = "VCI") -> dict:
    # LƯU Ý: Source "VCI" thường chỉ trả 4-5 năm gần nhất.
    # Thử đổi source="TCBS" nếu cần thêm dữ liệu lịch sử (cần kiểm tra tên cột tương thích).
    import sys, os
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w', encoding='utf-8')
    try:
        stock = Vnstock().stock(symbol=ticker, source=source)
        bs = stock.finance.balance_sheet(period=period, lang="vi")
        is_ = stock.finance.income_statement(period=period, lang="vi")
        cf = stock.finance.cash_flow(period=period, lang="vi")
    finally:
        sys.stdout.close()
        sys.stdout = old_stdout
        
    res = {"balance_sheet": process_df(bs), "income_statement": process_df(is_), "cash_flow": process_df(cf)}
    
    # Save raw data to MongoDB (nếu có kết nối)
    if MONGO_AVAILABLE and raw_financials_col is not None:
        raw_data = {"ticker": ticker, "period": period}
        has_data = False
        for k, v in res.items():
            if isinstance(v, pd.DataFrame) and not v.empty:
                raw_data[k] = v.to_dict(orient="records")
                has_data = True
            else:
                raw_data[k] = None
                
        if has_data:
            raw_financials_col.update_one({"ticker": ticker, "period": period}, {"$set": raw_data}, upsert=True)
        
    return res



# ### Test với 1 DN — chạy ô bên dưới để xem cấu trúc dữ liệu
# (Đã chuyển vào khối __main__ để không chạy khi import module)


# ## 2. Helper functions — lấy giá trị an toàn
#
# BCTC VN có nhiều trường có thể missing. Hàm `safe_get` trả về NaN nếu thiếu, tránh crash pipeline.

def safe_get(df: pd.DataFrame, col: str, idx: int = 0) -> float:
    """Lấy giá trị từ DataFrame, trả NaN nếu cột không tồn tại hoặc index out of range."""
    if col not in df.columns:
        return np.nan
    try:
        val = df[col].iloc[idx]
        return float(val) if pd.notna(val) else np.nan
    except (IndexError, KeyError, ValueError):
        return np.nan


def safe_div(num: float, den: float, min_abs_den: float = 0) -> float:
    """Chia an toàn — trả NaN nếu mẫu = 0, NaN, hoặc |mẫu| < ngưỡng min_abs_den."""
    if pd.isna(num) or pd.isna(den) or den == 0:
        return np.nan
    if min_abs_den > 0 and abs(den) < min_abs_den:
        return np.nan
    return num / den


def safe_abs(val) -> float:
    """Lấy trị tuyệt đối an toàn — chuẩn hóa chi phí (COGS...) từ vnstock luôn về số dương."""
    if pd.isna(val):
        return np.nan
    return abs(float(val))


# ## 3. Beneish M-Score — 8 chỉ số kinh điển phát hiện thao túng lợi nhuận
#
# Beneish (1999) đề xuất 8 chỉ số so sánh năm t với năm t-1. M-Score > -1.78 → nghi vấn gian lận.
#
# **Lưu ý**: Tên cột thực tế trong vnstock có thể khác — đoạn dưới dùng tên gần đúng, team phải mapping lại theo output thực tế của `vnstock`.


def compute_beneish_mscore(bs_t: pd.Series, bs_t1: pd.Series,
                            is_t: pd.Series, is_t1: pd.Series,
                            cf_t: pd.Series, cf_t1: pd.Series) -> dict:
    # Lấy các trường cần thiết
    AR_t  = bs_t.get("Các khoản phải thu", np.nan)
    AR_t1 = bs_t1.get("Các khoản phải thu", np.nan)
    Sales_t  = is_t.get("Doanh thu thuần", np.nan)
    Sales_t1 = is_t1.get("Doanh thu thuần", np.nan)
    COGS_t  = safe_abs(is_t.get("Giá vốn hàng bán", np.nan))   # vnstock trả COGS dạng âm → chuẩn hóa
    COGS_t1 = safe_abs(is_t1.get("Giá vốn hàng bán", np.nan))  # vnstock trả COGS dạng âm → chuẩn hóa
    TA_t  = bs_t.get("TỔNG CỘNG TÀI SẢN", np.nan)
    TA_t1 = bs_t1.get("TỔNG CỘNG TÀI SẢN", np.nan)
    PPE_t  = bs_t.get("Tài sản cố định", np.nan)
    PPE_t1 = bs_t1.get("Tài sản cố định", np.nan)
    CurrAssets_t  = bs_t.get("TÀI SẢN NGẮN HẠN", np.nan)
    CurrAssets_t1 = bs_t1.get("TÀI SẢN NGẮN HẠN", np.nan)
    Dep_t  = cf_t.get("Khấu hao TSCĐ và BĐSĐT", np.nan)
    Dep_t1 = cf_t1.get("Khấu hao TSCĐ và BĐSĐT", np.nan) if cf_t1 is not None else np.nan
    SGA_t  = is_t.get("Chi phí bán hàng", 0) + is_t.get("Chi phí quản lý doanh nghiệp", 0)
    SGA_t1 = is_t1.get("Chi phí bán hàng", 0) + is_t1.get("Chi phí quản lý doanh nghiệp", 0)
    LTD_t  = bs_t.get("Nợ dài hạn", np.nan)
    LTD_t1 = bs_t1.get("Nợ dài hạn", np.nan)
    CL_t   = bs_t.get("Nợ ngắn hạn", np.nan)
    CL_t1  = bs_t1.get("Nợ ngắn hạn", np.nan)
    NI_t   = is_t.get("Lãi/(lỗ) thuần sau thuế", np.nan)
    OCF_t  = cf_t.get("Lưu chuyển tiền tệ ròng từ các hoạt động sản xuất kinh doanh", np.nan)

    # DSRI - Days Sales in Receivables Index
    DSRI = safe_div(safe_div(AR_t, Sales_t), safe_div(AR_t1, Sales_t1))

    # GMI - Gross Margin Index (giảm biên LN → có thể manipulate)
    GM_t  = safe_div(Sales_t - COGS_t, Sales_t)
    GM_t1 = safe_div(Sales_t1 - COGS_t1, Sales_t1)
    GMI = safe_div(GM_t1, GM_t)

    # AQI - Asset Quality Index
    AQ_t  = safe_div(TA_t - CurrAssets_t - PPE_t, TA_t)
    AQ_t1 = safe_div(TA_t1 - CurrAssets_t1 - PPE_t1, TA_t1)
    AQI = safe_div(AQ_t, AQ_t1)

    # SGI - Sales Growth Index
    SGI = safe_div(Sales_t, Sales_t1)

    # DEPI - Depreciation Index
    DEP_rate_t  = safe_div(Dep_t, Dep_t + PPE_t)
    DEP_rate_t1 = safe_div(Dep_t1, Dep_t1 + PPE_t1)
    DEPI = safe_div(DEP_rate_t1, DEP_rate_t)

    # SGAI - SG&A Index
    SGAI = safe_div(safe_div(SGA_t, Sales_t), safe_div(SGA_t1, Sales_t1))

    # LVGI - Leverage Index
    LEV_t  = safe_div(LTD_t + CL_t, TA_t)
    LEV_t1 = safe_div(LTD_t1 + CL_t1, TA_t1)
    LVGI = safe_div(LEV_t, LEV_t1)

    # TATA - Total Accruals to Total Assets
    TATA = safe_div(NI_t - OCF_t, TA_t)

    # M-Score tổng hợp
    M_score = (-4.84
               + 0.92 * (DSRI if pd.notna(DSRI) else 0)
               + 0.528 * (GMI if pd.notna(GMI) else 0)
               + 0.404 * (AQI if pd.notna(AQI) else 0)
               + 0.892 * (SGI if pd.notna(SGI) else 0)
               + 0.115 * (DEPI if pd.notna(DEPI) else 0)
               - 0.172 * (SGAI if pd.notna(SGAI) else 0)
               + 4.679 * (TATA if pd.notna(TATA) else 0)
               - 0.327 * (LVGI if pd.notna(LVGI) else 0))

    return {
        "DSRI": DSRI, "GMI": GMI, "AQI": AQI, "SGI": SGI,
        "DEPI": DEPI, "SGAI": SGAI, "LVGI": LVGI, "TATA": TATA,
        "M_Score": M_score,
        "M_Score_Flag": int(M_score > -1.78) if pd.notna(M_score) else np.nan
    }

# ## 4. Altman Z-Score — dự báo phá sản (phiên bản DN tư nhân)
#
# Z < 1.23 → vùng nguy hiểm; 1.23 ≤ Z < 2.9 → vùng xám; Z ≥ 2.9 → an toàn


def compute_altman_zscore(bs: pd.Series, is_: pd.Series) -> dict:
    """Tính Altman Z-Score cho DN tư nhân (Z'-Score)."""
    WC = bs.get("TÀI SẢN NGẮN HẠN", 0) - bs.get("Nợ ngắn hạn", 0)
    TA = bs.get("TỔNG CỘNG TÀI SẢN", np.nan)
    RE = bs.get("Lãi chưa phân phối", bs.get("LNST chưa phân phối lũy kế đến cuối kỳ trước", 0) + bs.get("LNST chưa phân phối kỳ này", 0))
    EBIT = is_.get("Lãi/(lỗ) trước thuế", 0) + is_.get("Chi phí lãi vay", 0)
    Equity = bs.get("Vốn chủ sở hữu", np.nan)
    TL = bs.get("NỢ PHẢI TRẢ", np.nan)
    Sales = is_.get("Doanh thu thuần", np.nan)

    X1 = safe_div(WC, TA)
    X2 = safe_div(RE, TA)
    X3 = safe_div(EBIT, TA)
    X4 = safe_div(Equity, TL)
    X5 = safe_div(Sales, TA)

    Z = (0.717 * (X1 if pd.notna(X1) else 0)
         + 0.847 * (X2 if pd.notna(X2) else 0)
         + 3.107 * (X3 if pd.notna(X3) else 0)
         + 0.420 * (X4 if pd.notna(X4) else 0)
         + 0.998 * (X5 if pd.notna(X5) else 0))

    # LƯU Ý: Bỏ cột Z_Zone (Distress/Grey/Safe) vì ngưỡng gốc của Altman (1.23/2.9)
    # được thiết kế cho DN sản xuất Mỹ, không phù hợp với ngành BĐS Việt Nam.
    # DN BĐS có vòng quay tài sản (X5) và biên lợi nhuận (X3) thấp tự nhiên
    # → 96% DN đều rơi vào Distress/Grey kể cả VHM (DN sạch nhất).
    # Giữ Z_Score dạng số liên tục để XGBoost tự tìm ngưỡng tối ưu cho ngành.

    return {
        "Z_X1_WC_TA": X1, "Z_X2_RE_TA": X2, "Z_X3_EBIT_TA": X3,
        "Z_X4_Equity_TL": X4, "Z_X5_Sales_TA": X5,
        "Z_Score": Z
    }


# ## 5. Đặc trưng riêng cho BĐS
#
# Đây là các tỷ số tài chính được thiết kế riêng cho ngành BĐS, không có trong các framework chuẩn quốc tế.

def compute_real_estate_features(bs_t: pd.Series, bs_t1: pd.Series,
                                  is_t: pd.Series, is_t1: pd.Series,
                                  cf_t: pd.Series, cf_t1: pd.Series = None, cf_t2: pd.Series = None) -> dict:
    """Đặc trưng riêng cho ngành BĐS."""

    # ----- Phân tích hàng tồn kho (Inventory analytics) -----
    Inv_t  = bs_t.get("Hàng tồn kho", bs_t.get("Hàng tồn kho, ròng", np.nan))
    Inv_t1 = bs_t1.get("Hàng tồn kho", bs_t1.get("Hàng tồn kho, ròng", np.nan))
    TA_t   = bs_t.get("TỔNG CỘNG TÀI SẢN", np.nan)
    Sales_t = is_t.get("Doanh thu thuần", np.nan)
    COGS_t  = safe_abs(is_t.get("Giá vốn hàng bán", np.nan))   # vnstock trả COGS dạng âm → chuẩn hóa

    Inventory_Ratio   = safe_div(Inv_t, TA_t)
    Inventory_Growth  = safe_div(Inv_t - Inv_t1, Inv_t1)
    Inv_to_Revenue    = safe_div(Inv_t, Sales_t)
    Days_Inventory    = safe_div(Inv_t, COGS_t) * 365 if pd.notna(safe_div(Inv_t, COGS_t)) else np.nan

    # ----- Khách hàng trả trước (Customer advances) -----
    CustAdv_t  = bs_t.get("Người mua trả tiền trước", np.nan)
    CustAdv_t1 = bs_t1.get("Người mua trả tiền trước", np.nan)
    TL_t = bs_t.get("NỢ PHẢI TRẢ", np.nan)

    CustAdv_Ratio       = safe_div(CustAdv_t, TL_t)
    CustAdv_Growth      = safe_div(CustAdv_t - CustAdv_t1, CustAdv_t1)
    CustAdv_to_Inventory = safe_div(CustAdv_t, Inv_t)

    # ----- Cấu trúc nợ (Debt structure) -----
    STD_t = bs_t.get("Vay ngắn hạn", np.nan)
    LTD_t = bs_t.get("Vay dài hạn", np.nan)
    Equity_t = bs_t.get("Vốn chủ sở hữu", np.nan)
    InterestExp_t = is_t.get("Chi phí lãi vay", np.nan)
    EBIT_t = is_t.get("Lãi/(lỗ) trước thuế", 0) + (InterestExp_t or 0)

    Debt_to_Equity      = safe_div((STD_t or 0) + (LTD_t or 0), Equity_t)
    ShortTerm_Debt_Ratio = safe_div(STD_t, (STD_t or 0) + (LTD_t or 0))
    Interest_Coverage   = safe_div(EBIT_t, InterestExp_t)

    # ----- Chất lượng lợi nhuận (Earnings quality) — QUAN TRỌNG NHẤT -----
    NI_t     = is_t.get("Lãi/(lỗ) thuần sau thuế", np.nan)
    OCF_t    = cf_t.get("Lưu chuyển tiền tệ ròng từ các hoạt động sản xuất kinh doanh", np.nan)
    OCF_t1   = cf_t1.get("Lưu chuyển tiền tệ ròng từ các hoạt động sản xuất kinh doanh", 0) if cf_t1 is not None else 0
    OCF_t2   = cf_t2.get("Lưu chuyển tiền tệ ròng từ các hoạt động sản xuất kinh doanh", 0) if cf_t2 is not None else 0
    OtherInc = is_t.get("Thu nhập khác", np.nan)
    PreTax   = is_t.get("Lãi/(lỗ) trước thuế", np.nan)

    OCF_to_NetIncome  = safe_div(OCF_t, NI_t, min_abs_den=1e6)  # Bỏ qua nếu |lợi nhuận| < 1 triệu VNĐ
    if pd.notna(OCF_t) and cf_t1 is not None and cf_t2 is not None:
        Cumulative_OCF_3y = OCF_t + OCF_t1 + OCF_t2
    else:
        Cumulative_OCF_3y = np.nan
        
    OCF_to_TotalAssets = safe_div(OCF_t, TA_t)
    OtherIncome_Ratio = safe_div(OtherInc, PreTax)

    # Tăng trưởng doanh thu vs phải thu (Lev-Thiagarajan signal)
    AR_t  = bs_t.get("Các khoản phải thu", np.nan)
    AR_t1 = bs_t1.get("Các khoản phải thu", np.nan)
    Sales_t1 = is_t1.get("Doanh thu thuần", np.nan)
    Revenue_Growth = safe_div(Sales_t - Sales_t1, Sales_t1)
    Receivable_Growth = safe_div(AR_t - AR_t1, AR_t1)
    Rev_vs_Receivable_Gap = (Revenue_Growth - Receivable_Growth
                             if pd.notna(Revenue_Growth) and pd.notna(Receivable_Growth)
                             else np.nan)

    # ROA, ROE
    ROA = safe_div(NI_t, TA_t)
    ROE = safe_div(NI_t, Equity_t)

    return {
        # Inventory
        "Inventory_Ratio": Inventory_Ratio,
        "Inventory_Growth": Inventory_Growth,
        "Inventory_to_Revenue": Inv_to_Revenue,
        "Days_Inventory": Days_Inventory,
        # Customer advances
        "CustAdvance_Ratio": CustAdv_Ratio,
        "CustAdvance_Growth": CustAdv_Growth,
        "CustAdvance_to_Inventory": CustAdv_to_Inventory,
        # Debt
        "Debt_to_Equity": Debt_to_Equity,
        "ShortTerm_Debt_Ratio": ShortTerm_Debt_Ratio,
        "Bond_Ratio": np.nan,  # Placeholder cho A3 bóc tách từ thuyết minh
        "Interest_Coverage": Interest_Coverage,
        "Capitalized_Interest_Ratio": np.nan,  # Placeholder cho A3 bóc tách từ thuyết minh
        # Earnings quality
        "OCF_to_NetIncome": OCF_to_NetIncome,
        "Cumulative_OCF_3y": Cumulative_OCF_3y,
        "OCF_to_TotalAssets": OCF_to_TotalAssets,
        "OtherIncome_Ratio": OtherIncome_Ratio,
        "Rev_vs_Receivable_Gap": Rev_vs_Receivable_Gap,
        # Profitability
        "ROA": ROA,
        "ROE": ROE,
    }


# ## 6. Hàm tổng hợp — ghép tất cả đặc trưng cho 1 DN trong 1 năm

def build_features_for_company_year(ticker: str, year_idx: int = 0, source: str = "VCI") -> Optional[dict]:
    """
    Build full feature row cho 1 (DN, năm).

    Args:
        ticker: mã CK
        year_idx: 0 = năm gần nhất, 1 = năm trước nữa…
        source: nguồn dữ liệu vnstock ("VCI" hoặc "TCBS")

    Returns:
        dict ~30 đặc trưng + metadata, hoặc None nếu không đủ dữ liệu
    """
    try:
        fin = fetch_financials(ticker, period="year", source=source)
        bs, is_, cf = fin["balance_sheet"], fin["income_statement"], fin["cash_flow"]

        # Cần ít nhất 2 năm dữ liệu (năm t và t-1)
        if len(bs) < year_idx + 2:
            return None

        # Lấy series cho năm t và t-1
        bs_t  = bs.iloc[year_idx]
        bs_t1 = bs.iloc[year_idx + 1]
        is_t  = is_.iloc[year_idx]
        is_t1 = is_.iloc[year_idx + 1]
        cf_t  = cf.iloc[year_idx]
        cf_t1 = cf.iloc[year_idx + 1] if len(cf) > year_idx + 1 else None
        cf_t2 = cf.iloc[year_idx + 2] if len(cf) > year_idx + 2 else None

        features = {"ticker": ticker, "year_idx": year_idx}

        # Năm cụ thể (nếu vnstock có cột year)
        if "yearReport" in bs.columns:
            features["year"] = int(bs_t["yearReport"])

        # Beneish
        features.update(compute_beneish_mscore(bs_t, bs_t1, is_t, is_t1, cf_t, cf_t1))
        # Altman
        features.update(compute_altman_zscore(bs_t, is_t))
        # BĐS-specific
        features.update(compute_real_estate_features(bs_t, bs_t1, is_t, is_t1, cf_t, cf_t1, cf_t2))

        return features

    except Exception as e:
        print(f"Lỗi với {ticker} (year_idx={year_idx}): {e}")
        return None


# ## 7. Test trên 1 vài DN BĐS
# Đã ẩn phần test chạy thử trên 3 DN để chạy thẳng Batch processing cho 30 DN


# ## 8. Batch processing — chạy cho toàn bộ danh sách DN BĐS
#
# Sau khi đã có danh sách 30+ DN BĐS, chạy hàm dưới để lấy toàn bộ feature set.


def build_dataset(tickers: list, years_per_company: int = 7, source: str = "VCI") -> pd.DataFrame:
    """
    Build full dataset cho 1 list DN.

    Args:
        tickers: list mã CK
        years_per_company: số năm gần nhất cần lấy (cần thêm 1 năm để tính YoY)
        source: nguồn dữ liệu vnstock ("VCI" hoặc "TCBS")

    Returns:
        DataFrame với mỗi dòng = 1 (DN, năm)
    """
    rows = []
    for ticker in tickers:
        print(f"Processing {ticker}...", end=" ")
        count = 0
        for year_idx in range(years_per_company):
            row = build_features_for_company_year(ticker, year_idx, source=source)
            if row is not None:
                rows.append(row)
                count += 1
        print(f"got {count} rows")
    return pd.DataFrame(rows)


def load_tickers_from_csv(csv_path: str = None) -> list:
    """Đọc danh sách mã CK từ file CSV config thay vì hardcode.
    
    Args:
        csv_path: đường dẫn file CSV (mặc định: DuLieu/tickers_bds.csv)
    
    Returns:
        list các mã CK
    """
    if csv_path is None:
        csv_path = TICKERS_CSV
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        tickers = df["ticker"].tolist()
        print(f"📋 Đã đọc {len(tickers)} mã CK từ {os.path.basename(csv_path)}")
        return tickers
    else:
        # Fallback — danh sách cũ hardcode (để tương thích ngược)
        print(f"⚠️ Không tìm thấy {csv_path}, dùng danh sách mặc định.")
        return ["VHM", "VIC", "NVL", "KDH", "PDR", "DXG", "NLG", "DIG",
                "HDG", "CEO", "KBC", "SZC", "IDC", "VRE", "SJS", "HDC",
                "SCR", "AGG", "VPI", "HU1", "HQC", "ITA", "TGG", "HAR",
                "NVT", "FLC", "ROS", "AMD", "HAI", "KLF"]


def postprocess_dataset(df_full: pd.DataFrame) -> pd.DataFrame:
    """Hậu xử lý: loại bỏ dòng lỗi + winsorize outlier."""
    if df_full.empty:
        return df_full
        
    # Kiểm tra và loại bỏ dòng bị lỗi cấu trúc
    before_len = len(df_full)
    df_full = df_full.dropna(subset=["ticker"], how="any")
    dropped = before_len - len(df_full)
    if dropped > 0:
        print(f"⚠️ Đã loại bỏ {dropped} dòng bị lỗi cấu trúc (thiếu ticker).")

    # Winsorize để xử lý outlier cực đoan
    print("Đang winsorize các giá trị cực đoan (clip ở percentile 1% và 99%)...")
    numeric_cols = df_full.select_dtypes(include=[np.number]).columns
    cols_to_skip = {"year_idx", "year", "M_Score_Flag"}
    cols_to_clip = [c for c in numeric_cols if c not in cols_to_skip]
    for col in cols_to_clip:
        q_low = df_full[col].quantile(0.01)
        q_high = df_full[col].quantile(0.99)
        if pd.notna(q_low) and pd.notna(q_high) and q_low < q_high:
            df_full[col] = df_full[col].clip(q_low, q_high)
    print("✅ Winsorize hoàn tất.")

    return df_full


def save_results(df_full: pd.DataFrame, output_csv: str = None):
    """Lưu kết quả vào MongoDB (nếu có) và CSV."""
    if df_full.empty:
        print("\nKhông có dữ liệu đặc trưng nào được tạo ra.")
        return
    
    if output_csv is None:
        output_csv = OUTPUT_CSV

    # In tổng kết data coverage
    print(f"\n📊 Tổng kết: {len(df_full)} dòng từ {df_full['ticker'].nunique()} DN")
    if 'year' in df_full.columns:
        print(f"   Năm: {int(df_full['year'].min())} → {int(df_full['year'].max())}")
        print(f"   Trung bình {len(df_full) / df_full['ticker'].nunique():.1f} năm/DN")

    # Lưu vào MongoDB (nếu có kết nối)
    if MONGO_AVAILABLE and calculated_features_col is not None:
        records = df_full.to_dict(orient="records")
        for r in records:
            calculated_features_col.update_one(
                {"ticker": r["ticker"], "year_idx": r["year_idx"]}, 
                {"$set": r}, 
                upsert=True
            )
        print(f"👉 Đã lưu {len(records)} dòng vào MongoDB (collection: calculated_features).")
    else:
        print("ℹ️ MongoDB không khả dụng — bỏ qua lưu DB.")

    # Luôn lưu ra CSV (fallback chính)
    df_full.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"👉 Đã lưu {len(df_full)} dòng ra CSV: {os.path.basename(output_csv)}")


# ## 9. Gắn nhãn (Labeling) — bước cần A1 (Finance Lead) làm thủ công
#
# Sau khi có feature dataset, gắn nhãn theo schema:
# - **0**: Bình thường (kiểm toán "chấp nhận toàn phần", không có vi phạm trong 2 năm sau)
# - **1**: Cờ vàng (kiểm toán có ý kiến ngoại trừ/nhấn mạnh, bị HOSE/HNX nhắc nhở)
# - **2**: Cờ đỏ (UBCKNN xử phạt, hồi tố BCTC, phá sản, lãnh đạo bị bắt)
#
# A1 lập file `labels.csv` với 3 cột: `ticker`, `year`, `label`. Sau đó merge vào dataset.
# → Xem script train_model.py để chạy pipeline ML hoàn chỉnh.


# ## 10. Chú ý quan trọng cho team
#
# 1. **Tên cột có thể khác**: vnstock thay đổi cấu trúc cột theo thời gian. Sau khi chạy ô đầu tiên
#    (`fetch_financials("VHM")`), in ra `bs.columns.tolist()` và mapping lại tên trong các hàm phía trên.
#
# 2. **Quý vs Năm**: Hàm trên dùng `period="year"`. Có thể đổi sang `"quarter"` để có granularity
#    cao hơn (nhiều dòng dữ liệu hơn). Nhưng phải điều chỉnh công thức Days_Inventory, growth rates… cho quý.
#
# 3. **Thuyết minh BCTC**: Module này chỉ xử lý 3 báo cáo chính. Phần *Giao dịch bên liên quan*
#    và *Ý kiến kiểm toán* nằm trong thuyết minh PDF — sẽ do A3 xử lý riêng bằng PhoBERT.
#
# 4. **Backfill imbalanced**: BĐS gian lận là minority class (<10%). Khi train, dùng
#    `scale_pos_weight` trong XGBoost hoặc SMOTE để cân bằng.
#
# 5. **Time leakage**: Đảm bảo train/test split theo *thời gian*, không random. Train trên
#    2015-2022, test trên 2023-2025. Không bao giờ random split — sẽ data leak.


# ============================================================
# KHỐI THỰC THI CHÍNH — chỉ chạy khi gọi trực tiếp script
# ============================================================
if __name__ == "__main__":
    # --- Parse tham số dòng lệnh ---
    parser = argparse.ArgumentParser(
        description="Feature Engineering — Trích xuất đặc trưng BCTC cho phát hiện gian lận BĐS"
    )
    parser.add_argument(
        "--source", type=str, default="VCI", choices=["VCI", "TCBS"],
        help="Nguồn dữ liệu vnstock: VCI (mặc định, 4-5 năm) hoặc TCBS (có thể nhiều năm hơn)"
    )
    parser.add_argument(
        "--years", type=int, default=8,
        help="Số năm gần nhất cần lấy cho mỗi DN (mặc định: 8)"
    )
    parser.add_argument(
        "--tickers-csv", type=str, default=None,
        help="Đường dẫn file CSV chứa danh sách mã CK (mặc định: DuLieu/tickers_bds.csv)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Đường dẫn file CSV đầu ra (mặc định: calculated_features_full.csv)"
    )
    args = parser.parse_args()

    # --- Thông báo trạng thái MongoDB ---
    if MONGO_AVAILABLE:
        print("✅ MongoDB đã kết nối thành công.")
    else:
        print("⚠️ MongoDB không khả dụng — chế độ CSV-only (vẫn chạy bình thường).")

    # --- Đọc danh sách ticker từ CSV config ---
    ALL_RE_TICKERS = load_tickers_from_csv(args.tickers_csv)

    # --- Chạy POC nhanh với VHM ---
    print(f"\n🔍 Chạy thử nhanh với VHM (source={args.source})...")
    sample = fetch_financials("VHM", period="year", source=args.source)
    if sample["balance_sheet"] is not None and not sample["balance_sheet"].empty:
        print(f"   ✅ VHM OK — {len(sample['balance_sheet'])} năm dữ liệu")
    else:
        print("   ❌ Không lấy được dữ liệu VHM — kiểm tra kết nối internet!")
        sys.exit(1)

    # --- Batch processing ---
    print(f"\n🚀 Bắt đầu lấy dữ liệu và tính đặc trưng cho {len(ALL_RE_TICKERS)} DN")
    print(f"   Source: {args.source} | Số năm/DN: {args.years}")
    print(f"   {'='*50}")
    
    df_full = build_dataset(ALL_RE_TICKERS, years_per_company=args.years, source=args.source)

    # --- Hậu xử lý ---
    df_full = postprocess_dataset(df_full)

    # --- Lưu kết quả ---
    save_results(df_full, args.output)

    print(f"\n{'='*50}")
    print("✅ Feature Engineering hoàn tất!")
    print("📌 Bước tiếp theo: Chờ A1 gửi labels.csv, rồi chạy:")
    print("   python MaNguon/eda_analysis.py       # Phân tích khám phá")
    print("   python MaNguon/train_model.py         # Huấn luyện mô hình")
