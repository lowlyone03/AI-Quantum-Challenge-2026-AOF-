"""
Script kiểm tra chất lượng dữ liệu SAU KHI sửa lỗi feature_engineering.py

Cách chạy:
    python MaNguon/test_validation.py

Script này đọc file CSV đầu ra và kiểm tra:
1. Days_Inventory có còn giá trị âm không
2. OCF_to_NetIncome có còn giá trị cực đoan không
3. Dữ liệu có dòng bị lỗi cấu trúc không
4. Tổng quan chất lượng dữ liệu
"""

import pandas as pd
import numpy as np
import sys
import os

# ============================================================
# CẤU HÌNH
# ============================================================
CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "calculated_features_full.csv")

# Ngưỡng phát hiện bất thường
DAYS_INV_MIN = 0              # Days_Inventory không được âm
OCF_NI_EXTREME = 1000         # OCF_to_NetIncome > 1000 lần là bất thường
OUTLIER_Z_THRESHOLD = 5       # Z-score > 5 coi là outlier


def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_result(test_name, passed, detail=""):
    icon = "✅ PASS" if passed else "❌ FAIL"
    print(f"  {icon} | {test_name}")
    if detail:
        for line in detail.split("\n"):
            print(f"         {line}")


def run_tests():
    # ============================================================
    # ĐỌC DỮ LIỆU
    # ============================================================
    print_header("KIỂM TRA CHẤT LƯỢNG DỮ LIỆU")
    
    if not os.path.exists(CSV_PATH):
        print(f"\n❌ Không tìm thấy file: {CSV_PATH}")
        print("   → Hãy chạy feature_engineering.py trước, rồi chạy export_features_data.py để xuất CSV.")
        return False

    df = pd.read_csv(CSV_PATH)
    print(f"\n📂 Đã đọc file: {CSV_PATH}")
    print(f"   Kích thước: {len(df)} dòng × {len(df.columns)} cột")
    
    all_passed = True
    
    # ============================================================
    # TEST 1: Days_Inventory không được âm
    # ============================================================
    print_header("TEST 1: Days_Inventory >= 0 (không âm)")
    
    if "Days_Inventory" in df.columns:
        negative_days = df[df["Days_Inventory"] < DAYS_INV_MIN]
        passed = len(negative_days) == 0
        
        if not passed:
            detail = f"Có {len(negative_days)} dòng Days_Inventory âm:\n"
            for _, row in negative_days.head(5).iterrows():
                detail += f"  → {row.get('ticker', '?')} ({row.get('year', '?')}): {row['Days_Inventory']:.2f}\n"
            if len(negative_days) > 5:
                detail += f"  ... và {len(negative_days) - 5} dòng khác"
        else:
            # Hiển thị phạm vi giá trị
            detail = f"Phạm vi: {df['Days_Inventory'].min():.1f} → {df['Days_Inventory'].max():.1f} (trung vị: {df['Days_Inventory'].median():.1f})"
        
        print_result("Days_Inventory >= 0", passed, detail)
        all_passed = all_passed and passed
    else:
        print_result("Days_Inventory >= 0", False, "Cột Days_Inventory không tồn tại!")
        all_passed = False

    # ============================================================
    # TEST 2: OCF_to_NetIncome không cực đoan
    # ============================================================
    print_header("TEST 2: OCF_to_NetIncome trong phạm vi hợp lý")
    
    if "OCF_to_NetIncome" in df.columns:
        extreme = df[df["OCF_to_NetIncome"].abs() > OCF_NI_EXTREME]
        passed = len(extreme) == 0
        
        if not passed:
            detail = f"Có {len(extreme)} dòng |OCF_to_NetIncome| > {OCF_NI_EXTREME}:\n"
            for _, row in extreme.head(5).iterrows():
                detail += f"  → {row.get('ticker', '?')} ({row.get('year', '?')}): {row['OCF_to_NetIncome']:,.2f}\n"
        else:
            non_null = df["OCF_to_NetIncome"].dropna()
            detail = f"Phạm vi: {non_null.min():.2f} → {non_null.max():.2f} (trung vị: {non_null.median():.2f})"
        
        print_result(f"|OCF_to_NetIncome| <= {OCF_NI_EXTREME}", passed, detail)
        all_passed = all_passed and passed
    else:
        print_result("OCF_to_NetIncome hợp lý", False, "Cột OCF_to_NetIncome không tồn tại!")
        all_passed = False

    # ============================================================
    # TEST 3: Không có dòng bị lỗi cấu trúc (thiếu ticker hoặc year)
    # ============================================================
    print_header("TEST 3: Không có dòng lỗi cấu trúc")
    
    missing_ticker = df["ticker"].isna().sum() if "ticker" in df.columns else -1
    missing_year = df["year"].isna().sum() if "year" in df.columns else -1
    
    passed = missing_ticker == 0 and missing_year == 0
    detail = f"Dòng thiếu ticker: {missing_ticker}\nDòng thiếu year: {missing_year}"
    print_result("Không dòng thiếu ticker/year", passed, detail)
    all_passed = all_passed and passed

    # ============================================================
    # TEST 4: Beneish GMI hợp lý (kiểm tra COGS đã chuẩn hóa)
    # ============================================================
    print_header("TEST 4: Beneish GMI trong phạm vi hợp lý")
    
    if "GMI" in df.columns:
        gmi_non_null = df["GMI"].dropna()
        # GMI bình thường nằm trong khoảng 0.5 - 2.0
        # Nếu COGS sai dấu, GMI sẽ có giá trị rất nhỏ hoặc rất lớn
        extreme_gmi = df[(df["GMI"].abs() > 5) | (df["GMI"] < 0)]
        passed = len(extreme_gmi) <= len(df) * 0.1  # Chấp nhận tối đa 10% outlier
        
        detail = f"Phạm vi: {gmi_non_null.min():.3f} → {gmi_non_null.max():.3f} (trung vị: {gmi_non_null.median():.3f})\n"
        detail += f"Số dòng |GMI| > 5 hoặc GMI < 0: {len(extreme_gmi)}/{len(df)}"
        
        print_result("GMI hợp lý (đa số 0.5-2.0)", passed, detail)
        all_passed = all_passed and passed

    # ============================================================
    # TEST 5: Data coverage (số năm/DN)
    # ============================================================
    print_header("TEST 5: Data coverage")
    
    if "ticker" in df.columns and "year" in df.columns:
        coverage = df.groupby("ticker")["year"].count()
        avg_years = coverage.mean()
        
        detail = f"Tổng DN: {df['ticker'].nunique()}\n"
        detail += f"Trung bình năm/DN: {avg_years:.1f}\n"
        detail += f"DN ít nhất: {coverage.min()} năm ({coverage.idxmin()})\n"
        detail += f"DN nhiều nhất: {coverage.max()} năm ({coverage.idxmax()})\n"
        detail += f"Năm: {int(df['year'].min())} → {int(df['year'].max())}"
        
        # Cảnh báo nếu trung bình < 4 năm
        passed = avg_years >= 3
        print_result(f"Trung bình >= 3 năm/DN", passed, detail)
        all_passed = all_passed and passed

    # ============================================================
    # TỔNG KẾT
    # ============================================================
    print_header("TỔNG KẾT")
    
    if all_passed:
        print("  🎉 TẤT CẢ CÁC BÀI TEST ĐỀU PASS!")
    else:
        print("  ⚠️  CÒN MỘT SỐ VẤN ĐỀ CẦN XỬ LÝ (xem chi tiết ở trên)")
    
    # Hiển thị bảng thống kê nhanh các đặc trưng quan trọng
    print("\n📊 Thống kê nhanh các đặc trưng chính:")
    key_features = ["M_Score", "Z_Score", "Days_Inventory", "OCF_to_NetIncome", 
                    "Inventory_Ratio", "Debt_to_Equity", "ROA", "ROE"]
    existing_features = [f for f in key_features if f in df.columns]
    
    if existing_features:
        stats = df[existing_features].describe().round(3)
        print(stats.to_string())
    
    return all_passed


if __name__ == "__main__":
    print("\n" + "🔍 " * 20)
    print("  SCRIPT KIỂM TRA CHẤT LƯỢNG DỮ LIỆU")
    print("  Dự án: AI-Quantum Challenge 2026 — Nhóm A")
    print("🔍 " * 20)
    
    success = run_tests()
    
    print(f"\n{'─'*60}")
    if not success:
        print("💡 Gợi ý: Chạy lại pipeline sau khi sửa code:")
        print("   1. python MaNguon/feature_engineering.py")
        print("   2. python MaNguon/export_features_data.py")
        print("   3. python MaNguon/test_validation.py")
    
    sys.exit(0 if success else 1)
