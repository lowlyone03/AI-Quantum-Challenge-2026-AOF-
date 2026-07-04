"""
Script tạo file template labels.csv cho A1 (Finance Lead) điền nhãn gian lận.

Cách chạy:
    python MaNguon/export_template.py

Đầu ra:
    template_labels.csv — file CSV với cột ticker, year, label (trống), source (trống)
    A1 cần điền:
    - label: 0 (bình thường), 1 (cờ vàng), 2 (cờ đỏ)
    - source: nguồn xác minh (VD: "UBCKNN xử phạt 2022", "Kiểm toán ngoại trừ")
"""

import pandas as pd
import os

# Đường dẫn gốc dự án
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV = os.path.join(PROJECT_ROOT, "calculated_features_full.csv")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "template_labels.csv")

data = None

# Thử lấy từ MongoDB trước
try:
    from pymongo import MongoClient
    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=3000)
    client.server_info()
    db = client["AI_AOF"]
    collection = db["calculated_features"]
    data = list(collection.find({}, {"_id": 0, "ticker": 1, "year": 1}))
    if not data:
        data = None
        print("MongoDB trống, thử đọc CSV...")
except Exception:
    print("⚠️ MongoDB không khả dụng, đọc từ CSV...")

# Fallback sang CSV
if data is None:
    if os.path.exists(FEATURES_CSV):
        df_csv = pd.read_csv(FEATURES_CSV)
        data = df_csv[["ticker", "year"]].to_dict(orient="records")
    else:
        print(f"❌ Không tìm thấy {os.path.basename(FEATURES_CSV)}!")
        print("💡 Chạy trước: python MaNguon/feature_engineering.py")
        exit(1)

if data:
    # Tạo DataFrame, loại bỏ trùng lặp nếu có
    df = pd.DataFrame(data).drop_duplicates()
    
    # Sắp xếp theo ticker và năm
    if "year" in df.columns and "ticker" in df.columns:
        df = df.sort_values(by=["ticker", "year"], ascending=[True, False])
    
    # Thêm cột trống cho A1 điền
    df["label"] = ""
    df["source"] = ""
    
    # Lưu ra CSV
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"✅ Đã xuất {len(df)} dòng ra '{os.path.basename(OUTPUT_CSV)}'.")
    print(f"\n📋 Hướng dẫn A1:")
    print(f"   1. Mở file '{os.path.basename(OUTPUT_CSV)}'")
    print(f"   2. Điền cột 'label': 0 (sạch), 1 (cờ vàng), 2 (cờ đỏ)")
    print(f"   3. Điền cột 'source': Lý do gán nhãn")
    print(f"   4. Lưu lại thành 'labels.csv' trong thư mục gốc dự án")

