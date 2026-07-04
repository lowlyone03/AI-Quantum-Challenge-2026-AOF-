import pandas as pd
import os
import sys

# Đường dẫn gốc dự án
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "calculated_features_full.csv")

# --- Thử kết nối MongoDB ---
try:
    from pymongo import MongoClient
    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=3000)
    client.server_info()
    db = client["AI_AOF"]
    collection = db["calculated_features"]

    # Lấy toàn bộ dữ liệu (bỏ cột _id của MongoDB)
    data = list(collection.find({}, {"_id": 0}))

    if not data:
        print("Không có dữ liệu trong DB!")
    else:
        df = pd.DataFrame(data)
        
        # Sắp xếp cho dễ nhìn
        if "year_idx" in df.columns and "ticker" in df.columns:
            df = df.sort_values(by=["ticker", "year_idx"], ascending=[True, True])
            
        # Xuất ra CSV
        df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
        print(f"Đã xuất toàn bộ {len(df)} dòng dữ liệu với {len(df.columns)} cột ra file '{os.path.basename(OUTPUT_CSV)}'.")

except Exception as e:
    print(f"⚠️ Không kết nối được MongoDB: {e}")
    if os.path.exists(OUTPUT_CSV):
        print(f"ℹ️ File CSV đã tồn tại: {os.path.basename(OUTPUT_CSV)}")
        print("   (feature_engineering.py hiện tự động lưu CSV, không cần script này)")
    else:
        print("💡 Chạy lại: python MaNguon/feature_engineering.py")

