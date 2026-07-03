import pandas as pd
from pymongo import MongoClient

# Kết nối MongoDB
client = MongoClient("mongodb://localhost:27017/")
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
    df.to_csv("calculated_features_full.csv", index=False, encoding="utf-8-sig")
    print(f"Đã xuất toàn bộ {len(df)} dòng dữ liệu với {len(df.columns)} cột (đặc trưng) ra file 'calculated_features_full.csv'.")
