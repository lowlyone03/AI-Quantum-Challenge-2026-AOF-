import pandas as pd
from pymongo import MongoClient

# Kết nối MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["AI_AOF"]
collection = db["calculated_features"]

# Lấy danh sách ticker và year
data = list(collection.find({}, {"_id": 0, "ticker": 1, "year": 1}))

if not data:
    print("No data found in calculated_features collection yet.")
else:
    # Tạo DataFrame, loại bỏ trùng lặp nếu có
    df = pd.DataFrame(data).drop_duplicates()
    
    # Sắp xếp theo ticker và năm
    if "year" in df.columns and "ticker" in df.columns:
        df = df.sort_values(by=["ticker", "year"], ascending=[True, False])
    
    # Thêm cột trống cho A1 điền
    df["label"] = ""
    df["source"] = ""
    
    # Lưu ra CSV
    df.to_csv("template_labels.csv", index=False, encoding="utf-8-sig")
    print(f"Đã xuất thành công {len(df)} dòng ra file 'template_labels.csv'.")
