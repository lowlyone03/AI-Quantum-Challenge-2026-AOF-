import pandas as pd

df = pd.read_csv('calculated_features_full.csv')

print("=== TONG QUAN ===")
print(f"So dong: {len(df)}")
print(f"So cot: {len(df.columns)}")

print("\n=== DANH SACH COT ===")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

print("\n=== MA CO PHIEU ===")
tickers = sorted(df['ticker'].unique())
print(tickers)
print(f"Tong so ma: {len(tickers)}")

print("\n=== NAM ===")
print(sorted(df['year'].dropna().unique()))

print("\n=== SO DONG MOI MA ===")
print(df.groupby('ticker')['year'].count().to_string())

print("\n=== MISSING VALUES (cot co du lieu thieu) ===")
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(1)
missing_df = pd.DataFrame({'So_thieu': missing[missing > 0], 'Phan_tram': missing_pct[missing > 0]})
if len(missing_df) > 0:
    print(missing_df.to_string())
else:
    print("Khong co du lieu thieu!")

print("\n=== THONG KE CO BAN ===")
print(df.describe().T[['mean', 'min', 'max']].to_string())
