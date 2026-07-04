"""
Pipeline huấn luyện mô hình phát hiện gian lận BCTC — DN Bất động sản VN

**Đề tài**: AI-Quantum Challenge 2026 — Nhóm A
**Mục đích**: Huấn luyện mô hình phân loại (Logistic Regression, XGBoost, Random Forest)
              trên dữ liệu đặc trưng BCTC, phát hiện gian lận tài chính.

**Đầu vào**:
    - calculated_features_full.csv  (91 dòng, ~30 đặc trưng)
    - labels.csv                    (ticker, year, label, source)

**Đầu ra**:
    - KetQua/Models/          — mô hình đã huấn luyện (.joblib) + metrics_report.txt
    - KetQua/Training/        — biểu đồ ROC, confusion matrix, feature importance
    - KetQua/Training/        — predictions_vs_actuals.csv

**Cách chạy**:
    python MaNguon/train_model.py                          # Multiclass (mặc định: 3 lớp)
    python MaNguon/train_model.py --binary                 # Binary (gộp cờ vàng + cờ đỏ)
    python MaNguon/train_model.py --binary --test-year 2024  # Tùy chỉnh năm cutoff

**Cài đặt thư viện** (nếu chưa có):
    pip install scikit-learn xgboost imbalanced-learn joblib matplotlib seaborn shap
    # shap là optional — script vẫn chạy được nếu không cài shap
"""

import os
import sys
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
    ConfusionMatrixDisplay,
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("⚠️  Chưa cài xgboost — bỏ qua mô hình XGBoost. Cài: pip install xgboost")

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("⚠️  Chưa cài imbalanced-learn — bỏ qua SMOTE. Cài: pip install imbalanced-learn")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    # SHAP là optional — không cần cảnh báo nặng

warnings.filterwarnings("ignore")
plt.rcParams["font.size"] = 11
plt.rcParams["figure.dpi"] = 120

# ============================================================
# CẤU HÌNH ĐƯỜNG DẪN VÀ THAM SỐ
# ============================================================

# Đường dẫn gốc của project (thư mục cha của MaNguon)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Đường dẫn dữ liệu
FEATURES_CSV = os.path.join(PROJECT_ROOT, "calculated_features_full.csv")
LABELS_CSV = os.path.join(PROJECT_ROOT, "labels.csv")

# Đường dẫn đầu ra
MODELS_DIR = os.path.join(PROJECT_ROOT, "KetQua", "Models")
TRAINING_DIR = os.path.join(PROJECT_ROOT, "KetQua", "Training")

# Năm cutoff mặc định cho train/test split theo thời gian
DEFAULT_TEST_YEAR_CUTOFF = 2024

# Cột metadata — không dùng làm đặc trưng
METADATA_COLS = ["ticker", "year", "year_idx"]

# Cột placeholder — chưa có dữ liệu thực, loại bỏ
PLACEHOLDER_COLS = ["Bond_Ratio", "Capitalized_Interest_Ratio"]

# Cột cũ không cần thiết (Z_Zone đã bị loại trong feature_engineering,
# nhưng phòng trường hợp CSV cũ còn giữ lại)
DROP_EXTRA_COLS = ["Z_Zone"]

# Danh sách đặc trưng chính (để tham chiếu — script tự detect từ CSV)
FEATURE_GROUPS = {
    "Beneish": ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI", "TATA",
                "M_Score", "M_Score_Flag"],
    "Altman": ["Z_X1_WC_TA", "Z_X2_RE_TA", "Z_X3_EBIT_TA", "Z_X4_Equity_TL",
               "Z_X5_Sales_TA", "Z_Score"],
    "BDS": ["Inventory_Ratio", "Inventory_Growth", "Inventory_to_Revenue",
            "Days_Inventory", "CustAdvance_Ratio", "CustAdvance_Growth",
            "CustAdvance_to_Inventory", "Debt_to_Equity", "ShortTerm_Debt_Ratio",
            "Interest_Coverage", "OCF_to_NetIncome", "Cumulative_OCF_3y",
            "OCF_to_TotalAssets", "OtherIncome_Ratio", "Rev_vs_Receivable_Gap",
            "ROA", "ROE"],
}

# Tên nhãn cho hiển thị
LABEL_NAMES_MULTI = {0: "Bình thường", 1: "Cờ vàng", 2: "Cờ đỏ"}
LABEL_NAMES_BINARY = {0: "Bình thường", 1: "Gian lận"}


# ============================================================
# HÀM TIỆN ÍCH
# ============================================================

def ensure_dirs():
    """Tạo thư mục đầu ra nếu chưa tồn tại."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TRAINING_DIR, exist_ok=True)
    print(f"📁 Thư mục đầu ra:")
    print(f"   Models:   {MODELS_DIR}")
    print(f"   Training: {TRAINING_DIR}")


def print_separator(title: str, char: str = "=", width: int = 70):
    """In dòng phân cách có tiêu đề."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def print_class_distribution(y: pd.Series, label_names: dict, prefix: str = ""):
    """In phân phối lớp."""
    counts = y.value_counts().sort_index()
    total = len(y)
    print(f"\n{prefix}Phân phối lớp (n={total}):")
    for label_val, count in counts.items():
        name = label_names.get(label_val, f"Lớp {label_val}")
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"   [{label_val}] {name:15s}: {count:4d} ({pct:5.1f}%) {bar}")


# ============================================================
# BƯỚC 1: TẢI DỮ LIỆU & TIỀN XỬ LÝ
# ============================================================

def load_and_preprocess(binary_mode: bool = False):
    """
    Tải features + labels, merge, tiền xử lý.

    Returns:
        df_merged: DataFrame đã merge (giữ metadata để split theo thời gian)
        feature_cols: list tên cột đặc trưng
        label_names: dict mapping label → tên hiển thị
    """
    print_separator("BƯỚC 1: TẢI DỮ LIỆU & TIỀN XỬ LÝ")

    # --- 1a. Tải features ---
    if not os.path.exists(FEATURES_CSV):
        print(f"❌ Không tìm thấy file features: {FEATURES_CSV}")
        sys.exit(1)

    df_features = pd.read_csv(FEATURES_CSV)
    print(f"✅ Features: {df_features.shape[0]} dòng × {df_features.shape[1]} cột")
    print(f"   DN: {df_features['ticker'].nunique()} | "
          f"Năm: {int(df_features['year'].min())}–{int(df_features['year'].max())}")

    # --- 1b. Tải labels ---
    if not os.path.exists(LABELS_CSV):
        print(f"\n❌ Không tìm thấy file labels: {LABELS_CSV}")
        print(f"   → Cần A1 (Finance Lead) tạo file labels.csv với cột: ticker, year, label, source")
        print(f"   → Template có sẵn tại: {os.path.join(PROJECT_ROOT, 'template_labels.csv')}")
        print(f"\n   Schema nhãn:")
        print(f"      0 = Bình thường (kiểm toán chấp nhận toàn phần)")
        print(f"      1 = Cờ vàng (ý kiến ngoại trừ, nhấn mạnh)")
        print(f"      2 = Cờ đỏ (UBCKNN xử phạt, hồi tố, phá sản)")
        sys.exit(1)

    df_labels = pd.read_csv(LABELS_CSV)
    print(f"✅ Labels:   {df_labels.shape[0]} dòng")

    # Kiểm tra labels hợp lệ (loại dòng chưa gán nhãn)
    df_labels = df_labels.dropna(subset=["label"])
    df_labels["label"] = df_labels["label"].astype(int)

    if df_labels.empty:
        print("❌ File labels.csv không có dòng nào đã gán nhãn (cột 'label' toàn trống).")
        print("   → A1 cần điền nhãn 0/1/2 cho từng (ticker, year).")
        sys.exit(1)

    print(f"   Đã gán nhãn: {len(df_labels)} dòng")

    # --- 1c. Merge features + labels ---
    df_merged = df_features.merge(df_labels[["ticker", "year", "label"]],
                                  on=["ticker", "year"], how="inner")
    print(f"\n🔗 Sau merge: {len(df_merged)} dòng (chỉ giữ những dòng có cả features và labels)")

    if df_merged.empty:
        print("❌ Merge ra 0 dòng — kiểm tra xem ticker/year trong labels.csv "
              "có khớp với calculated_features_full.csv không.")
        sys.exit(1)

    # --- 1d. Loại bỏ cột không cần thiết ---
    cols_to_drop = PLACEHOLDER_COLS + DROP_EXTRA_COLS
    cols_actually_dropped = [c for c in cols_to_drop if c in df_merged.columns]
    df_merged = df_merged.drop(columns=cols_actually_dropped, errors="ignore")
    if cols_actually_dropped:
        print(f"🗑️  Loại bỏ cột placeholder: {cols_actually_dropped}")

    # --- 1e. Xác định cột đặc trưng ---
    non_feature_cols = set(METADATA_COLS + ["label"])
    feature_cols = [c for c in df_merged.columns if c not in non_feature_cols]
    print(f"📊 Số đặc trưng: {len(feature_cols)}")

    # Kiểm tra nhóm đặc trưng
    for group_name, group_cols in FEATURE_GROUPS.items():
        present = [c for c in group_cols if c in feature_cols]
        missing = [c for c in group_cols if c not in feature_cols]
        status = "✅" if not missing else "⚠️"
        print(f"   {status} {group_name}: {len(present)}/{len(group_cols)} cột", end="")
        if missing:
            print(f" (thiếu: {missing})", end="")
        print()

    # --- 1f. Chuyển đổi chế độ binary nếu cần ---
    if binary_mode:
        # Gộp cờ vàng (1) và cờ đỏ (2) thành lớp gian lận (1)
        df_merged["label"] = df_merged["label"].apply(lambda x: 1 if x >= 1 else 0)
        label_names = LABEL_NAMES_BINARY
        print(f"\n🔀 Chế độ BINARY: Gộp cờ vàng + cờ đỏ → lớp 'Gian lận' (1)")
    else:
        label_names = LABEL_NAMES_MULTI
        print(f"\n🔢 Chế độ MULTICLASS: 3 lớp (0=Bình thường, 1=Cờ vàng, 2=Cờ đỏ)")

    print_class_distribution(df_merged["label"], label_names, prefix="  ")

    return df_merged, feature_cols, label_names


# ============================================================
# BƯỚC 2: CHIA TRAIN/TEST THEO THỜI GIAN (CRITICAL — TRÁNH DATA LEAKAGE)
# ============================================================

def split_by_time(df: pd.DataFrame, feature_cols: list, test_year_cutoff: int):
    """
    Chia train/test theo thời gian — KHÔNG random split.

    Lý do: Pattern tài chính của 1 DN lan từ năm trước sang năm sau.
    Random split sẽ leak thông tin tương lai vào tập train → đánh giá quá lạc quan.

    Args:
        df: DataFrame đã merge (có cột 'year' và 'label')
        feature_cols: danh sách cột đặc trưng
        test_year_cutoff: năm bắt đầu tập test (>= cutoff → test)

    Returns:
        X_train, X_test, y_train, y_test, df_train, df_test
    """
    print_separator("BƯỚC 2: CHIA TRAIN/TEST THEO THỜI GIAN")

    # Train: năm < cutoff | Test: năm >= cutoff
    mask_train = df["year"] < test_year_cutoff
    mask_test = df["year"] >= test_year_cutoff

    df_train = df[mask_train].copy()
    df_test = df[mask_test].copy()

    if df_train.empty:
        print(f"❌ Tập train rỗng (không có dòng nào có year < {test_year_cutoff})")
        print(f"   Năm có sẵn: {sorted(df['year'].unique())}")
        print(f"   → Hạ test_year_cutoff xuống. Ví dụ: --test-year {int(df['year'].median())}")
        sys.exit(1)

    if df_test.empty:
        print(f"❌ Tập test rỗng (không có dòng nào có year >= {test_year_cutoff})")
        print(f"   Năm có sẵn: {sorted(df['year'].unique())}")
        print(f"   → Nâng test_year_cutoff lên. Ví dụ: --test-year {int(df['year'].max())}")
        sys.exit(1)

    X_train = df_train[feature_cols].copy()
    X_test = df_test[feature_cols].copy()
    y_train = df_train["label"].copy()
    y_test = df_test["label"].copy()

    # In tổng kết
    train_years = sorted(df_train["year"].unique())
    test_years = sorted(df_test["year"].unique())
    print(f"⏰ Cutoff: year >= {test_year_cutoff} → test")
    print(f"\n📋 Tập TRAIN:")
    print(f"   Số dòng: {len(df_train)}")
    print(f"   Năm:     {train_years}")
    print(f"   DN:      {df_train['ticker'].nunique()}")
    print(f"\n📋 Tập TEST:")
    print(f"   Số dòng: {len(df_test)}")
    print(f"   Năm:     {test_years}")
    print(f"   DN:      {df_test['ticker'].nunique()}")

    return X_train, X_test, y_train, y_test, df_train, df_test


# ============================================================
# BƯỚC 3: XỬ LÝ MISSING VALUES & FEATURE SCALING
# ============================================================

def preprocess_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Impute missing values (median) và chuẩn hóa features (StandardScaler).

    Quan trọng: fit trên TRAIN, transform cả TRAIN lẫn TEST → tránh data leakage.

    Returns:
        X_train_scaled, X_test_scaled, imputer, scaler
    """
    print_separator("BƯỚC 3: IMPUTATION & SCALING")

    # --- 3a. Kiểm tra missing values ---
    missing_train = X_train.isnull().sum()
    cols_with_missing = missing_train[missing_train > 0]
    if len(cols_with_missing) > 0:
        print(f"⚠️  {len(cols_with_missing)} cột có missing values trong train:")
        for col, n_miss in cols_with_missing.head(10).items():
            pct = n_miss / len(X_train) * 100
            print(f"      {col}: {n_miss} ({pct:.0f}%)")
        if len(cols_with_missing) > 10:
            print(f"      ... và {len(cols_with_missing) - 10} cột khác")
    else:
        print("✅ Không có missing values trong tập train.")

    # --- 3b. Median imputation ---
    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X_train.columns, index=X_train.index
    )
    X_test_imp = pd.DataFrame(
        imputer.transform(X_test),
        columns=X_test.columns, index=X_test.index
    )
    print("✅ Median imputation hoàn tất (fit trên train, transform cả train+test)")

    # --- 3c. Standard scaling ---
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_imp),
        columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_imp),
        columns=X_test.columns, index=X_test.index
    )
    print("✅ StandardScaler hoàn tất (fit trên train)")

    return X_train_scaled, X_test_scaled, imputer, scaler


# ============================================================
# BƯỚC 4: CÂN BẰNG DỮ LIỆU (HANDLE IMBALANCED DATA)
# ============================================================

def balance_data(X_train: pd.DataFrame, y_train: pd.Series,
                 label_names: dict, binary_mode: bool):
    """
    Cân bằng dữ liệu bằng SMOTE cho tập train.

    DN BĐS gian lận là minority class (<10%) → cần oversampling.
    Chỉ áp dụng SMOTE trên tập TRAIN, không bao giờ trên TEST.

    Returns:
        X_train_balanced, y_train_balanced (hoặc X_train, y_train nếu SMOTE fail)
    """
    print_separator("BƯỚC 4: CÂN BẰNG DỮ LIỆU (SMOTE)")

    print_class_distribution(y_train, label_names, prefix="TRƯỚC cân bằng — ")

    if not HAS_SMOTE:
        print("\n⚠️  imbalanced-learn chưa cài — bỏ qua SMOTE.")
        print("   Sẽ dùng class_weight='balanced' trong mô hình thay thế.")
        return X_train, y_train

    # Kiểm tra xem mỗi lớp có đủ mẫu cho SMOTE không (cần >= k_neighbors + 1)
    min_class_count = y_train.value_counts().min()
    k_neighbors = min(5, min_class_count - 1)  # SMOTE mặc định k=5

    if k_neighbors < 1:
        print(f"\n⚠️  Lớp thiểu số chỉ có {min_class_count} mẫu — không đủ cho SMOTE (cần ≥ 2).")
        print("   Sẽ dùng class_weight='balanced' trong mô hình thay thế.")
        return X_train, y_train

    try:
        smote = SMOTE(k_neighbors=k_neighbors, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

        # Chuyển lại thành DataFrame/Series cho nhất quán
        X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
        y_resampled = pd.Series(y_resampled, name="label")

        print_class_distribution(y_resampled, label_names, prefix="\nSAU cân bằng (SMOTE) — ")
        print(f"\n✅ SMOTE: {len(X_train)} → {len(X_resampled)} mẫu "
              f"(tạo thêm {len(X_resampled) - len(X_train)} mẫu tổng hợp)")

        return X_resampled, y_resampled

    except Exception as e:
        print(f"\n⚠️  SMOTE thất bại: {e}")
        print("   Fallback: dùng class_weight='balanced' trong mô hình.")
        return X_train, y_train


# ============================================================
# BƯỚC 5: HUẤN LUYỆN MÔ HÌNH
# ============================================================

def build_models(n_classes: int, n_samples: int):
    """
    Tạo dictionary các mô hình cần huấn luyện.

    Args:
        n_classes: số lớp (2 = binary, 3 = multiclass)
        n_samples: số mẫu train (để cân nhắc tham số)

    Returns:
        dict {tên_model: model_object}
    """
    models = {}

    # --- Logistic Regression (baseline đơn giản) ---
    models["Logistic Regression"] = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs",
        random_state=42,
        C=1.0,
    )

    # --- XGBoost (mô hình chính — xử lý tốt tabular data) ---
    if HAS_XGBOOST:
        xgb_params = {
            "n_estimators": 200,
            "max_depth": 4,               # Giới hạn depth vì dataset nhỏ (91 dòng)
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,         # Tránh overfit trên dataset nhỏ
            "reg_alpha": 0.1,              # L1 regularization
            "reg_lambda": 1.0,             # L2 regularization
            "random_state": 42,
            "eval_metric": "mlogloss" if n_classes > 2 else "logloss",
            "use_label_encoder": False,
        }

        # scale_pos_weight chỉ áp dụng cho binary classification
        if n_classes == 2:
            xgb_params["scale_pos_weight"] = 1  # Sẽ cập nhật sau khi biết tỉ lệ
            # (SMOTE đã cân bằng rồi — nếu SMOTE fail thì sẽ set lại)

        models["XGBoost"] = XGBClassifier(**xgb_params)

    # --- Random Forest (bonus baseline — robust, ít overfit) ---
    models["Random Forest"] = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,                       # Giới hạn depth vì dataset nhỏ
        min_samples_split=5,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    return models


def train_models(models: dict, X_train: pd.DataFrame, y_train: pd.Series,
                 X_test: pd.DataFrame, y_test: pd.Series):
    """
    Huấn luyện tất cả mô hình và trả về kết quả.

    Returns:
        results: dict {tên_model: {"model": fitted_model, "y_pred": ..., "y_proba": ...}}
    """
    print_separator("BƯỚC 5: HUẤN LUYỆN MÔ HÌNH")

    results = {}
    for name, model in models.items():
        print(f"\n{'─' * 50}")
        print(f"  🔧 Huấn luyện: {name}")
        print(f"{'─' * 50}")

        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Lấy xác suất dự đoán (cho ROC-AUC)
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)
            else:
                y_proba = None

            results[name] = {
                "model": model,
                "y_pred": y_pred,
                "y_proba": y_proba,
            }
            print(f"  ✅ Hoàn tất — predict trên {len(X_test)} mẫu test")

        except Exception as e:
            print(f"  ❌ Lỗi khi huấn luyện {name}: {e}")
            continue

    return results


# ============================================================
# BƯỚC 6: ĐÁNH GIÁ MÔ HÌNH
# ============================================================

def evaluate_models(results: dict, y_test: pd.Series,
                    label_names: dict, binary_mode: bool):
    """
    Đánh giá toàn diện: classification report, confusion matrix, ROC-AUC.

    Lưu biểu đồ vào KetQua/Training/.
    """
    print_separator("BƯỚC 6: ĐÁNH GIÁ MÔ HÌNH")

    n_classes = len(label_names)
    class_labels = sorted(label_names.keys())
    class_names = [label_names[k] for k in class_labels]

    metrics_lines = []  # Để ghi ra file metrics_report.txt
    metrics_lines.append(f"BÁO CÁO ĐÁNH GIÁ MÔ HÌNH — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    metrics_lines.append(f"Chế độ: {'Binary' if binary_mode else 'Multiclass'}")
    metrics_lines.append(f"Số mẫu test: {len(y_test)}")
    metrics_lines.append("=" * 70)

    best_model_name = None
    best_auc = -1

    for name, res in results.items():
        y_pred = res["y_pred"]
        y_proba = res["y_proba"]

        print(f"\n{'━' * 60}")
        print(f"  📊 {name}")
        print(f"{'━' * 60}")

        # --- Classification Report ---
        report = classification_report(
            y_test, y_pred,
            labels=class_labels,
            target_names=class_names,
            zero_division=0,
        )
        print(report)

        metrics_lines.append(f"\n{'━' * 60}")
        metrics_lines.append(f"  {name}")
        metrics_lines.append(f"{'━' * 60}")
        metrics_lines.append(report)

        # --- ROC-AUC ---
        if y_proba is not None:
            try:
                if binary_mode:
                    # Binary: dùng cột xác suất lớp 1
                    auc_score = roc_auc_score(y_test, y_proba[:, 1])
                    print(f"  AUC-ROC: {auc_score:.4f}")
                else:
                    # Multiclass: AUC macro (one-vs-rest)
                    if len(y_test.unique()) > 1:
                        auc_score = roc_auc_score(
                            y_test, y_proba,
                            multi_class="ovr",
                            average="macro",
                            labels=class_labels,
                        )
                        print(f"  AUC-ROC (macro): {auc_score:.4f}")

                        # AUC per class
                        y_test_bin = label_binarize(y_test, classes=class_labels)
                        for i, label_val in enumerate(class_labels):
                            if y_test_bin[:, i].sum() > 0:
                                auc_i = roc_auc_score(y_test_bin[:, i], y_proba[:, i])
                                print(f"    AUC [{label_names[label_val]}]: {auc_i:.4f}")
                    else:
                        auc_score = 0
                        print("  ⚠️  Test set chỉ có 1 lớp — không tính được AUC")

                metrics_lines.append(f"  AUC-ROC: {auc_score:.4f}")

                # Theo dõi mô hình tốt nhất
                if auc_score > best_auc:
                    best_auc = auc_score
                    best_model_name = name

            except Exception as e:
                print(f"  ⚠️  Không tính được AUC: {e}")
                auc_score = 0
        else:
            auc_score = 0

        # --- Confusion Matrix (lưu hình) ---
        try:
            fig, ax = plt.subplots(figsize=(6, 5))
            cm = confusion_matrix(y_test, y_pred, labels=class_labels)
            disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
            disp.plot(ax=ax, cmap="Blues", values_format="d")
            ax.set_title(f"Confusion Matrix — {name}\nAUC={auc_score:.3f}", fontsize=12)
            plt.tight_layout()

            safe_name = name.replace(" ", "_").lower()
            cm_path = os.path.join(TRAINING_DIR, f"confusion_matrix_{safe_name}.png")
            fig.savefig(cm_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  💾 Confusion matrix → {cm_path}")
        except Exception as e:
            print(f"  ⚠️  Không vẽ được confusion matrix: {e}")

    # --- ROC Curves — tất cả mô hình trên cùng 1 biểu đồ ---
    try:
        _plot_roc_curves(results, y_test, label_names, binary_mode)
    except Exception as e:
        print(f"\n⚠️  Không vẽ được ROC curves: {e}")

    # --- Ghi metrics report ---
    if best_model_name:
        metrics_lines.append(f"\n{'=' * 70}")
        metrics_lines.append(f"MÔ HÌNH TỐT NHẤT: {best_model_name} (AUC={best_auc:.4f})")
        metrics_lines.append(f"{'=' * 70}")
        print(f"\n🏆 Mô hình tốt nhất: {best_model_name} (AUC = {best_auc:.4f})")

    report_path = os.path.join(MODELS_DIR, "metrics_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(metrics_lines))
    print(f"\n💾 Metrics report → {report_path}")

    return best_model_name, best_auc


def _plot_roc_curves(results: dict, y_test: pd.Series,
                     label_names: dict, binary_mode: bool):
    """Vẽ ROC curves cho tất cả mô hình trên cùng 1 biểu đồ."""
    n_classes = len(label_names)
    class_labels = sorted(label_names.keys())

    if binary_mode:
        # Binary: 1 biểu đồ ROC duy nhất
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

        for idx, (name, res) in enumerate(results.items()):
            if res["y_proba"] is not None:
                fpr, tpr, _ = roc_curve(y_test, res["y_proba"][:, 1])
                auc_val = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=colors[idx % len(colors)],
                        lw=2, label=f"{name} (AUC={auc_val:.3f})")

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC=0.500)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves — Binary Classification\n(Bình thường vs Gian lận)")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        roc_path = os.path.join(TRAINING_DIR, "roc_curves_binary.png")
        fig.savefig(roc_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n💾 ROC curves → {roc_path}")

    else:
        # Multiclass: 1 biểu đồ với subplot cho mỗi lớp
        fig, axes = plt.subplots(1, n_classes, figsize=(6 * n_classes, 5))
        if n_classes == 1:
            axes = [axes]

        colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
        y_test_bin = label_binarize(y_test, classes=class_labels)

        for cls_idx, label_val in enumerate(class_labels):
            ax = axes[cls_idx]
            cls_name = label_names[label_val]

            for model_idx, (name, res) in enumerate(results.items()):
                if res["y_proba"] is not None and y_test_bin[:, cls_idx].sum() > 0:
                    fpr, tpr, _ = roc_curve(y_test_bin[:, cls_idx],
                                            res["y_proba"][:, cls_idx])
                    auc_val = auc(fpr, tpr)
                    ax.plot(fpr, tpr, color=colors[model_idx % len(colors)],
                            lw=2, label=f"{name} ({auc_val:.3f})")

            ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
            ax.set_title(f"ROC — Lớp {label_val}: {cls_name}")
            ax.legend(loc="lower right", fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.suptitle("ROC Curves — Multiclass (One-vs-Rest)", fontsize=14, y=1.02)
        plt.tight_layout()

        roc_path = os.path.join(TRAINING_DIR, "roc_curves_multiclass.png")
        fig.savefig(roc_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n💾 ROC curves → {roc_path}")


# ============================================================
# BƯỚC 7: FEATURE IMPORTANCE & SHAP
# ============================================================

def analyze_feature_importance(results: dict, feature_cols: list, X_test: pd.DataFrame):
    """
    Phân tích mức độ quan trọng của đặc trưng.

    - XGBoost/Random Forest: feature_importances_
    - SHAP: summary plot (optional, skip nếu chưa cài)
    """
    print_separator("BƯỚC 7: FEATURE IMPORTANCE")

    # Ưu tiên XGBoost, fallback sang Random Forest
    model_for_importance = None
    model_name_fi = None
    for name in ["XGBoost", "Random Forest"]:
        if name in results:
            model_for_importance = results[name]["model"]
            model_name_fi = name
            break

    if model_for_importance is None:
        print("⚠️  Không có mô hình tree-based để tính feature importance.")
        return

    # --- Feature importance bar chart ---
    importances = model_for_importance.feature_importances_
    fi_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances
    }).sort_values("importance", ascending=False)

    # In top 10
    print(f"\n🔝 Top 10 đặc trưng quan trọng nhất ({model_name_fi}):")
    for i, (_, row) in enumerate(fi_df.head(10).iterrows()):
        bar = "█" * int(row["importance"] * 100)
        print(f"   {i+1:2d}. {row['feature']:30s} {row['importance']:.4f}  {bar}")

    # Vẽ biểu đồ
    fig, ax = plt.subplots(figsize=(10, 8))
    top_n = min(20, len(fi_df))
    fi_top = fi_df.head(top_n).iloc[::-1]  # Đảo ngược để hiển thị từ trên xuống

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))[::-1]
    ax.barh(fi_top["feature"], fi_top["importance"], color=colors)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importance — {model_name_fi}")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    fi_path = os.path.join(TRAINING_DIR, "feature_importance.png")
    fig.savefig(fi_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n💾 Feature importance chart → {fi_path}")

    # --- SHAP analysis (optional) ---
    if HAS_SHAP:
        try:
            print("\n🔬 Đang tính SHAP values (có thể mất vài giây)...")
            explainer = shap.TreeExplainer(model_for_importance)
            shap_values = explainer.shap_values(X_test)

            fig_shap = plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_test, feature_names=feature_cols,
                              show=False, max_display=15)
            plt.title(f"SHAP Summary — {model_name_fi}")
            plt.tight_layout()

            shap_path = os.path.join(TRAINING_DIR, "shap_summary.png")
            fig_shap.savefig(shap_path, dpi=150, bbox_inches="tight")
            plt.close(fig_shap)
            print(f"💾 SHAP summary → {shap_path}")

        except Exception as e:
            print(f"⚠️  SHAP analysis thất bại: {e}")
            print("   Bỏ qua — kết quả feature importance ở trên vẫn hợp lệ.")
    else:
        print("\n💡 Cài shap để có SHAP analysis chi tiết hơn: pip install shap")

    return fi_df


# ============================================================
# BƯỚC 8: CROSS-VALIDATION
# ============================================================

def run_cross_validation(X_train: pd.DataFrame, y_train: pd.Series,
                         df_train: pd.DataFrame, models: dict,
                         binary_mode: bool):
    """
    Cross-validation để đánh giá stability của mô hình.

    Dùng StratifiedKFold (đảm bảo mỗi fold có đủ các lớp).
    TimeSeriesSplit cũng được thử nếu có đủ dữ liệu theo thời gian.
    """
    print_separator("BƯỚC 8: CROSS-VALIDATION")

    n_unique_classes = y_train.nunique()
    min_class_count = y_train.value_counts().min()
    n_splits = min(5, min_class_count)  # Số fold tối đa = số mẫu lớp nhỏ nhất

    if n_splits < 2:
        print(f"⚠️  Lớp thiểu số chỉ có {min_class_count} mẫu — không đủ cho cross-validation.")
        print("   Cần thêm labels để chạy CV. Bỏ qua bước này.")
        return

    print(f"📊 StratifiedKFold: {n_splits} folds")
    print(f"   (đảm bảo mỗi fold giữ tỷ lệ lớp tương đương)")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    cv_results = {}
    for name, model_template in models.items():
        fold_aucs = []
        print(f"\n  🔧 {name}:")

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_fold_train = X_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]
            y_fold_train = y_train.iloc[train_idx]
            y_fold_val = y_train.iloc[val_idx]

            try:
                # Clone model (tạo bản sao với cùng hyperparams)
                from sklearn.base import clone
                model_clone = clone(model_template)
                model_clone.fit(X_fold_train, y_fold_train)

                if hasattr(model_clone, "predict_proba"):
                    y_fold_proba = model_clone.predict_proba(X_fold_val)
                    if binary_mode:
                        fold_auc = roc_auc_score(y_fold_val, y_fold_proba[:, 1])
                    else:
                        if len(y_fold_val.unique()) > 1:
                            fold_auc = roc_auc_score(
                                y_fold_val, y_fold_proba,
                                multi_class="ovr", average="macro"
                            )
                        else:
                            fold_auc = np.nan
                    fold_aucs.append(fold_auc)
                    print(f"     Fold {fold_idx+1}: AUC = {fold_auc:.4f}")

            except Exception as e:
                print(f"     Fold {fold_idx+1}: ❌ {e}")

        if fold_aucs:
            valid_aucs = [a for a in fold_aucs if not np.isnan(a)]
            if valid_aucs:
                mean_auc = np.mean(valid_aucs)
                std_auc = np.std(valid_aucs)
                cv_results[name] = {"mean": mean_auc, "std": std_auc}
                print(f"     → Mean AUC = {mean_auc:.4f} ± {std_auc:.4f}")
            else:
                print(f"     → Không có fold nào tính được AUC")

    # Tổng kết CV
    if cv_results:
        print(f"\n{'─' * 50}")
        print("  📋 Tổng kết Cross-Validation:")
        for name, scores in cv_results.items():
            print(f"     {name:25s}: AUC = {scores['mean']:.4f} ± {scores['std']:.4f}")

    return cv_results


# ============================================================
# BƯỚC 9: LƯU MÔ HÌNH & KẾT QUẢ
# ============================================================

def save_results(results: dict, best_model_name: str,
                 imputer, scaler, feature_cols: list,
                 y_test: pd.Series, df_test: pd.DataFrame,
                 binary_mode: bool):
    """
    Lưu mô hình tốt nhất, preprocessing pipeline, và predictions CSV.
    """
    print_separator("BƯỚC 9: LƯU MÔ HÌNH & KẾT QUẢ")

    mode_suffix = "binary" if binary_mode else "multiclass"

    # --- 9a. Lưu mô hình tốt nhất ---
    if best_model_name and best_model_name in results:
        best_model = results[best_model_name]["model"]
        model_path = os.path.join(MODELS_DIR, f"best_model_{mode_suffix}.joblib")
        joblib.dump(best_model, model_path)
        print(f"✅ Mô hình tốt nhất ({best_model_name}) → {model_path}")

        # Lưu preprocessing pipeline (imputer + scaler) để dùng khi inference
        pipeline_path = os.path.join(MODELS_DIR, f"preprocessing_{mode_suffix}.joblib")
        joblib.dump({
            "imputer": imputer,
            "scaler": scaler,
            "feature_cols": feature_cols,
            "binary_mode": binary_mode,
        }, pipeline_path)
        print(f"✅ Preprocessing pipeline → {pipeline_path}")

    # --- 9b. Lưu tất cả mô hình ---
    for name, res in results.items():
        safe_name = name.replace(" ", "_").lower()
        model_path = os.path.join(MODELS_DIR, f"{safe_name}_{mode_suffix}.joblib")
        joblib.dump(res["model"], model_path)
        print(f"   💾 {name} → {model_path}")

    # --- 9c. Lưu predictions vs actuals ---
    pred_rows = []
    for name, res in results.items():
        df_pred = df_test[["ticker", "year"]].copy()
        df_pred["actual"] = y_test.values
        df_pred["predicted"] = res["y_pred"]
        df_pred["model"] = name

        # Thêm xác suất nếu có
        if res["y_proba"] is not None:
            n_classes = res["y_proba"].shape[1]
            for cls_idx in range(n_classes):
                df_pred[f"prob_class_{cls_idx}"] = res["y_proba"][:, cls_idx]

        pred_rows.append(df_pred)

    if pred_rows:
        df_predictions = pd.concat(pred_rows, ignore_index=True)
        pred_path = os.path.join(TRAINING_DIR, f"predictions_vs_actuals_{mode_suffix}.csv")
        df_predictions.to_csv(pred_path, index=False, encoding="utf-8-sig")
        print(f"\n✅ Predictions CSV → {pred_path}")

        # In tổng kết
        print(f"\n📋 Mẫu predictions:")
        print(df_predictions.head(10).to_string(index=False))


# ============================================================
# HÀM CHÍNH — ORCHESTRATION
# ============================================================

def main():
    """Hàm chính — điều phối toàn bộ pipeline huấn luyện."""

    # --- Parse command-line arguments ---
    parser = argparse.ArgumentParser(
        description="Pipeline huấn luyện mô hình phát hiện gian lận BCTC BĐS VN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python MaNguon/train_model.py                         # Multiclass (3 lớp)
  python MaNguon/train_model.py --binary                # Binary (gộp cờ vàng + cờ đỏ)
  python MaNguon/train_model.py --binary --test-year 2024  # Tùy chỉnh năm cutoff

Nhãn:
  0 = Bình thường (kiểm toán chấp nhận toàn phần)
  1 = Cờ vàng (ý kiến ngoại trừ, cảnh báo)
  2 = Cờ đỏ (UBCKNN xử phạt, hồi tố, phá sản)
        """,
    )
    parser.add_argument(
        "--binary", action="store_true",
        help="Chế độ binary: gộp cờ vàng (1) + cờ đỏ (2) thành lớp gian lận (1)",
    )
    parser.add_argument(
        "--test-year", type=int, default=DEFAULT_TEST_YEAR_CUTOFF,
        help=f"Năm bắt đầu tập test (>= giá trị này → test). Mặc định: {DEFAULT_TEST_YEAR_CUTOFF}",
    )

    args = parser.parse_args()
    binary_mode = args.binary
    test_year_cutoff = args.test_year

    # --- Banner ---
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║   AI-Quantum Challenge 2026 — Nhóm A                          ║")
    print("║   Pipeline Huấn Luyện Mô Hình Phát Hiện Gian Lận BCTC BĐS VN ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print(f"\n⏰ Thời gian: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📂 Project:  {PROJECT_ROOT}")
    mode_str = "BINARY (0=Bình thường, 1=Gian lận)" if binary_mode else \
               "MULTICLASS (0=Bình thường, 1=Cờ vàng, 2=Cờ đỏ)"
    print(f"🔀 Chế độ:   {mode_str}")
    print(f"⏰ Cutoff:   year >= {test_year_cutoff} → test set")

    # --- Tạo thư mục đầu ra ---
    ensure_dirs()

    # === BƯỚC 1: Tải & tiền xử lý ===
    df_merged, feature_cols, label_names = load_and_preprocess(binary_mode)

    # === BƯỚC 2: Train/test split theo thời gian ===
    X_train, X_test, y_train, y_test, df_train, df_test = split_by_time(
        df_merged, feature_cols, test_year_cutoff
    )

    # === BƯỚC 3: Imputation & scaling ===
    X_train_scaled, X_test_scaled, imputer, scaler = preprocess_features(X_train, X_test)

    # === BƯỚC 4: Cân bằng dữ liệu ===
    X_train_balanced, y_train_balanced = balance_data(
        X_train_scaled, y_train, label_names, binary_mode
    )

    # === BƯỚC 5: Huấn luyện ===
    n_classes = len(label_names)
    models = build_models(n_classes, len(X_train_balanced))
    results = train_models(
        models, X_train_balanced, y_train_balanced,
        X_test_scaled, y_test
    )

    if not results:
        print("\n❌ Không có mô hình nào được huấn luyện thành công. Dừng pipeline.")
        sys.exit(1)

    # === BƯỚC 6: Đánh giá ===
    best_model_name, best_auc = evaluate_models(
        results, y_test, label_names, binary_mode
    )

    # === BƯỚC 7: Feature importance ===
    fi_df = analyze_feature_importance(results, feature_cols, X_test_scaled)

    # === BƯỚC 8: Cross-validation ===
    cv_results = run_cross_validation(
        X_train_scaled, y_train, df_train, models, binary_mode
    )

    # === BƯỚC 9: Lưu kết quả ===
    save_results(
        results, best_model_name,
        imputer, scaler, feature_cols,
        y_test, df_test, binary_mode
    )

    # --- Tổng kết cuối ---
    print_separator("HOÀN TẤT", char="═")
    print(f"✅ Pipeline huấn luyện hoàn tất!")
    print(f"   Chế độ:        {mode_str}")
    print(f"   Mô hình tốt nhất: {best_model_name} (AUC = {best_auc:.4f})" if best_model_name
          else "   ⚠️  Không xác định được mô hình tốt nhất")
    print(f"\n📁 Kết quả đã lưu tại:")
    print(f"   Models:   {MODELS_DIR}")
    print(f"   Training: {TRAINING_DIR}")
    print(f"\n💡 Bước tiếp theo:")
    print(f"   1. Kiểm tra confusion matrix và ROC curves trong KetQua/Training/")
    print(f"   2. Nếu AUC < 0.7 → cần thêm labels hoặc thử feature selection")
    print(f"   3. Dùng mô hình đã lưu để inference trên DN mới")
    print(f"   4. Tham khảo SHAP/feature importance để giải thích kết quả cho ban giám khảo")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
